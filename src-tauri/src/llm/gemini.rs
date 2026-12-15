//! Gemini API 클라이언트
//!
//! ureq 3.x 기반. 비스트리밍 + SSE 스트리밍 지원.

use super::{GenerateConfig, LlmProvider, LlmResponse};
use std::io::BufRead;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::LazyLock;
use std::time::Duration;

const RESOLVE_TIMEOUT: Duration = Duration::from_secs(5);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const SEND_REQUEST_TIMEOUT: Duration = Duration::from_secs(15);
const RECV_RESPONSE_TIMEOUT: Duration = Duration::from_secs(30);
const READ_TIMEOUT: Duration = Duration::from_secs(120);
const GLOBAL_TIMEOUT: Duration = Duration::from_secs(150);

/// 프로세스 전역 keep-alive HTTP 에이전트 (TCP/TLS 세션 재사용으로 매 호출 핸드셰이크 제거)
static GEMINI_AGENT: LazyLock<ureq::Agent> = LazyLock::new(|| {
    let config = ureq::Agent::config_builder()
        .timeout_resolve(Some(RESOLVE_TIMEOUT))
        .timeout_connect(Some(CONNECT_TIMEOUT))
        .timeout_send_request(Some(SEND_REQUEST_TIMEOUT))
        .timeout_recv_response(Some(RECV_RESPONSE_TIMEOUT))
        .timeout_recv_body(Some(READ_TIMEOUT))
        .timeout_global(Some(GLOBAL_TIMEOUT))
        .build();
    ureq::Agent::new_with_config(config)
});

/// Gemini API 클라이언트 (stateless — 요청마다 Settings에서 생성)
pub struct GeminiClient {
    api_key: String,
    model: String,
}

impl GeminiClient {
    pub fn new(api_key: String, model: String) -> Self {
        Self { api_key, model }
    }

    fn base_url(&self) -> String {
        format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{}",
            self.model
        )
    }

    fn agent() -> &'static ureq::Agent {
        &GEMINI_AGENT
    }

    /// `thinkingConfig.thinkingBudget` 를 안전하게 지원하는 모델 판별.
    ///
    /// Gemini 2.5 Flash 계열(`gemini-2.5-flash`, `gemini-2.5-flash-lite`)은
    /// `thinkingBudget: 0` 을 공식 지원한다. Pro / 미지원 모델에서 HTTP 400 을
    /// 유발하지 않도록 지원이 확인된 Flash 계열에만 적용한다.
    fn supports_thinking_budget(model: &str) -> bool {
        let lower = model.to_ascii_lowercase();
        lower.starts_with("gemini-2.5-flash")
    }

    fn build_request_body(model: &str, prompt: &str, config: &GenerateConfig) -> serde_json::Value {
        let mut generation_config = serde_json::json!({
            "temperature": config.temperature,
            "maxOutputTokens": config.max_tokens,
        });

        if let Some(budget) = config.thinking_budget {
            if Self::supports_thinking_budget(model) {
                generation_config["thinkingConfig"] = serde_json::json!({
                    "thinkingBudget": budget
                });
            }
        }

        let mut body = serde_json::json!({
            "contents": [{
                "role": "user",
                "parts": [{ "text": prompt }]
            }],
            "generationConfig": generation_config,
        });

        if let Some(ref sys) = config.system_prompt {
            if !sys.is_empty() {
                body["systemInstruction"] = serde_json::json!({
                    "parts": [{ "text": sys }]
                });
            }
        }

        body
    }

    /// candidates[0].content.parts 에서 사고(thought=true) 파트를 제외하고 모든 텍스트 조각을 추출.
    ///
    /// Thinking 모델은 `parts[0]` 에 `{"thought": true, "text": "..."}` 를 두고
    /// 실제 답변을 `parts[1]` 이후에 실어 보내므로 `parts[0]` 고정 접근은 빈 응답 버그를 유발한다.
    fn extract_non_thought_texts(json: &serde_json::Value) -> Vec<&str> {
        json["candidates"][0]["content"]["parts"]
            .as_array()
            .map(|parts| {
                parts
                    .iter()
                    .filter(|p| p["thought"].as_bool() != Some(true))
                    .filter_map(|p| p["text"].as_str())
                    .filter(|t| !t.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// JSON 응답에서 텍스트 + 토큰 사용량 추출
    fn parse_response(json: &serde_json::Value) -> Result<LlmResponse, String> {
        let text = Self::extract_non_thought_texts(json).concat();

        if text.is_empty() {
            if let Some(err) = json["error"]["message"].as_str() {
                return Err(err.to_string());
            }
            if let Some(block) = json["promptFeedback"]["blockReason"].as_str() {
                return Err(format!("프롬프트가 차단되었습니다 ({})", block));
            }
            if let Some(reason) = json["candidates"][0]["finishReason"].as_str() {
                if reason == "SAFETY" {
                    return Err("안전 필터에 의해 응답이 차단되었습니다".to_string());
                }
            }
            // 에러도 차단 사유도 없는 빈 응답 — 스트리밍 경로·openai.rs와 동일하게
            // "조용한 빈 요약" 으로 새지 않도록 명시적 에러.
            return Err("응답이 생성되지 않았습니다".to_string());
        }

        let prompt_tokens = json["usageMetadata"]["promptTokenCount"]
            .as_u64()
            .map(|v| v as u32);
        let completion_tokens = json["usageMetadata"]["candidatesTokenCount"]
            .as_u64()
            .map(|v| v as u32);

        Ok(LlmResponse {
            text,
            prompt_tokens,
            completion_tokens,
        })
    }

    /// ureq 에러 → 사용자용 메시지 (API 키/URL 누출 방지)
    fn map_http_error(e: &ureq::Error) -> String {
        if let ureq::Error::StatusCode(status) = e {
            match *status {
                401 | 403 => "API 키가 유효하지 않습니다. 설정에서 확인해주세요.".to_string(),
                429 => "API 요청 한도를 초과했습니다. 잠시 후 다시 시도해주세요.".to_string(),
                404 => "모델을 찾을 수 없습니다. 모델 ID를 확인해주세요.".to_string(),
                500..=599 => "Gemini API 서버 오류입니다. 잠시 후 다시 시도해주세요.".to_string(),
                _ => format!("API 요청 실패 (HTTP {})", status),
            }
        } else {
            "API 연결 실패 (네트워크 상태를 확인해주세요)".to_string()
        }
    }
}

impl LlmProvider for GeminiClient {
    fn generate(&self, prompt: &str, config: &GenerateConfig) -> Result<LlmResponse, String> {
        let url = format!("{}:generateContent", self.base_url());
        let body = Self::build_request_body(&self.model, prompt, config);

        let mut response = Self::agent()
            .post(&url)
            .header("x-goog-api-key", &self.api_key)
            .send_json(&body)
            .map_err(|e| Self::map_http_error(&e))?;

        let json: serde_json::Value = response
            .body_mut()
            .read_json()
            .map_err(|e| format!("응답 파싱 실패: {}", e))?;

        Self::parse_response(&json)
    }

    fn generate_stream(
        &self,
        prompt: &str,
        config: &GenerateConfig,
        on_token: &dyn Fn(&str),
        cancel: &AtomicBool,
    ) -> Result<LlmResponse, String> {
        let url = format!("{}:streamGenerateContent?alt=sse", self.base_url());
        let body = Self::build_request_body(&self.model, prompt, config);

        let response = Self::agent()
            .post(&url)
            .header("x-goog-api-key", &self.api_key)
            .send_json(&body)
            .map_err(|e| Self::map_http_error(&e))?;

        let reader = std::io::BufReader::new(response.into_body().into_reader());
        let mut full_text = String::new();
        let mut prompt_tokens = None;
        let mut completion_tokens = None;
        // 스트리밍 중 감지된 에러/차단 사유 — 우선순위는 후속 토큰보다 높다.
        // Gemini 는 text 를 한 번도 안 내보내고 error/finishReason/blockReason 만 던지는
        // 케이스가 있어서, 이 플래그를 안 보면 "아무 말 없이 성공" 으로 끝난다.
        let mut stream_error: Option<String> = None;
        // "종결" 사유 감지 후에는 추가 파싱을 중단해 정확한 에러 메시지를 유지한다.
        let mut finished = false;

        for line in reader.lines() {
            if cancel.load(Ordering::Relaxed) {
                tracing::debug!("LLM 스트리밍 취소됨");
                break;
            }

            let line = line.map_err(|e| format!("스트림 읽기 실패: {}", e))?;
            let trimmed = line.trim();

            if trimmed.is_empty() || trimmed.starts_with(':') {
                continue;
            }

            if let Some(data) = trimmed.strip_prefix("data: ") {
                if data == "[DONE]" {
                    break;
                }
                let Ok(json) = serde_json::from_str::<serde_json::Value>(data) else {
                    continue;
                };
                if finished {
                    continue;
                }

                // 1) 서버 에러 — 즉시 중단 사유
                if let Some(err) = json["error"]["message"].as_str() {
                    stream_error = Some(err.to_string());
                    break;
                }

                // 2) 프롬프트 차단 — 응답 자체가 생성되지 않음
                if let Some(block) = json["promptFeedback"]["blockReason"].as_str() {
                    stream_error = Some(format!("프롬프트가 차단되었습니다 ({})", block));
                    break;
                }

                // 3) 정상 텍스트 토큰 (thought 파트 제외, 복수 파트 순회)
                for text in Self::extract_non_thought_texts(&json) {
                    on_token(text);
                    full_text.push_str(text);
                }

                // 4) finishReason — STOP/MAX_TOKENS 는 정상 종료, 그 외는 에러.
                //    (일부 SDK 는 STOP 이 아니어도 text 가 일부 생성되었을 수 있으므로
                //     이미 받은 full_text 는 유지하되 "성공" 으로 내보내진 않는다.)
                if let Some(reason) = json["candidates"][0]["finishReason"].as_str() {
                    match reason {
                        "STOP" | "MAX_TOKENS" => {
                            finished = true;
                        }
                        other => {
                            stream_error = Some(match other {
                                "SAFETY" => "안전 필터에 의해 응답이 차단되었습니다".to_string(),
                                "RECITATION" => {
                                    "저작권 정책에 의해 응답이 차단되었습니다".to_string()
                                }
                                "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII" => {
                                    format!("정책에 의해 응답이 차단되었습니다 ({})", other)
                                }
                                _ => format!("응답이 비정상 종료되었습니다 ({})", other),
                            });
                            finished = true;
                        }
                    }
                }

                if let Some(pt) = json["usageMetadata"]["promptTokenCount"].as_u64() {
                    prompt_tokens = Some(pt as u32);
                }
                if let Some(ct) = json["usageMetadata"]["candidatesTokenCount"].as_u64() {
                    completion_tokens = Some(ct as u32);
                }
            }
        }

        // 취소가 아닌 에러 감지가 있으면 에러로 승격.
        if let Some(e) = stream_error {
            return Err(e);
        }

        // 취소도 에러도 아닌데 토큰이 하나도 없는 경우 → 무증상 실패로 보이지 않도록 명시적 에러.
        if full_text.is_empty() && !cancel.load(Ordering::Relaxed) {
            return Err("응답이 생성되지 않았습니다".to_string());
        }

        Ok(LlmResponse {
            text: full_text,
            prompt_tokens,
            completion_tokens,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_response_normal_text() {
        let json = serde_json::json!({
            "candidates": [{"content": {"parts": [{"text": "요약 결과"}]}}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5}
        });
        let r = GeminiClient::parse_response(&json).unwrap();
        assert_eq!(r.text, "요약 결과");
        assert_eq!(r.prompt_tokens, Some(10));
        assert_eq!(r.completion_tokens, Some(5));
    }

    #[test]
    fn parse_response_error_message() {
        let json = serde_json::json!({"error": {"message": "quota exceeded"}});
        assert_eq!(
            GeminiClient::parse_response(&json).unwrap_err(),
            "quota exceeded"
        );
    }

    #[test]
    fn parse_response_prompt_blocked() {
        // 프롬프트 차단 시 candidates 자체가 없고 promptFeedback만 옴
        let json = serde_json::json!({"promptFeedback": {"blockReason": "SAFETY"}});
        let err = GeminiClient::parse_response(&json).unwrap_err();
        assert!(err.contains("차단"), "got: {err}");
    }

    #[test]
    fn parse_response_finish_safety() {
        let json = serde_json::json!({
            "candidates": [{"finishReason": "SAFETY"}]
        });
        let err = GeminiClient::parse_response(&json).unwrap_err();
        assert!(err.contains("안전 필터"), "got: {err}");
    }

    #[test]
    fn parse_response_empty_without_reason_is_error() {
        // 무증상 빈 응답이 Ok("")로 새면 UI에 빈 요약이 조용히 표시된다
        let json = serde_json::json!({"candidates": []});
        let err = GeminiClient::parse_response(&json).unwrap_err();
        assert!(err.contains("생성되지"), "got: {err}");
    }

    #[test]
    fn parse_response_skips_thought_parts_and_concatenates_non_thought() {
        let json = serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [
                        {"thought": true, "text": "내부 추론 내용"},
                        {"text": "핵심 "},
                        {"text": "요약입니다."}
                    ]
                }
            }]
        });
        let r = GeminiClient::parse_response(&json).unwrap();
        assert_eq!(r.text, "핵심 요약입니다.");
    }

    #[test]
    fn build_request_body_emits_system_instruction_and_gates_thinking_budget() {
        let cfg = GenerateConfig {
            temperature: 0.2,
            max_tokens: 512,
            system_prompt: Some("시스템 규칙".to_string()),
            thinking_budget: Some(0),
        };

        // gemini-2.5-flash: thinkingBudget: 0 + systemInstruction 모두 포함
        let flash_body = GeminiClient::build_request_body("gemini-2.5-flash", "문서 본문", &cfg);
        assert_eq!(
            flash_body["systemInstruction"]["parts"][0]["text"],
            "시스템 규칙"
        );
        assert_eq!(
            flash_body["generationConfig"]["thinkingConfig"]["thinkingBudget"],
            0
        );
        assert_eq!(flash_body["contents"][0]["parts"][0]["text"], "문서 본문");

        // gemini-2.5-pro: thinkingBudget: 0 미전송 (400 오류 방지)
        let pro_body = GeminiClient::build_request_body("gemini-2.5-pro", "문서 본문", &cfg);
        assert!(pro_body["generationConfig"]["thinkingConfig"].is_null());
        assert_eq!(
            pro_body["systemInstruction"]["parts"][0]["text"],
            "시스템 규칙"
        );
    }
}
