//! AI Commands — RAG 질문 + AI 요약
//!
//! - ask_ai: 하이브리드 검색 → 컨텍스트 빌드 → LLM 스트리밍 응답
//! - ask_ai_file: 단일 파일 청크 → LLM 스트리밍 응답 (파일 전용 QA)
//! - summarize_ai: 파일 청크 → LLM 요약 (유형 선택 가능)

use crate::application::dto::search::{AiAnalysis, MatchType, SearchResult, SourceRef, TokenUsage};
use crate::application::services::search_service::helpers::{
    collapse_by_lineage, smart_apply_exclude_filter, smart_apply_file_type_filter,
};
use crate::commands::settings::AiProvider;
use crate::db;
use crate::error::{ApiError, ApiResult};
use crate::llm::gemini::GeminiClient;
use crate::llm::openai::OpenAiCompatibleClient;
use crate::llm::{
    summary_prompt_for_type, GenerateConfig, LlmProvider, FILE_QA_SYSTEM_PROMPT, MAX_CONTEXT_CHARS,
    QA_SYSTEM_PROMPT,
};
use crate::search::nl_query::NlQueryParser;
use crate::AppContainer;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, RwLock};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, State};

const MAX_QUERY_LEN: usize = 1000;
const RAG_RETRIEVE_LIMIT: usize = 25;
/// RAG 이웃 청크 확장 반경 — 표/리스트 연속성 보장용
const RAG_NEIGHBOR_RADIUS: i64 = 1;
/// 이웃 확장 대상 상위 문서 수 상한 (15KB 컨텍스트에 들어가지 못할 하위 파일 DB 조회 방지)
const RAG_MAX_NEIGHBOR_FILES: usize = 8;
/// 멀티 문서 RAG 컨텍스트에서 단일 문서가 독식할 수 있는 바이트 상한
const MAX_PER_FILE_CONTEXT_BYTES: usize = 4_500;
/// 새 문서를 컨텍스트에 추가하기 위한 최소 잔여 바이트 (빈 `[문서N]` 팬텀 헤더 방지)
const MIN_DOC_REMAINING_BYTES: usize = 120;
/// 이 값보다 적게 걸리면 접미사 폴백 쿼리 시도
/// (예: "예산액"이 4건만 걸리면 "예산"으로 재검색)
const RAG_LOW_RESULTS_THRESHOLD: usize = 10;

// ── 응답 TTL 캐시 설정 (반복 요약/동일 질의 LLM 호출 0화) ─────────────────
const SUMMARY_CACHE_MAX_ENTRIES: usize = 128;
const SUMMARY_CACHE_TTL: Duration = Duration::from_secs(30 * 60);
const QA_CACHE_MAX_ENTRIES: usize = 64;
const QA_CACHE_TTL: Duration = Duration::from_secs(10 * 60);

struct CacheEntry<V> {
    value: V,
    inserted_at: Instant,
}

struct TtlCache<K, V> {
    entries: HashMap<K, CacheEntry<V>>,
    max_entries: usize,
    ttl: Duration,
}

impl<K: Eq + Hash + Clone, V: Clone> TtlCache<K, V> {
    fn new(max_entries: usize, ttl: Duration) -> Self {
        Self {
            entries: HashMap::new(),
            max_entries,
            ttl,
        }
    }

    fn get(&mut self, key: &K) -> Option<V> {
        let expired = self
            .entries
            .get(key)
            .map(|e| e.inserted_at.elapsed() >= self.ttl)
            .unwrap_or(false);
        if expired {
            self.entries.remove(key);
            return None;
        }
        self.entries.get(key).map(|e| e.value.clone())
    }

    fn clear(&mut self) {
        self.entries.clear();
    }

    fn insert_bounded(&mut self, key: K, value: V) {
        let now = Instant::now();
        if self.entries.len() >= self.max_entries && !self.entries.contains_key(&key) {
            let ttl = self.ttl;
            self.entries
                .retain(|_, entry| now.saturating_duration_since(entry.inserted_at) < ttl);
            while self.entries.len() >= self.max_entries {
                let Some(oldest_key) = self
                    .entries
                    .iter()
                    .min_by_key(|(_, entry)| entry.inserted_at)
                    .map(|(k, _)| k.clone())
                else {
                    break;
                };
                self.entries.remove(&oldest_key);
            }
        }
        self.entries.insert(
            key,
            CacheEntry {
                value,
                inserted_at: now,
            },
        );
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct SummaryCacheKey {
    file_path: String,
    file_fingerprint: (i64, i64, i64),
    summary_type: String,
    provider: String,
    model: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct QaCacheKey {
    normalized_query: String,
    folder_scope: Option<String>,
    db_fingerprint: (i64, i64),
    provider: String,
    model: String,
    temp_x100: i32,
    group_versions: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FileQaCacheKey {
    file_path: String,
    file_fingerprint: (i64, i64, i64),
    normalized_query: String,
    provider: String,
    model: String,
    temp_x100: i32,
}

static SUMMARY_CACHE: LazyLock<Mutex<TtlCache<SummaryCacheKey, AiAnalysis>>> =
    LazyLock::new(|| Mutex::new(TtlCache::new(SUMMARY_CACHE_MAX_ENTRIES, SUMMARY_CACHE_TTL)));

static QA_CACHE: LazyLock<Mutex<TtlCache<QaCacheKey, AiAnalysis>>> =
    LazyLock::new(|| Mutex::new(TtlCache::new(QA_CACHE_MAX_ENTRIES, QA_CACHE_TTL)));

static FILE_QA_CACHE: LazyLock<Mutex<TtlCache<FileQaCacheKey, AiAnalysis>>> =
    LazyLock::new(|| Mutex::new(TtlCache::new(QA_CACHE_MAX_ENTRIES, QA_CACHE_TTL)));

/// AI 응답 캐시 전체 무효화 (AI 설정 변경 / 전체 데이터 초기화 시 호출)
pub fn invalidate_ai_caches() {
    if let Ok(mut c) = SUMMARY_CACHE.lock() {
        c.clear();
    }
    if let Ok(mut c) = QA_CACHE.lock() {
        c.clear();
    }
    if let Ok(mut c) = FILE_QA_CACHE.lock() {
        c.clear();
    }
    tracing::debug!("AI response caches invalidated");
}

fn normalize_cache_query(query: &str) -> String {
    query
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn provider_key(provider: &AiProvider) -> &'static str {
    match provider {
        AiProvider::Gemini => "gemini",
        AiProvider::OpenAi => "openai",
    }
}

/// 단일 파일의 인덱스 지문 `(modified_at, size, indexed_at)` 조회 — 재인덱싱/파일 수정 시 자동 무효화.
fn query_file_fingerprint(conn: &rusqlite::Connection, file_path: &str) -> (i64, i64, i64) {
    conn.prepare_cached(
        "SELECT COALESCE(modified_at, 0), COALESCE(size, 0), COALESCE(indexed_at, 0)
         FROM files WHERE path = ?1",
    )
    .and_then(|mut stmt| {
        stmt.query_row([file_path], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?))
        })
    })
    .unwrap_or((0, 0, 0))
}

/// 전체 인덱스 지문 `(file_count, max_indexed_at)` 조회 — 파일 추가/수정/삭제 시 자동 무효화.
fn query_db_fingerprint(conn: &rusqlite::Connection) -> (i64, i64) {
    conn.prepare_cached("SELECT COUNT(*), COALESCE(MAX(indexed_at), 0) FROM files")
        .and_then(|mut stmt| stmt.query_row([], |row| Ok((row.get(0)?, row.get(1)?))))
        .unwrap_or((0, 0))
}

/// 한국어 복합명사 접미사 — 리트리벌 빈약 시 접미사 제거 후 재검색용.
///
/// 금액/비율/수량/요금 관련 접미사만 포함 (ambiguity 낮은 것):
/// 예산액→예산, 집행률→집행, 사용량→사용, 수수료→수수, 사건건→사건,
/// 임대비→임대, 소득세→소득, 지원금→지원.
const KR_NOUN_SUFFIXES: &[&str] = &["액", "률", "량", "료", "건", "비", "세", "금"];

/// 검색어 토큰 중 한국어 복합명사 접미사로 끝나는 것을 **접미사 제거 버전**으로 바꿔 반환.
///
/// 최소 3글자 이상이고 stem이 2글자 이상인 경우만 처리. 한 토큰이라도 변경되면 Some.
/// 예: "2026 아차산 메아리 예산액" → Some("2026 아차산 메아리 예산")
fn strip_suffix_variants(query: &str) -> Option<String> {
    let mut changed = false;
    let words: Vec<String> = query
        .split_whitespace()
        .map(|w| {
            let char_count = w.chars().count();
            if char_count >= 3 {
                for suf in KR_NOUN_SUFFIXES {
                    if w.ends_with(suf) {
                        let stem: String = w.chars().take(char_count - 1).collect();
                        if stem.chars().count() >= 2 {
                            changed = true;
                            return stem;
                        }
                    }
                }
            }
            w.to_string()
        })
        .collect();
    if changed {
        Some(words.join(" "))
    } else {
        None
    }
}

/// 동시 AI 요청 제한 (API 비용 폭발 방지)
const MAX_CONCURRENT_AI_REQUESTS: usize = 3;

/// AI 동시 요청 세마포어
static AI_SEMAPHORE: LazyLock<tokio::sync::Semaphore> =
    LazyLock::new(|| tokio::sync::Semaphore::new(MAX_CONCURRENT_AI_REQUESTS));

/// 현재 진행 중인 AI 스트리밍의 취소 토큰
/// 새 요청이 오면 이전 토큰을 cancel하고 새 토큰으로 교체
static AI_CANCEL: LazyLock<Mutex<Arc<AtomicBool>>> =
    LazyLock::new(|| Mutex::new(Arc::new(AtomicBool::new(false))));

static AI_FILE_CANCEL: LazyLock<Mutex<Arc<AtomicBool>>> =
    LazyLock::new(|| Mutex::new(Arc::new(AtomicBool::new(false))));

/// 이전 요청 취소 + 새 취소 토큰 발급
fn rotate_cancel_token(slot: &Mutex<Arc<AtomicBool>>) -> Arc<AtomicBool> {
    let mut guard = slot.lock().unwrap_or_else(|p| p.into_inner());
    // 이전 요청 취소
    guard.store(true, Ordering::Release);
    // 새 토큰 발급
    let new_token = Arc::new(AtomicBool::new(false));
    *guard = Arc::clone(&new_token);
    new_token
}

/// 슬롯의 현재 진행 중 요청만 취소 (새 토큰 교체 없이 플래그만 true)
fn cancel_current_slot(slot: &Mutex<Arc<AtomicBool>>) {
    let guard = slot.lock().unwrap_or_else(|p| p.into_inner());
    guard.store(true, Ordering::Release);
}

/// 진행 중인 모든 AI 스트리밍 취소 (앱 종료 / 데이터 초기화용)
pub fn cancel_all_ai_streams() {
    cancel_current_slot(&AI_CANCEL);
    cancel_current_slot(&AI_FILE_CANCEL);
}

/// 전역 RAG 스트리밍 즉시 취소 커맨드 (탭 이탈/취소 버튼/컴포넌트 언마운트)
#[tauri::command]
pub async fn cancel_ai() -> ApiResult<()> {
    cancel_current_slot(&AI_CANCEL);
    Ok(())
}

/// 단일 파일 QA 스트리밍 즉시 취소 커맨드 (파일 전환/패널 닫힘/취소 버튼)
#[tauri::command]
pub async fn cancel_ai_file() -> ApiResult<()> {
    cancel_current_slot(&AI_FILE_CANCEL);
    Ok(())
}

/// 스트리밍 토큰 이벤트 payload (request_id로 요청 구분)
#[derive(serde::Serialize, Clone)]
struct AiTokenEvent {
    request_id: String,
    token: String,
}

/// 스트리밍 완료 이벤트 payload
#[derive(serde::Serialize, Clone)]
struct AiCompleteEvent {
    request_id: String,
    #[serde(flatten)]
    analysis: AiAnalysis,
}

/// 에러 이벤트 payload
#[derive(serde::Serialize, Clone)]
struct AiErrorEvent {
    request_id: String,
    error: String,
}

/// Settings 의 `ai_provider` 에 따라 적절한 LLM 클라이언트를 동적 디스패치 trait object 로 반환.
///
/// - `Gemini`: 기본. `ai_api_key` + `ai_model` 만 사용.
/// - `OpenAi`: `ai_base_url` 추가 필요. vLLM·Ollama·LiteLLM·사내 LLM 등 OpenAI 호환 endpoint.
fn build_llm_client(container: &AppContainer) -> ApiResult<Box<dyn LlmProvider>> {
    let settings = container.get_settings();
    if !settings.ai_enabled {
        return Err(ApiError::AiError(
            "AI 기능이 비활성화되어 있습니다. 설정에서 활성화해주세요.".to_string(),
        ));
    }
    let api_key = settings
        .ai_api_key
        .clone()
        .filter(|k| !k.is_empty())
        .ok_or_else(|| {
            ApiError::AiError(
                "API 키가 설정되지 않았습니다. 설정 > AI에서 입력해주세요.".to_string(),
            )
        })?;
    match settings.ai_provider {
        AiProvider::Gemini => Ok(Box::new(GeminiClient::new(api_key, settings.ai_model))),
        AiProvider::OpenAi => {
            let base_url = settings
                .ai_base_url
                .clone()
                .filter(|u| !u.trim().is_empty())
                .ok_or_else(|| {
                    ApiError::AiError(
                        "OpenAI 호환 base URL 이 설정되지 않았습니다. 설정 > AI 에서 입력해주세요."
                            .to_string(),
                    )
                })?;
            Ok(Box::new(OpenAiCompatibleClient::new(
                base_url,
                api_key,
                settings.ai_model,
            )))
        }
    }
}

/// retrieved 청크의 ±radius 이웃을 DB에서 추가 로드하여 병합.
///
/// 검색 랭킹에서 표/리스트 중간 청크만 top-k에 올라왔을 때, 인접 청크를 함께 제공해
/// LLM이 문맥을 복원할 수 있도록 한다. 상위 `RAG_MAX_NEIGHBOR_FILES` 개 파일에만
/// 이웃 조회를 수행해 컨텍스트 예산 밖 하위 파일의 불필요한 SQLite 왕복을 막는다.
async fn expand_with_neighbors(
    results: Vec<SearchResult>,
    db_path: &std::path::Path,
) -> Vec<SearchResult> {
    if results.is_empty() {
        return results;
    }

    // 파일별 retrieved chunk_index 집합 (검색 관련성 순으로 상위 RAG_MAX_NEIGHBOR_FILES 개만)
    let mut file_order: Vec<String> = Vec::new();
    let mut per_file: HashMap<String, HashSet<i64>> = HashMap::new();
    for r in &results {
        if !per_file.contains_key(&r.file_path) {
            if file_order.len() >= RAG_MAX_NEIGHBOR_FILES {
                continue;
            }
            file_order.push(r.file_path.clone());
        }
        per_file
            .entry(r.file_path.clone())
            .or_default()
            .insert(r.chunk_index);
    }

    // 이웃 인덱스 계산 (원본 제외)
    let mut to_fetch: Vec<(String, Vec<i64>)> = Vec::new();
    for path in &file_order {
        let Some(indices) = per_file.get(path) else {
            continue;
        };
        let mut neighbors: HashSet<i64> = HashSet::new();
        for &idx in indices {
            for offset in -RAG_NEIGHBOR_RADIUS..=RAG_NEIGHBOR_RADIUS {
                let n = idx + offset;
                if n >= 0 && !indices.contains(&n) {
                    neighbors.insert(n);
                }
            }
        }
        if !neighbors.is_empty() {
            let mut v: Vec<i64> = neighbors.into_iter().collect();
            v.sort_unstable();
            to_fetch.push((path.clone(), v));
        }
    }

    if to_fetch.is_empty() {
        return results;
    }

    // DB 조회 (blocking I/O → spawn_blocking)
    let db_path_owned = db_path.to_path_buf();
    let fetched = tokio::task::spawn_blocking(move || -> Vec<crate::db::ChunkInfo> {
        let conn = match crate::db::get_connection(&db_path_owned) {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!("RAG 이웃 확장 DB 연결 실패: {}", e);
                return vec![];
            }
        };
        let mut all = Vec::new();
        for (path, indices) in &to_fetch {
            match crate::db::get_chunks_for_file_indices(&conn, path, indices) {
                Ok(chunks) => all.extend(chunks),
                Err(e) => tracing::warn!("RAG 이웃 청크 조회 실패 ({}): {}", path, e),
            }
        }
        all
    })
    .await
    .unwrap_or_default();

    tracing::debug!("RAG 이웃 청크 {}개 추가 로드", fetched.len());

    // ChunkInfo → SearchResult 합성 후 병합
    let mut merged = results;
    for c in fetched {
        merged.push(SearchResult {
            file_path: c.file_path,
            file_name: c.file_name,
            chunk_index: c.chunk_index,
            content_preview: String::new(),
            full_content: c.content,
            score: 0.0,
            confidence: 0,
            match_type: MatchType::Keyword,
            highlight_ranges: vec![],
            page_number: c.page_number,
            start_offset: c.start_offset,
            location_hint: c.location_hint,
            snippet: None,
            modified_at: c.modified_at,
            size: None,
            has_hwp_pair: false,
            total_chunks: 0,
            lineage_id: None,
            lineage_role: None,
            version_label: None,
            version_count: 0,
            garbled: false,
        });
    }

    merged
}

/// 문서 내용에 들어있는 프롬프트 구분자를 치환하여 Prompt Injection 방어
///
/// 공격자가 인덱싱된 문서 안에 `--- 질문 ---` 같은 구분자를 삽입해 LLM
/// 프롬프트 경계를 뚫으려는 시도를 차단한다. 외장 드라이브/공유 폴더처럼
/// 제3자 파일이 들어올 수 있는 환경에서 실제 위협이 된다.
fn sanitize_doc_content(s: &str) -> String {
    // 하이픈 3개(---) 시작 라인의 구분자 패턴을 em-dash로 치환
    // 의미는 유지하면서 프롬프트 경계와 충돌하지 않도록 함
    s.replace("--- 질문 ---", "— 질문 —")
        .replace("--- 문서 ---", "— 문서 —")
        .replace("--- 문서 내용 ---", "— 문서 내용 —")
        .replace("--- 답변 ---", "— 답변 —")
        .replace("--- 시스템 ---", "— 시스템 —")
        .replace("--- User ---", "— User —")
        .replace("--- Assistant ---", "— Assistant —")
        .replace("--- System ---", "— System —")
}

/// 연속 청크(`chunk_index` 차이가 1) 경계에서 `chunk_overlap` 중복 접두사를 제거.
///
/// 청커는 기본 overlap 을 두고 청크를 생성하므로 인접 청크를 바로 이어붙일 때
/// 이전 청크 끝부분과 다음 청크 앞부분이 24자 이상 일치하면 중복 구간을 잘라낸다.
fn trim_chunk_overlap<'a>(prev: &str, next: &'a str) -> &'a str {
    const MAX_OVERLAP_SCAN_BYTES: usize = 900;
    const MIN_OVERLAP_CHARS: usize = 24;

    if prev.is_empty() || next.is_empty() {
        return next;
    }

    let start_byte = if prev.len() > MAX_OVERLAP_SCAN_BYTES {
        let mut idx = prev.len() - MAX_OVERLAP_SCAN_BYTES;
        while idx < prev.len() && !prev.is_char_boundary(idx) {
            idx += 1;
        }
        idx
    } else {
        0
    };
    let tail = &prev[start_byte..];

    for (byte_idx, _) in tail.char_indices() {
        let candidate = &tail[byte_idx..];
        if candidate.len() > next.len() {
            continue;
        }
        if next.starts_with(candidate) && candidate.chars().count() >= MIN_OVERLAP_CHARS {
            return next[candidate.len()..].trim_start_matches(['\n', '\r']);
        }
    }

    next
}

/// 미리보기 점프용 앵커 텍스트 추출 — 청크 본문 앞부분을 공백 정규화하여 ~40자.
///
/// 프론트가 미리보기 마크다운에서 이 텍스트를 검색해 해당 위치로 스크롤+하이라이트한다.
/// 너무 짧으면(이웃 확장 빈 청크 등) None. offset 기반 점프가 불가한 이유는
/// kordoc 경로에서 page/offset이 비거나 좌표 단위가 혼재하기 때문 — 텍스트 앵커가 견고.
fn extract_anchor(r: &SearchResult) -> Option<String> {
    let raw = if !r.full_content.is_empty() {
        r.full_content.as_str()
    } else {
        r.content_preview.as_str()
    };
    let normalized: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = normalized.trim();
    if trimmed.chars().count() < 6 {
        return None;
    }
    Some(trimmed.chars().take(40).collect())
}

/// 한 문서(doc_num)당 수집하는 최대 앵커 수 — 큰 문서 과다 방지
const MAX_ANCHORS_PER_SOURCE: usize = 6;

fn format_location_header(r: &SearchResult) -> Option<String> {
    if let Some(hint) = &r.location_hint {
        Some(format!("({})\n", hint))
    } else {
        r.page_number.map(|page| format!("(페이지 {})\n", page))
    }
}

/// 검색 결과 → RAG 컨텍스트 문자열 + 인용 점프 매핑
///
/// - 동일 파일의 청크를 그룹화하고 `chunk_index` 순 정렬 + 중복 chunk_index 제거.
/// - 멀티 문서 시 문서당 `MAX_PER_FILE_CONTEXT_BYTES` 상한으로 단일 문서 독식을 방지.
/// - 잔여 예산이 `MIN_DOC_REMAINING_BYTES` 미만이거나 본문이 비면 `[문서N]`/`sources`에 추가하지 않음(팬텀 출처 버그 수정).
/// - 연속 청크(`chunk_index` 차이 1)는 `\n...\n` 대신 `\n` 으로 연결하고 overlap 중복을 제거.
/// - 연속 청크가 같은 위치 헤더(`(페이지 N)` 등)를 공유하면 중복 헤더를 생략.
fn build_rag_context(
    results: &[crate::application::dto::search::SearchResult],
) -> (String, Vec<String>, Vec<SourceRef>) {
    // 파일별 청크 그룹화 (검색 순서 유지)
    let mut file_order: Vec<String> = Vec::new();
    let mut file_groups: HashMap<String, Vec<&crate::application::dto::search::SearchResult>> =
        HashMap::new();
    for r in results {
        if !file_groups.contains_key(&r.file_path) {
            file_order.push(r.file_path.clone());
        }
        file_groups.entry(r.file_path.clone()).or_default().push(r);
    }

    let multi_file = file_order.len() > 1;
    let mut context = String::new();
    let mut source_files: Vec<String> = Vec::new();
    let mut sources: Vec<SourceRef> = Vec::new();

    for file_path in &file_order {
        let Some(chunks) = file_groups.get(file_path) else {
            continue;
        };

        let remaining_global = MAX_CONTEXT_CHARS.saturating_sub(context.len());
        if remaining_global < MIN_DOC_REMAINING_BYTES {
            break;
        }

        let doc_num = source_files.len() + 1;
        let file_name = &chunks[0].file_name;
        let doc_header = format!("[문서{}: {}]\n", doc_num, file_name);
        let body_budget_global = remaining_global.saturating_sub(doc_header.len() + 2);
        if body_budget_global < 40 {
            break;
        }
        let doc_body_cap = if multi_file {
            body_budget_global.min(MAX_PER_FILE_CONTEXT_BYTES)
        } else {
            body_budget_global
        };

        // 파일 내 청크들을 chunk_index 순으로 정렬 + 동일 chunk_index 중복 제거
        let mut sorted_chunks: Vec<_> = chunks.to_vec();
        sorted_chunks.sort_by_key(|r| r.chunk_index);
        sorted_chunks.dedup_by_key(|r| r.chunk_index);

        let mut doc_body = String::new();
        let mut prev_location: Option<String> = None;
        let mut prev_chunk_index: Option<i64> = None;

        for r in &sorted_chunks {
            if doc_body.len() >= doc_body_cap {
                break;
            }

            let raw = if r.full_content.is_empty() {
                &r.content_preview
            } else {
                &r.full_content
            };
            let sanitized = sanitize_doc_content(raw);
            let is_consecutive = prev_chunk_index.is_some_and(|p| r.chunk_index == p + 1);
            let piece = if is_consecutive {
                trim_chunk_overlap(&doc_body, &sanitized)
            } else {
                sanitized.as_str()
            };
            if piece.trim().is_empty() {
                prev_chunk_index = Some(r.chunk_index);
                continue;
            }

            let sep = if doc_body.is_empty() {
                ""
            } else if is_consecutive {
                "\n"
            } else {
                "\n...\n"
            };

            let loc_header = format_location_header(r);
            let emit_loc = match (&loc_header, &prev_location) {
                (Some(cur), Some(prev)) if cur == prev => None,
                (Some(cur), _) => Some(cur.as_str()),
                (None, _) => None,
            };

            let prefix_len = sep.len() + emit_loc.map_or(0, str::len);
            if doc_body.len() + prefix_len >= doc_body_cap {
                break;
            }

            doc_body.push_str(sep);
            if let Some(loc) = emit_loc {
                doc_body.push_str(loc);
            }
            if loc_header.is_some() {
                prev_location = loc_header;
            }

            let remaining_in_doc = doc_body_cap.saturating_sub(doc_body.len());
            if piece.len() > remaining_in_doc {
                let mut end = remaining_in_doc;
                while end > 0 && !piece.is_char_boundary(end) {
                    end -= 1;
                }
                doc_body.push_str(&piece[..end]);
                break;
            } else {
                doc_body.push_str(piece);
            }

            prev_chunk_index = Some(r.chunk_index);
        }

        // 본문이 실제로 채워진 경우에만 문서 헤더 및 출처 등록 (팬텀 빈 출처 방지)
        if doc_body.trim().is_empty() {
            continue;
        }

        // 인용 점프 매핑 — 검색 score 순으로 앵커 수집(이웃 확장 청크는 뒤쪽).
        // page/location_hint는 위치정보 보유 첫 청크 값을 채택.
        let mut anchors: Vec<String> = Vec::new();
        let mut page_number: Option<i64> = None;
        let mut location_hint: Option<String> = None;
        for r in chunks.iter() {
            if anchors.len() < MAX_ANCHORS_PER_SOURCE {
                if let Some(a) = extract_anchor(r) {
                    if !anchors.contains(&a) {
                        anchors.push(a);
                    }
                }
            }
            if page_number.is_none() {
                page_number = r.page_number;
            }
            if location_hint.is_none() {
                location_hint = r.location_hint.clone();
            }
        }

        source_files.push(file_path.clone());
        sources.push(SourceRef {
            doc_num,
            file_path: file_path.clone(),
            file_name: file_name.clone(),
            page_number,
            location_hint,
            anchors,
        });

        context.push_str(&doc_header);
        context.push_str(&doc_body);
        context.push_str("\n\n");
    }

    (context, source_files, sources)
}

/// 파일 청크 텍스트 로드 (SQL LIMIT 기반 + 선택적 chunk_index 제외)
///
/// 종전에는 파일의 모든 chunk_id 와 본문을 SQLite 에서 통째로 읽은 뒤 앞부분 15KB만
/// 사용하고 나머지를 버렸다. `db::get_first_chunks_for_path` 로 예산에 비례하는
/// 청크 수만 `ORDER BY chunk_index ASC LIMIT ?` 로 읽어 대형 PDF/문서 I/O 를 최소화한다.
fn load_file_chunks_text_budgeted(
    conn: &rusqlite::Connection,
    file_path: &str,
    max_bytes: usize,
    exclude_indices: Option<&HashSet<i64>>,
    error_if_empty: bool,
) -> Result<String, String> {
    if max_bytes == 0 {
        return Ok(String::new());
    }

    // 평균 청크 크기(~600~1500B) 대비 넉넉하게 추정하되 대형 파일 풀스캔은 차단
    let exclude_extra = exclude_indices.map_or(0, HashSet::len);
    let max_chunks = ((max_bytes / 300) + 8 + exclude_extra).clamp(16, 200);

    let chunks = db::get_first_chunks_for_path(conn, file_path, max_chunks)
        .map_err(|e| format!("청크 로드 실패: {}", e))?;

    if chunks.is_empty() {
        if error_if_empty {
            return Err("이 파일의 인덱스가 없습니다. 폴더를 인덱싱해주세요.".to_string());
        }
        return Ok(String::new());
    }

    let mut text = String::new();
    let mut prev_chunk_index: Option<i64> = None;

    for chunk in &chunks {
        if exclude_indices.is_some_and(|ex| ex.contains(&chunk.chunk_index)) {
            continue;
        }
        if text.len() >= max_bytes {
            break;
        }
        let sanitized = sanitize_doc_content(&chunk.content);
        let is_consecutive = prev_chunk_index.is_some_and(|p| chunk.chunk_index == p + 1);
        let piece = if is_consecutive {
            trim_chunk_overlap(&text, &sanitized)
        } else {
            sanitized.as_str()
        };
        if piece.trim().is_empty() {
            prev_chunk_index = Some(chunk.chunk_index);
            continue;
        }

        let remaining = max_bytes.saturating_sub(text.len());
        if piece.len() > remaining {
            let mut end = remaining;
            while end > 0 && !piece.is_char_boundary(end) {
                end -= 1;
            }
            text.push_str(&piece[..end]);
            break;
        } else {
            text.push_str(piece);
            text.push('\n');
        }
        prev_chunk_index = Some(chunk.chunk_index);
    }

    Ok(text)
}

/// 요약 유형별 (최대 입력 컨텍스트 바이트, 출력 max_tokens 상한, Gemini thinkingBudget) 결정
fn summary_budget_for_type(summary_type: &str, user_max_tokens: u32) -> (usize, u32, Option<u32>) {
    match summary_type {
        "structured" => (MAX_CONTEXT_CHARS, user_max_tokens.min(2048), None),
        "keywords" => (10_000, user_max_tokens.min(768), Some(0)),
        _ => (8_000, user_max_tokens.min(512), Some(0)), // "brief" 또는 기본값
    }
}

/// 스트리밍 결과를 AiAnalysis DTO로 변환 헬퍼
fn to_analysis(
    response: crate::llm::LlmResponse,
    source_files: Vec<String>,
    sources: Vec<SourceRef>,
    elapsed: u64,
    model_name: &str,
) -> AiAnalysis {
    AiAnalysis {
        answer: response.text,
        source_files,
        sources,
        processing_time_ms: elapsed,
        model: model_name.to_string(),
        tokens_used: match (response.prompt_tokens, response.completion_tokens) {
            (Some(pt), Some(ct)) => Some(TokenUsage {
                prompt_tokens: pt,
                completion_tokens: ct,
                total_tokens: pt + ct,
            }),
            _ => None,
        },
    }
}

/// RAG 문서 검색: 1차 경량 하이브리드 검색 + 저결과·0건 폴백 (동기).
///
/// 하이브리드 검색은 임베딩 추론 + FTS 라 수백 ms 걸린다. async 태스크에서 바로 부르면
/// 그동안 tokio 워커 스레드가 묶여 같은 워커의 다른 IPC 가 밀리므로 spawn_blocking 에서 호출한다.
fn rag_retrieve(
    service: &crate::application::services::search_service::SearchService,
    search_query: &str,
    folder_scope: Option<&str>,
    parsed: &crate::search::nl_query::ParsedQuery,
    group_versions: bool,
) -> Result<Vec<SearchResult>, String> {
    let file_type = parsed.file_type.as_deref();
    let search_result = service.search_hybrid_for_rag(
        search_query,
        RAG_RETRIEVE_LIMIT,
        folder_scope,
        file_type,
        group_versions,
    );

    let results = search_result
        .map_err(|e| format!("검색 실패: {}", e))?
        .results;

    // NL 파서가 추출한 필터 적용 (exclude, file_type)
    // ⚠ date_filter는 RAG에 적용하지 않음:
    //   "2026년 노인일자리"에서 "2026년"은 문서 내용의 연도이지 파일 수정일이 아님.
    //   파일 수정일 필터를 걸면 관련 문서를 놓칠 수 있음.
    //   연도는 키워드로 FTS 검색에 반영됨.
    let mut results: Vec<_> = results
        .into_iter()
        .filter(|r| smart_apply_exclude_filter(r, &parsed.exclude_keywords))
        .filter(|r| smart_apply_file_type_filter(r, &parsed.file_type))
        .collect();

    // 저결과 폴백 — 복합명사 접미사 때문에 매칭이 빈약할 수 있음.
    // 예: "예산액"으로 4건만 걸릴 때 "예산"으로 재검색해서 커버리지 확보.
    // 한국어에서 "예산액/집행률/사용량" 같은 복합명사가 FTS5 토큰 경계로
    // 쪼개지거나 원본에 다른 표기로 존재하는 경우를 구제한다.
    if results.len() < RAG_LOW_RESULTS_THRESHOLD {
        if let Some(fallback_query) = strip_suffix_variants(search_query) {
            tracing::debug!(
                "RAG 저결과 폴백: '{}' ({} hits) → '{}'",
                search_query,
                results.len(),
                fallback_query
            );
            if let Ok(fallback_resp) = service.search_hybrid_for_rag(
                &fallback_query,
                RAG_RETRIEVE_LIMIT,
                folder_scope,
                file_type,
                group_versions,
            ) {
                let existing: HashSet<(String, i64)> = results
                    .iter()
                    .map(|r| (r.file_path.clone(), r.chunk_index))
                    .collect();

                let additional = fallback_resp
                    .results
                    .into_iter()
                    .filter(|r| smart_apply_exclude_filter(r, &parsed.exclude_keywords))
                    .filter(|r| smart_apply_file_type_filter(r, &parsed.file_type))
                    .filter(|r| !existing.contains(&(r.file_path.clone(), r.chunk_index)));

                for r in additional {
                    results.push(r);
                }
                results.truncate(RAG_RETRIEVE_LIMIT);
                tracing::debug!("RAG 폴백 병합 후 {} hits", results.len());
            }
        }
    }

    // 최장 단어 폴백 — NL 파서가 "관련"/"요약" 같은 자연어 보조어까지 키워드로 잡아서
    // FTS AND 쿼리가 과도하게 좁아진 경우 구제. "금연도시 관련 요약" → "금연도시"만
    // 단독 검색. 2글자 이상, 원본과 달라야 하고 공백 2개 이상 포함된 쿼리에만 적용.
    if results.is_empty() && search_query.split_whitespace().count() >= 2 {
        if let Some(longest) = search_query
            .split_whitespace()
            .filter(|w| w.chars().count() >= 2)
            .max_by_key(|w| w.chars().count())
        {
            tracing::debug!("RAG 0건 폴백: 최장 단어 '{}' 재시도", longest);
            if let Ok(resp) = service.search_hybrid_for_rag(
                longest,
                RAG_RETRIEVE_LIMIT,
                folder_scope,
                file_type,
                group_versions,
            ) {
                results = resp
                    .results
                    .into_iter()
                    .filter(|r| smart_apply_exclude_filter(r, &parsed.exclude_keywords))
                    .filter(|r| smart_apply_file_type_filter(r, &parsed.file_type))
                    .take(RAG_RETRIEVE_LIMIT)
                    .collect();
                tracing::debug!("RAG 최장단어 폴백 결과 {} hits", results.len());
            }
        }
    }

    Ok(results)
}

// ── 커맨드 ──────────────────────────────────────────────

/// RAG 질문 (스트리밍) — 전체 인덱스 기반
#[tauri::command]
pub async fn ask_ai(
    query: String,
    folder_scope: Option<String>,
    request_id: String,
    app: AppHandle,
    state: State<'_, RwLock<AppContainer>>,
) -> ApiResult<()> {
    if query.trim().is_empty() {
        return Err(ApiError::Validation("질문을 입력해주세요.".to_string()));
    }
    if query.chars().count() > MAX_QUERY_LEN {
        return Err(ApiError::Validation(format!(
            "질문이 너무 깁니다 (최대 {}자)",
            MAX_QUERY_LEN
        )));
    }

    let (client, service, config, tokenizer, db_path, group_versions, provider_str, model_name) = {
        let container = state.read()?;
        let client = build_llm_client(&container)?;
        let service = container.search_service();
        let settings = container.get_settings();
        let config = GenerateConfig {
            temperature: settings.ai_temperature,
            max_tokens: settings.ai_max_tokens,
            system_prompt: Some(QA_SYSTEM_PROMPT.to_string()),
            thinking_budget: None,
        };
        let tokenizer = container.get_tokenizer().ok();
        let db_path = container.db_path.clone();
        let group_versions = settings.group_versions;
        let provider_str = provider_key(&settings.ai_provider).to_string();
        let model_name = settings.ai_model.clone();
        (
            client,
            service,
            config,
            tokenizer,
            db_path,
            group_versions,
            provider_str,
            model_name,
        )
    };

    // 이전 요청 취소 먼저 수행 (세마포어 슬롯이 빠르게 회수되도록 try_acquire 앞에 배치)
    let cancel_token = rotate_cancel_token(&AI_CANCEL);

    // 동시 AI 요청 제한
    let permit = AI_SEMAPHORE.try_acquire().map_err(|_| {
        ApiError::AiError("AI 요청이 너무 많습니다. 잠시 후 다시 시도해주세요.".to_string())
    })?;

    let query_clone = query.clone();
    let app_clone = app.clone();
    let rid = request_id.clone();

    tauri::async_runtime::spawn(async move {
        // permit을 태스크 완료까지 보유하여 동시 요청 제한 보장
        let _permit = permit;
        let start = Instant::now();

        // 0. QA 응답 캐시 조회 (인덱스 지문 기반 자동 무효화 — 히트 시 검색·LLM 모두 생략)
        let db_path_for_fp = db_path.clone();
        let db_fp = tokio::task::spawn_blocking(move || {
            db::get_connection(&db_path_for_fp)
                .map(|c| query_db_fingerprint(&c))
                .unwrap_or((0, 0))
        })
        .await
        .unwrap_or((0, 0));

        if cancel_token.load(Ordering::Relaxed) {
            return;
        }

        let cache_key = QaCacheKey {
            normalized_query: normalize_cache_query(&query_clone),
            folder_scope: folder_scope.clone(),
            db_fingerprint: db_fp,
            provider: provider_str,
            model: model_name.clone(),
            temp_x100: (config.temperature * 100.0).round() as i32,
            group_versions,
        };

        if let Some(mut cached) = QA_CACHE.lock().ok().and_then(|mut c| c.get(&cache_key)) {
            cached.processing_time_ms = start.elapsed().as_millis() as u64;
            tracing::debug!("RAG QA cache hit: '{}'", query_clone);
            let _ = app_clone.emit(
                "ai-complete",
                AiCompleteEvent {
                    request_id: rid,
                    analysis: cached,
                },
            );
            return;
        }

        // 자연어 질문에서 키워드 추출
        // 토크나이저가 있으면 형태소 분석으로 명사만 추출 (의문사/조사 자동 제거)
        let parsed = match tokenizer.as_ref() {
            Some(tok) => NlQueryParser::parse_with_tokenizer(&query_clone, tok.as_ref()),
            None => NlQueryParser::parse(&query_clone),
        };
        // RAG에서는 날짜를 키워드에 포함 (문서 내용 연도 검색용)
        use chrono::Datelike;
        let mut search_query = if parsed.keywords.is_empty() {
            query_clone.clone()
        } else {
            parsed.keywords.clone()
        };
        if let Some(ref df) = parsed.date_filter {
            let year_str = match df {
                crate::search::nl_query::DateFilter::Year(y) => Some(y.to_string()),
                crate::search::nl_query::DateFilter::LastYear => {
                    Some((chrono::Utc::now().naive_utc().date().year() - 1).to_string())
                }
                crate::search::nl_query::DateFilter::ThisYear => {
                    Some(chrono::Utc::now().naive_utc().date().year().to_string())
                }
                _ => None,
            };
            if let Some(y) = year_str {
                if !search_query.contains(&y) {
                    search_query = format!("{} {}", y, search_query);
                }
            }
        }

        tracing::debug!("RAG 검색쿼리: '{}' (원본: '{}')", search_query, query_clone);

        // 검색 전 취소 확인
        if cancel_token.load(Ordering::Relaxed) {
            return;
        }

        let retrieval = {
            let search_query = search_query.clone();
            tokio::task::spawn_blocking(move || {
                rag_retrieve(
                    &service,
                    &search_query,
                    folder_scope.as_deref(),
                    &parsed,
                    group_versions,
                )
            })
            .await
        };
        let mut results = match retrieval {
            Ok(Ok(results)) => results,
            Ok(Err(error)) => {
                tracing::error!("RAG {}", error);
                let _ = app_clone.emit(
                    "ai-error",
                    AiErrorEvent {
                        request_id: rid,
                        error,
                    },
                );
                return;
            }
            Err(e) => {
                tracing::error!("RAG 검색 태스크 실패: {}", e);
                let _ = app_clone.emit(
                    "ai-error",
                    AiErrorEvent {
                        request_id: rid,
                        error: format!("처리 중 오류: {}", e),
                    },
                );
                return;
            }
        };

        // lineage collapse — group_versions 설정이 켜졌을 때 같은 lineage 의
        // 중복 버전을 접어 컨텍스트 예산이 버전 문서들로 잠식되는 현상을 방지.
        // 검색 경로(commands/search.rs) 는 이미 collapse 를 적용하지만 RAG 는 service 를
        // 직접 호출하기 때문에 여기서 한 번 더 걸어준다.
        if group_versions {
            let before = results.len();
            results = collapse_by_lineage(results);
            if before != results.len() {
                tracing::debug!(
                    "RAG lineage collapse: {} → {} ({} 버전 접힘)",
                    before,
                    results.len(),
                    before - results.len()
                );
            }
        }

        // 이웃 청크 확장 — 표/리스트가 청크 경계에서 잘리는 문제 해결.
        // 검색으로 걸린 청크의 ±RAG_NEIGHBOR_RADIUS 범위 청크를 DB에서 추가 로드하여
        // 같은 파일 내 문맥 연속성을 확보한다.
        let results = expand_with_neighbors(results, &db_path).await;

        if results.is_empty() {
            let _ = app_clone.emit(
                "ai-error",
                AiErrorEvent {
                    request_id: rid,
                    error: format!(
                        "'{}' 관련 문서를 찾지 못했습니다. 더 일반적인 키워드로 시도해보세요 \
                         (예: 조사·서술어 제거, 핵심 명사만 사용).",
                        query_clone
                    ),
                },
            );
            return;
        }

        // LLM 호출 전 취소 확인
        if cancel_token.load(Ordering::Relaxed) {
            return;
        }

        let (context, source_files, sources) = build_rag_context(&results);
        // 시스템 프롬프트는 GenerateConfig::system_prompt 로 분리 전송 (prefix 캐싱 + 인젝션 격리)
        let prompt = format!(
            "--- 문서 내용 ---\n{}\n--- 질문 ---\n{}",
            context, query_clone
        );

        let app_for_token = app_clone.clone();
        let rid_for_token = rid.clone();
        let cancel_for_stream = Arc::clone(&cancel_token);
        let stream_result = tokio::task::spawn_blocking(move || {
            client.generate_stream(
                &prompt,
                &config,
                &|token| {
                    let _ = app_for_token.emit(
                        "ai-token",
                        AiTokenEvent {
                            request_id: rid_for_token.clone(),
                            token: token.to_string(),
                        },
                    );
                },
                &cancel_for_stream,
            )
        })
        .await;

        let elapsed = start.elapsed().as_millis() as u64;

        // 취소된 요청은 이벤트 발행하지 않음
        if cancel_token.load(Ordering::Relaxed) {
            return;
        }

        match stream_result {
            Ok(Ok(response)) => {
                let analysis = to_analysis(response, source_files, sources, elapsed, &model_name);
                if let Ok(mut cache) = QA_CACHE.lock() {
                    cache.insert_bounded(cache_key, analysis.clone());
                }
                let _ = app_clone.emit(
                    "ai-complete",
                    AiCompleteEvent {
                        request_id: rid,
                        analysis,
                    },
                );
            }
            Ok(Err(e)) => {
                tracing::error!("LLM 생성 실패: {}", e);
                let _ = app_clone.emit(
                    "ai-error",
                    AiErrorEvent {
                        request_id: rid,
                        error: e,
                    },
                );
            }
            Err(e) => {
                tracing::error!("LLM 태스크 실패: {}", e);
                let _ = app_clone.emit(
                    "ai-error",
                    AiErrorEvent {
                        request_id: rid,
                        error: format!("처리 중 오류: {}", e),
                    },
                );
            }
        }
    });

    Ok(())
}

/// 단일 파일 기반 QA (스트리밍) — ai-file-* 이벤트 사용
#[tauri::command]
pub async fn ask_ai_file(
    file_path: String,
    query: String,
    request_id: String,
    app: AppHandle,
    state: State<'_, RwLock<AppContainer>>,
) -> ApiResult<()> {
    if query.trim().is_empty() {
        return Err(ApiError::Validation("질문을 입력해주세요.".to_string()));
    }
    if query.chars().count() > MAX_QUERY_LEN {
        return Err(ApiError::Validation(format!(
            "질문이 너무 깁니다 (최대 {}자)",
            MAX_QUERY_LEN
        )));
    }
    if file_path.trim().is_empty() {
        return Err(ApiError::Validation(
            "파일 경로가 비어있습니다.".to_string(),
        ));
    }

    let (client, db_path, config, service, tokenizer, provider_str, model_name) = {
        let container = state.read()?;
        let client = build_llm_client(&container)?;
        let db_path = container.db_path.clone();
        let settings = container.get_settings();
        let config = GenerateConfig {
            temperature: settings.ai_temperature,
            max_tokens: settings.ai_max_tokens,
            system_prompt: Some(FILE_QA_SYSTEM_PROMPT.to_string()),
            thinking_budget: None,
        };
        let service = container.search_service();
        let tokenizer = container.get_tokenizer().ok();
        let provider_str = provider_key(&settings.ai_provider).to_string();
        let model_name = settings.ai_model.clone();
        (
            client,
            db_path,
            config,
            service,
            tokenizer,
            provider_str,
            model_name,
        )
    };

    // 이전 파일 QA 요청 취소 먼저 수행 (세마포어 슬롯 조기 회수)
    let cancel_token = rotate_cancel_token(&AI_FILE_CANCEL);

    // 동시 AI 요청 제한
    let permit = AI_SEMAPHORE.try_acquire().map_err(|_| {
        ApiError::AiError("AI 요청이 너무 많습니다. 잠시 후 다시 시도해주세요.".to_string())
    })?;

    let app_clone = app.clone();
    let file_path_clone = file_path.clone();
    let rid = request_id.clone();
    let query_clone = query.clone();

    tauri::async_runtime::spawn(async move {
        // permit을 태스크 완료까지 보유하여 동시 요청 제한 보장
        let _permit = permit;
        let start = Instant::now();

        // 0. 단일 파일 QA 캐시 조회 (파일 지문 기반 자동 무효화)
        let db_path_for_fp = db_path.clone();
        let fp_path = file_path_clone.clone();
        let file_fp = tokio::task::spawn_blocking(move || {
            db::get_connection(&db_path_for_fp)
                .map(|c| query_file_fingerprint(&c, &fp_path))
                .unwrap_or((0, 0, 0))
        })
        .await
        .unwrap_or((0, 0, 0));

        if cancel_token.load(Ordering::Relaxed) {
            return;
        }

        let cache_key = FileQaCacheKey {
            file_path: file_path_clone.clone(),
            file_fingerprint: file_fp,
            normalized_query: normalize_cache_query(&query_clone),
            provider: provider_str,
            model: model_name.clone(),
            temp_x100: (config.temperature * 100.0).round() as i32,
        };

        if let Some(mut cached) = FILE_QA_CACHE
            .lock()
            .ok()
            .and_then(|mut c| c.get(&cache_key))
        {
            cached.processing_time_ms = start.elapsed().as_millis() as u64;
            tracing::debug!(
                "File QA cache hit: '{}' on '{}'",
                query_clone,
                file_path_clone
            );
            let _ = app_clone.emit(
                "ai-file-complete",
                AiCompleteEvent {
                    request_id: rid,
                    analysis: cached,
                },
            );
            return;
        }

        // 1단계: 쿼리 기반으로 파일 내 관련 청크 검색 (타겟 검색)
        let parsed = match tokenizer.as_ref() {
            Some(tok) => NlQueryParser::parse_with_tokenizer(&query_clone, tok.as_ref()),
            None => NlQueryParser::parse(&query_clone),
        };
        let search_query = if parsed.keywords.is_empty() {
            query_clone.clone()
        } else {
            parsed.keywords.clone()
        };

        tracing::debug!(
            "파일 QA 검색쿼리: '{}' (원본: '{}', 파일: '{}')",
            search_query,
            query_clone,
            file_path_clone
        );

        let targeted_results = {
            let file_path = file_path_clone.clone();
            tokio::task::spawn_blocking(move || {
                service
                    .search_hybrid_in_file(&search_query, RAG_RETRIEVE_LIMIT, &file_path)
                    .map(|resp| resp.results)
                    .unwrap_or_default()
            })
            .await
            .unwrap_or_default()
        };

        if cancel_token.load(Ordering::Relaxed) {
            return;
        }

        // 2단계: 컨텍스트 빌드
        // - 검색 결과가 있으면 관련 청크 우선 사용 + 나머지 예산으로 **미포함** 순차 청크만 보충
        //   (종전에는 targeted_results 청크를 제외하지 않아 중소형 문서가 2배 중복 전송되었음)
        // - 검색 결과 없으면 순차 로딩 폴백
        let db_path_for_load = db_path.clone();
        let fp_for_load = file_path_clone.clone();
        let targeted_len = targeted_results.len();

        let content = if !targeted_results.is_empty() {
            let targeted_indices: HashSet<i64> =
                targeted_results.iter().map(|r| r.chunk_index).collect();
            let (targeted_ctx, _, _) = build_rag_context(&targeted_results);
            let targeted_chars = targeted_ctx.len();

            // 남은 예산으로 타겟에 포함되지 않은 앞부분 순차 청크만 보충
            if targeted_chars < MAX_CONTEXT_CHARS / 2 {
                let remaining_budget = MAX_CONTEXT_CHARS.saturating_sub(targeted_chars + 200);
                let sequential = tokio::task::spawn_blocking(move || {
                    let conn = db::get_connection(&db_path_for_load).ok()?;
                    load_file_chunks_text_budgeted(
                        &conn,
                        &fp_for_load,
                        remaining_budget,
                        Some(&targeted_indices),
                        false,
                    )
                    .ok()
                })
                .await
                .ok()
                .flatten()
                .unwrap_or_default();

                if sequential.trim().is_empty() {
                    targeted_ctx
                } else {
                    format!(
                        "[문서 앞부분]\n{}\n\n[질문 관련 부분]\n{}",
                        sequential, targeted_ctx
                    )
                }
            } else {
                targeted_ctx
            }
        } else {
            // 검색 결과 없음 → 순차 로딩 폴백 (LIMIT 기반)
            let result = tokio::task::spawn_blocking(move || {
                let conn = db::get_connection(&db_path_for_load)
                    .map_err(|e| format!("DB 연결 실패: {}", e))?;
                load_file_chunks_text_budgeted(&conn, &fp_for_load, MAX_CONTEXT_CHARS, None, true)
            })
            .await;

            match result {
                Ok(Ok(text)) => text,
                Ok(Err(e)) => {
                    let _ = app_clone.emit(
                        "ai-file-error",
                        AiErrorEvent {
                            request_id: rid,
                            error: e,
                        },
                    );
                    return;
                }
                Err(e) => {
                    let _ = app_clone.emit(
                        "ai-file-error",
                        AiErrorEvent {
                            request_id: rid,
                            error: format!("태스크 실패: {}", e),
                        },
                    );
                    return;
                }
            }
        };

        // LLM 호출 직전 취소 재확인 (청크 로드 중 취소된 경우 HTTP 호출 방지)
        if cancel_token.load(Ordering::Relaxed) {
            return;
        }

        tracing::debug!(
            "파일 QA 컨텍스트: {}B (타겟 청크 {}개)",
            content.len(),
            targeted_len
        );

        let prompt = format!("--- 문서 내용 ---\n{}\n--- 질문 ---\n{}", content, query);

        let app_for_token = app_clone.clone();
        let rid_for_token = rid.clone();
        let cancel_for_stream = Arc::clone(&cancel_token);
        let stream_result = tokio::task::spawn_blocking(move || {
            client.generate_stream(
                &prompt,
                &config,
                &|token| {
                    let _ = app_for_token.emit(
                        "ai-file-token",
                        AiTokenEvent {
                            request_id: rid_for_token.clone(),
                            token: token.to_string(),
                        },
                    );
                },
                &cancel_for_stream,
            )
        })
        .await;

        let elapsed = start.elapsed().as_millis() as u64;

        if cancel_token.load(Ordering::Relaxed) {
            return;
        }

        let source_files = vec![file_path.clone()];

        match stream_result {
            Ok(Ok(response)) => {
                // 파일 QA는 단일 파일 내부 점프라 sources 미생성(인용 점프 범위 밖)
                let analysis = to_analysis(response, source_files, vec![], elapsed, &model_name);
                if let Ok(mut cache) = FILE_QA_CACHE.lock() {
                    cache.insert_bounded(cache_key, analysis.clone());
                }
                let _ = app_clone.emit(
                    "ai-file-complete",
                    AiCompleteEvent {
                        request_id: rid,
                        analysis,
                    },
                );
            }
            Ok(Err(e)) => {
                tracing::error!("파일 QA LLM 실패: {}", e);
                let _ = app_clone.emit(
                    "ai-file-error",
                    AiErrorEvent {
                        request_id: rid,
                        error: e,
                    },
                );
            }
            Err(e) => {
                tracing::error!("파일 QA 태스크 실패: {}", e);
                let _ = app_clone.emit(
                    "ai-file-error",
                    AiErrorEvent {
                        request_id: rid,
                        error: format!("처리 중 오류: {}", e),
                    },
                );
            }
        }
    });

    Ok(())
}

/// AI 요약 (비스트리밍, 유형 선택 가능, 결과 TTL 캐시 적용)
///
/// - 동일 파일·동일 요약 유형 재요청 시 캐시에서 즉시 반환 (0 LLM 호출, <1ms).
/// - 요약 유형별 입력 예산/출력 max_tokens/thinking_budget 차등 적용으로 지연 및 비용 절감.
/// - 시스템 지시문을 `GenerateConfig::system_prompt` 로 분리 전송.
#[tauri::command]
pub async fn summarize_ai(
    file_path: String,
    summary_type: Option<String>,
    state: State<'_, RwLock<AppContainer>>,
) -> ApiResult<AiAnalysis> {
    if file_path.trim().is_empty() {
        return Err(ApiError::Validation(
            "파일 경로가 비어있습니다.".to_string(),
        ));
    }

    let stype = summary_type.unwrap_or_else(|| "brief".to_string());
    let system_prompt = summary_prompt_for_type(&stype);

    let (client, db_path, config, max_context_bytes, provider_str, model_name) = {
        let container = state.read()?;
        let client = build_llm_client(&container)?;
        let db_path = container.db_path.clone();
        let settings = container.get_settings();
        let (max_ctx, capped_tokens, thinking_budget) =
            summary_budget_for_type(&stype, settings.ai_max_tokens);
        let config = GenerateConfig {
            temperature: settings.ai_temperature.min(0.3),
            max_tokens: capped_tokens,
            system_prompt: Some(system_prompt.to_string()),
            thinking_budget,
        };
        let provider_str = provider_key(&settings.ai_provider).to_string();
        let model_name = settings.ai_model.clone();
        (client, db_path, config, max_ctx, provider_str, model_name)
    };

    let start = Instant::now();
    let file_path_for_result = file_path.clone();

    // 1. 캐시 조회 (세마포어 획득 전 — 캐시 히트 시 LLM 슬롯 소모 0)
    let db_path_for_fp = db_path.clone();
    let fp_path = file_path.clone();
    let file_fp = tokio::task::spawn_blocking(move || {
        db::get_connection(&db_path_for_fp)
            .map(|c| query_file_fingerprint(&c, &fp_path))
            .unwrap_or((0, 0, 0))
    })
    .await
    .unwrap_or((0, 0, 0));

    let cache_key = SummaryCacheKey {
        file_path: file_path.clone(),
        file_fingerprint: file_fp,
        summary_type: stype.clone(),
        provider: provider_str,
        model: model_name.clone(),
    };

    if let Some(mut cached) = SUMMARY_CACHE
        .lock()
        .ok()
        .and_then(|mut c| c.get(&cache_key))
    {
        cached.processing_time_ms = start.elapsed().as_millis() as u64;
        tracing::debug!("AI summary cache hit: '{}' ({})", file_path, stype);
        return Ok(cached);
    }

    // 2. 캐시 미스 시에만 동시 AI 요청 제한 적용
    let _permit = AI_SEMAPHORE.try_acquire().map_err(|_| {
        ApiError::AiError("AI 요청이 너무 많습니다. 잠시 후 다시 시도해주세요.".to_string())
    })?;

    let content = tokio::task::spawn_blocking(move || {
        let conn = db::get_connection(&db_path).map_err(|e| format!("DB 연결 실패: {}", e))?;
        load_file_chunks_text_budgeted(&conn, &file_path, max_context_bytes, None, true)
    })
    .await
    .map_err(|e| ApiError::AiError(format!("태스크 실패: {}", e)))?
    .map_err(ApiError::AiError)?;

    let prompt = format!("--- 문서 ---\n{}", content);

    let response = tokio::task::spawn_blocking(move || client.generate(&prompt, &config))
        .await
        .map_err(|e| ApiError::AiError(format!("태스크 실패: {}", e)))?
        .map_err(ApiError::AiError)?;

    let elapsed = start.elapsed().as_millis() as u64;

    let analysis = to_analysis(
        response,
        vec![file_path_for_result],
        vec![],
        elapsed,
        &model_name,
    );

    if let Ok(mut cache) = SUMMARY_CACHE.lock() {
        cache.insert_bounded(cache_key, analysis.clone());
    }

    Ok(analysis)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_result(
        file_path: &str,
        file_name: &str,
        chunk_index: i64,
        content: &str,
        page_number: Option<i64>,
    ) -> SearchResult {
        SearchResult {
            file_path: file_path.to_string(),
            file_name: file_name.to_string(),
            chunk_index,
            content_preview: String::new(),
            full_content: content.to_string(),
            score: 1.0,
            confidence: 80,
            match_type: MatchType::Keyword,
            highlight_ranges: vec![],
            page_number,
            start_offset: 0,
            location_hint: None,
            snippet: None,
            modified_at: None,
            size: None,
            has_hwp_pair: false,
            total_chunks: 0,
            lineage_id: None,
            lineage_role: None,
            version_label: None,
            version_count: 0,
            garbled: false,
        }
    }

    #[test]
    fn build_rag_context_enforces_per_file_cap_and_prevents_phantom_sources() {
        // 문서 1이 거대해도 MAX_PER_FILE_CONTEXT_BYTES 로 제한되어 문서 2·3이 정상 포함되어야 함
        let huge = "가".repeat(4_000); // ~12KB UTF-8
        let doc2 = "두 번째 문서의 핵심 예산 내역은 12억원입니다.".to_string();
        let results = vec![
            sample_result("/a/doc1.pdf", "doc1.pdf", 0, &huge, Some(1)),
            sample_result("/a/doc2.pdf", "doc2.pdf", 0, &doc2, Some(2)),
            sample_result("/a/empty.pdf", "empty.pdf", 0, "   ", Some(1)),
        ];

        let (ctx, files, sources) = build_rag_context(&results);
        assert!(ctx.contains("[문서1: doc1.pdf]"));
        assert!(
            ctx.contains("[문서2: doc2.pdf]") && ctx.contains("12억원"),
            "문서 1이 전체 예산을 독식해 문서 2가 밀려남"
        );
        // 빈 본문 문서는 팬텀 출처로 등록되면 안 된다
        assert_eq!(files.len(), 2);
        assert_eq!(sources.len(), 2);
        assert!(!ctx.contains("empty.pdf"));
        assert!(ctx.len() <= MAX_CONTEXT_CHARS + 32);
    }

    #[test]
    fn build_rag_context_merges_consecutive_chunks_trims_overlap_and_dedups_headers() {
        let overlap = "이 문장은 두 청크 사이에 정확히 겹치는 오버랩 구간입니다. ";
        let c0 = format!("첫 번째 단락 내용입니다. {}", overlap);
        let c1 = format!("{}두 번째 단락이 이어집니다.", overlap);
        let c5 = "다섯 번째 멀리 떨어진 청크입니다.";

        let results = vec![
            sample_result("/a/report.hwpx", "report.hwpx", 0, &c0, Some(3)),
            sample_result("/a/report.hwpx", "report.hwpx", 1, &c1, Some(3)),
            sample_result("/a/report.hwpx", "report.hwpx", 5, c5, Some(7)),
        ];

        let (ctx, _, _) = build_rag_context(&results);
        // 같은 페이지 헤더("(페이지 3)")는 1회만 출력
        assert_eq!(ctx.matches("(페이지 3)").count(), 1, "ctx:\n{ctx}");
        // 겹치는 overlap 문자열은 1회만 출력 (중복 토큰 절감)
        assert_eq!(ctx.matches(overlap).count(), 1, "ctx:\n{ctx}");
        // 연속 청크(0→1) 사이에는 `\n...\n` 없음, 비연속(1→5) 사이에는 `\n...\n` 유지
        assert_eq!(ctx.matches("\n...\n").count(), 1, "ctx:\n{ctx}");
        assert!(ctx.contains("두 번째 단락이 이어집니다."));
        assert!(ctx.contains("(페이지 7)"));
    }

    #[test]
    fn budgeted_chunk_loader_excludes_targeted_chunks_and_bounds_sql_reads() {
        let tmp = tempfile::tempdir().unwrap();
        let db_path = tmp.path().join("chunks_budget.db");
        db::init_database(&db_path).unwrap();
        let conn = db::get_connection(&db_path).unwrap();

        let file_path = "/docs/large_manual.pdf";
        let file_id = db::upsert_file_fts_only_with_garbled(
            &conn,
            file_path,
            "large_manual.pdf",
            "pdf",
            500_000,
            1_700_000_000,
            false,
        )
        .unwrap();

        for i in 0..80usize {
            let content = format!("청크번호_{:03} 본문 테스트 텍스트입니다. ", i).repeat(8);
            db::insert_chunk(
                &conn,
                file_id,
                i,
                &content,
                i * 200,
                (i + 1) * 200,
                Some(i + 1),
                None,
                None,
                None,
            )
            .unwrap();
        }

        // get_first_chunks_for_path 가 LIMIT 을 준수하는지 검증
        let first5 = db::get_first_chunks_for_path(&conn, file_path, 5).unwrap();
        assert_eq!(first5.len(), 5);
        assert_eq!(first5[0].chunk_index, 0);
        assert_eq!(first5[4].chunk_index, 4);

        // ask_ai_file 백필 시 이미 선택된 targeted chunk [0, 1, 2] 는 제외되어야 함 (2× 중복 버그 수정)
        let targeted: HashSet<i64> = [0, 1, 2].into_iter().collect();
        let backfill =
            load_file_chunks_text_budgeted(&conn, file_path, 2_000, Some(&targeted), false)
                .unwrap();
        assert!(!backfill.contains("청크번호_000"));
        assert!(!backfill.contains("청크번호_001"));
        assert!(!backfill.contains("청크번호_002"));
        assert!(backfill.contains("청크번호_003"));
        assert!(backfill.len() <= 2_000);
    }

    #[test]
    fn ttl_cache_bounds_eviction_and_summary_budgets_apply_correctly() {
        let mut cache: TtlCache<String, i32> = TtlCache::new(2, Duration::from_secs(60));
        cache.insert_bounded("k1".to_string(), 1);
        cache.insert_bounded("k2".to_string(), 2);
        assert_eq!(cache.get(&"k1".to_string()), Some(1));

        // 용량(2) 초과 시 가장 오래된 엔트리 퇴거
        cache.insert_bounded("k3".to_string(), 3);
        assert_eq!(cache.entries.len(), 2);
        assert_eq!(cache.get(&"k3".to_string()), Some(3));

        // 요약 유형별 예산·토큰 상한·thinkingBudget 검증
        let (brief_ctx, brief_tok, brief_think) = summary_budget_for_type("brief", 4096);
        assert_eq!(brief_ctx, 8_000);
        assert_eq!(brief_tok, 512);
        assert_eq!(brief_think, Some(0));

        let (kw_ctx, kw_tok, kw_think) = summary_budget_for_type("keywords", 4096);
        assert_eq!(kw_ctx, 10_000);
        assert_eq!(kw_tok, 768);
        assert_eq!(kw_think, Some(0));

        let (st_ctx, st_tok, st_think) = summary_budget_for_type("structured", 4096);
        assert_eq!(st_ctx, MAX_CONTEXT_CHARS);
        assert_eq!(st_tok, 2048);
        assert_eq!(st_think, None);

        // 사용자 설정이 상한보다 낮으면 사용자 설정 존중
        assert_eq!(summary_budget_for_type("brief", 256).1, 256);
    }

    #[test]
    fn cancel_rotation_and_global_cancel_mark_active_tokens() {
        let slot = Mutex::new(Arc::new(AtomicBool::new(false)));
        let t1 = rotate_cancel_token(&slot);
        assert!(!t1.load(Ordering::Acquire));

        let t2 = rotate_cancel_token(&slot);
        assert!(t1.load(Ordering::Acquire), "이전 토큰은 즉시 취소되어야 함");
        assert!(!t2.load(Ordering::Acquire));

        cancel_current_slot(&slot);
        assert!(t2.load(Ordering::Acquire), "현재 토큰도 취소되어야 함");
    }

    #[test]
    fn to_analysis_records_actual_model_name() {
        let resp = crate::llm::LlmResponse {
            text: "ok".to_string(),
            prompt_tokens: Some(100),
            completion_tokens: Some(25),
        };
        let a = to_analysis(resp, vec!["a.pdf".into()], vec![], 42, "qwen3.6-35b-a3b");
        assert_eq!(a.model, "qwen3.6-35b-a3b");
        assert_eq!(a.tokens_used.unwrap().total_tokens, 125);
    }
}
