//! 텍스트 토크나이저 모듈
//!
//! 한국어 형태소 분석을 통해 FTS5 검색 품질을 개선합니다.

pub mod lindera_ko;

pub use lindera_ko::LinderaKoTokenizer;

/// 텍스트 토크나이저 trait
///
/// FTS5 인덱싱 및 검색 쿼리 토큰화에 사용됩니다.
pub trait TextTokenizer: Send + Sync {
    /// 텍스트를 토큰 목록으로 분해
    fn tokenize(&self, text: &str) -> Vec<String>;

    /// FTS5 원문 뒤에 추가로 인덱싱할 순수 추가 형태소만 반환.
    ///
    /// `db::insert_chunk` 가 원문 `content` 를 이미 FTS5 에 넣으므로, 원문에 그대로
    /// 존재하는 어절을 다시 넣으면 FTS5 색인이 ~40% 비대해지고 쓰기 비용이 증가한다.
    /// 기본 구현은 `tokenize` 로 폴백하며, `LinderaKoTokenizer` 가 중복 제외 버전을 제공한다.
    fn tokenize_fts_extra(&self, text: &str) -> Vec<String> {
        self.tokenize(text)
    }

    /// FTS5 저장용 토큰화된 문자열 반환 (공백 구분)
    fn tokenize_for_fts(&self, text: &str) -> String {
        self.tokenize_fts_extra(text).join(" ")
    }

    /// 검색 쿼리 토큰화 (FTS5 prefix 매칭용)
    ///
    /// 각 토큰에 쌍따옴표와 와일드카드를 적용합니다.
    /// 예: "사용했습니다" → "\"사용\"* \"하\"* \"았\"* \"습니다\"*"
    fn tokenize_query(&self, query: &str) -> String;

    /// 텍스트에서 명사만 추출 (NNG: 일반명사, NNP: 고유명사)
    ///
    /// 자연어 질의에서 핵심 키워드를 추출할 때 사용.
    /// 조사, 어미, 의문사 등 문법 요소를 자동으로 제거합니다.
    fn extract_nouns(&self, text: &str) -> Vec<String>;
}
