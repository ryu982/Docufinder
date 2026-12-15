//! 문서 DB 저장(FTS 전용, 트랜잭션 없음)과 단일 파일 FTS 인덱싱.

use super::{IndexError, IndexResult, FTS_TOKENIZER};
use crate::db;
use crate::indexer::collector::save_file_metadata_only;
use crate::ocr::OcrEngine;
use crate::parsers::{parse_file, ParsedDocument};
use crate::tokenizer::TextTokenizer;

use rusqlite::Connection;
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::time::UNIX_EPOCH;

/// 문서를 DB에 저장 - FTS만 (트랜잭션 없음, 배치용)
///
/// `tokenizer`: 형태소 분석기가 있으면 FTS에 형태소 토큰도 함께 인덱싱.
/// unicode61 토크나이저의 한국어 토큰화 한계를 보완하여 검색 재현율 향상.
/// `precomputed_tokens`: 파싱 풀이 선계산한 청크별 형태소 토큰 (T3-3).
/// `Some` 이면 인라인 tokenize 를 건너뛴다 (배치 파이프라인 경로).
pub(crate) fn save_document_to_db_fts_only_no_tx(
    conn: &Connection,
    path: &Path,
    document: ParsedDocument,
    tokenizer: Option<&dyn crate::tokenizer::TextTokenizer>,
    vector_index: Option<&crate::search::vector::VectorIndex>,
    precomputed_tokens: Option<Vec<Option<String>>>,
) -> Result<usize, IndexError> {
    let path_str = path.to_string_lossy().to_string();

    let metadata = fs::metadata(path).map_err(|e| IndexError::IoError(e.to_string()))?;
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("unknown")
        .to_string();
    let file_type = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    let size = i64::try_from(metadata.len()).unwrap_or(i64::MAX);
    let modified_at = metadata
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);

    // 복사 시 깨지는 문서(PDF CID/ToUnicode 누락, HWP/HWPX PUA 커스텀폰트) 판정 —
    // upsert 전에 미리 계산해 단일 UPSERT 로 함께 저장(별도 UPDATE files SET garbled 제거).
    //
    // 판정 자체를 pdf/hwp/hwpx 로 게이팅한다. 그 외 타입(docx/xlsx/txt 등)은 판정 생략 →
    // 중/일 문서 오탐 배지를 원천 차단(항상 false = 깨끗함).
    let garbled_flag = if matches!(file_type.as_str(), "pdf" | "hwp" | "hwpx") {
        // 파서 힌트 OR — OCR 이 본문을 대체하면 chunks 는 깨끗해져 아래 판정이 놓치지만,
        // 원본 텍스트층이 깨졌다는 사실(복사 시 깨짐)은 그대로다.
        document.garbled_hint || {
            let joined: String = document
                .chunks
                .iter()
                .map(|c| c.content.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            crate::parsers::pdf::looks_like_garbage_text(&joined)
        }
    } else {
        false
    };

    // upsert_file_fts_only_with_garbled 사용 (vector_indexed_at = NULL + garbled 동시 기록)
    let file_id = db::upsert_file_fts_only_with_garbled(
        conn,
        &path_str,
        &file_name,
        &file_type,
        size,
        modified_at,
        garbled_flag,
    )
    .map_err(|e| IndexError::DbError(e.to_string()))?;

    // Lineage 부여 — 같은 stem/폴더의 기존 canonical과 점수 비교 후 승자 지정
    if let Err(e) = crate::indexer::lineage::assign_for_file(
        conn,
        file_id,
        &path_str,
        &file_name,
        Some(modified_at),
    ) {
        tracing::warn!("lineage assign failed for {}: {}", path_str, e);
    }

    // 기존 청크가 있는 재인덱싱 파일만 구 벡터 + 구 청크를 제거한다.
    // 신규 파일은 기존 청크가 0개이므로 delete_chunks_for_file_no_tx (FTS 서브쿼리 포함 2회 DELETE) 생략.
    match db::get_chunk_ids_for_file(conn, file_id) {
        Ok(old_chunk_ids) => {
            if !old_chunk_ids.is_empty() {
                if let Some(vi) = vector_index {
                    for chunk_id in old_chunk_ids {
                        if let Err(e) = vi.remove(chunk_id) {
                            tracing::debug!("stale vector remove failed {}: {}", chunk_id, e);
                        }
                    }
                }
                db::delete_chunks_for_file_no_tx(conn, file_id)
                    .map_err(|e| IndexError::DbError(e.to_string()))?;
            }
        }
        Err(e) => {
            tracing::warn!("stale chunk 조회 실패 {}: {}", path_str, e);
            db::delete_chunks_for_file_no_tx(conn, file_id)
                .map_err(|e| IndexError::DbError(e.to_string()))?;
        }
    }

    let chunks_count = document.chunks.len();

    let mut tokenize_panics: usize = 0;
    let mut precomputed_tokens = precomputed_tokens;

    for (idx, chunk) in document.chunks.into_iter().enumerate() {
        // 형태소 분석기가 있으면 FTS에 순수 추가 형태소만 함께 저장 (원문 이중 색인 방지).
        // 배치 경로는 파싱 풀 선계산분(precomputed_tokens)을 사용 (T3-3).
        let extra_tokens = match precomputed_tokens.as_mut() {
            Some(tokens) => {
                let t = tokens.get_mut(idx).and_then(Option::take);
                if t.is_none() {
                    tokenize_panics += 1;
                }
                t
            }
            None => tokenizer.and_then(|tok| {
                let content = &chunk.content;
                match catch_unwind(AssertUnwindSafe(|| tok.tokenize_fts_extra(content))) {
                    Ok(morphemes) => Some(morphemes.join(" ")),
                    Err(_) => {
                        tokenize_panics += 1;
                        None
                    }
                }
            }),
        };

        db::insert_chunk(
            conn,
            file_id,
            idx,
            &chunk.content,
            chunk.start_offset,
            chunk.end_offset,
            chunk.page_number,
            chunk.page_end,
            chunk.location_hint.as_deref(),
            extra_tokens.as_deref(),
        )
        .map_err(|e| IndexError::DbError(e.to_string()))?;
    }

    if tokenize_panics > 0 {
        tracing::warn!(
            "[FTS] Tokenizer panicked on {}/{} chunks of {} (indexed without morphemes)",
            tokenize_panics,
            chunks_count,
            path_str
        );
    }

    tracing::debug!("[FTS] Indexed: {} ({} chunks)", path_str, chunks_count);

    Ok(chunks_count)
}

// ==================== 단일 파일 FTS 인덱싱 (manager용) ====================

/// `force_ocr`: PDF 를 kordoc `--ocr-force`(전 페이지 강제 재인식)로 파싱 —
/// "OCR로 다시 읽기" 단건 재인덱싱 전용.
pub(crate) fn index_file_fts_only_no_tx_opts(
    conn: &Connection,
    path: &Path,
    ocr_engine: Option<&OcrEngine>,
    vector_index: Option<&crate::search::vector::VectorIndex>,
    force_ocr: bool,
) -> Result<IndexResult, IndexError> {
    let parsed = if force_ocr {
        crate::parsers::parse_file_force_ocr(path, ocr_engine)
    } else {
        parse_file(path, ocr_engine)
    };
    let document = match parsed {
        Ok(doc) => doc,
        Err(crate::parsers::ParseError::CloudPlaceholder(_)) => {
            // 클라우드 placeholder: 본문 hydrate 회피, 메타데이터만 저장.
            save_file_metadata_only(conn, path, vector_index)
                .map_err(|e| IndexError::DbError(e.to_string()))?;
            return Ok(IndexResult {
                file_path: path.to_string_lossy().to_string(),
                chunks_count: 0,
                vectors_count: 0,
                total_chars: 0,
            });
        }
        Err(e) => return Err(IndexError::ParseError(e.to_string())),
    };
    // parse_file 이 전문 content 를 비우므로(T2-5) 청크 길이합으로 집계
    // (청크 overlap 만큼 과대집계되나 이 필드는 통계 메타데이터일 뿐이다)
    let total_chars = document.chunks.iter().map(|c| c.content.len()).sum();

    let chunks_count = save_document_to_db_fts_only_no_tx(
        conn,
        path,
        document,
        FTS_TOKENIZER.as_ref().map(|t| t as &dyn TextTokenizer),
        vector_index,
        None, // 단건 경로 — 인라인 tokenize (파싱 풀 없음)
    )?;

    Ok(IndexResult {
        file_path: path.to_string_lossy().to_string(),
        chunks_count,
        vectors_count: 0,
        total_chars,
    })
}
