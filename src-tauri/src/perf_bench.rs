//! 성능 계측 하니스 — `#[cfg(test)]` 이므로 릴리스 바이너리에는 포함되지 않는다.
//!
//! 실행:
//! ```sh
//! source ~/.cargo/env
//! cargo test --release --manifest-path src-tauri/Cargo.toml --lib perf_ -- --nocapture --test-threads=1
//! ```
//!
//! 최적화 전후로 같은 명령을 돌려 min/median 을 비교한다. 마이크로벤치라
//! 모델·동시성·메모리 성격의 최적화(임베딩 배치, spawn_blocking, resume 피크)는
//! 여기서 잡히지 않는다 — 토큰화·파서 등 CPU 경로 전용이다.

#[cfg(test)]
mod perf {
    use crate::tokenizer::{LinderaKoTokenizer, TextTokenizer};
    use std::hint::black_box;
    use std::time::Instant;

    /// warmup 후 iters 회 측정해 min/median/mean(ms) 을 출력한다.
    fn measure(name: &str, warmup: u32, iters: u32, mut f: impl FnMut()) {
        for _ in 0..warmup {
            f();
        }
        let mut samples = Vec::with_capacity(iters as usize);
        for _ in 0..iters {
            let t = Instant::now();
            f();
            samples.push(t.elapsed().as_nanos());
        }
        samples.sort_unstable();
        let min = samples[0] as f64 / 1e6;
        let median = samples[iters as usize / 2] as f64 / 1e6;
        let mean = samples.iter().sum::<u128>() as f64 / iters as f64 / 1e6;
        eprintln!(
            "[perf] {name:<32} min={min:>9.4}ms  median={median:>9.4}ms  mean={mean:>9.4}ms  (n={iters})"
        );
    }

    /// 실제 공문/정부문서와 유사한 한국어 본문. `repeat` 로 청크/문서 크기를 조절한다.
    /// 명사 중복이 섞여 dedup(contains 스캔) 경로가 실제처럼 동작한다.
    fn korean_text(repeat: usize) -> String {
        const PARA: &str = "고용노동부는 2024년 상반기 사업장 지도점검 결과를 발표하였다. \
            이번 점검은 산업안전보건법 및 근로기준법 위반 여부를 중심으로 진행되었으며, \
            전국 사업장 가운데 제조업과 건설업 분야를 우선 대상으로 선정하였다. \
            점검 결과 임금체불 사업장에 대해서는 시정지시를 내리고 개선계획서를 제출받았다. \
            안전보건관리책임자 미선임 사업장은 과태료 부과 대상에 포함되었으며, \
            재해예방 조치가 미흡한 경우 작업중지 명령을 병행하였다. ";
        PARA.repeat(repeat)
    }

    #[test]
    fn perf_tokenize_chunk() {
        let tok = LinderaKoTokenizer::new().expect("tokenizer init");
        // 인덱싱은 청크(~600자)마다 tokenize 호출 — repeat=3 이 실제 청크 크기에 근접
        let chunk = korean_text(3);
        measure("tokenize 청크(~600자)", 30, 300, || {
            black_box(tok.tokenize(black_box(&chunk)));
        });
    }

    #[test]
    fn perf_tokenize_large() {
        // O(n^2) dedup 확대 관찰용: 큰 텍스트를 한 번에 tokenize (contains 스캔 폭증 구간)
        let tok = LinderaKoTokenizer::new().expect("tokenizer init");
        let big = korean_text(20);
        measure("tokenize 대형(~3800자)", 20, 100, || {
            black_box(tok.tokenize(black_box(&big)));
        });
    }

    #[test]
    fn perf_extract_nouns_doc() {
        // extract_nouns 는 문서 전체 대상 — 토큰 수가 많아 O(n^2) dedup 이 두드러진다
        let tok = LinderaKoTokenizer::new().expect("tokenizer init");
        let doc = korean_text(20);
        measure("extract_nouns 문서(~3800자)", 20, 100, || {
            black_box(tok.extract_nouns(black_box(&doc)));
        });
    }

    #[test]
    fn perf_tokenize_fts_extra_savings() {
        let tok = LinderaKoTokenizer::new().expect("tokenizer init");
        let ko_chunk = korean_text(3);
        let en_chunk = "Quarterly financial performance report 2026 Q1 operating margin expansion \
            driven by cloud infrastructure efficiency and disciplined capital allocation. "
            .repeat(6);

        let full_ko = tok.tokenize(&ko_chunk).join(" ");
        let extra_ko = tok.tokenize_fts_extra(&ko_chunk).join(" ");
        let extra_en = tok.tokenize_fts_extra(&en_chunk).join(" ");

        let ko_reduction_pct = (1.0 - (extra_ko.len() as f64 / full_ko.len() as f64)) * 100.0;
        eprintln!(
            "[perf] FTS extra 한글 바이트 절감: full={}B → extra={}B ({:.1}% 감소), 비한글 extra={}B (100% 스킵)",
            full_ko.len(),
            extra_ko.len(),
            ko_reduction_pct,
            extra_en.len(),
        );
        assert!(
            ko_reduction_pct >= 25.0,
            "한글 FTS 절감률 미달: {ko_reduction_pct:.1}%"
        );
        assert!(extra_en.is_empty());

        measure("tokenize_fts_extra 한글(~600자)", 30, 300, || {
            black_box(tok.tokenize_fts_extra(black_box(&ko_chunk)));
        });
        measure("tokenize_fts_extra 비한글(~600자)", 30, 1000, || {
            black_box(tok.tokenize_fts_extra(black_box(&en_chunk)));
        });
    }

    #[test]
    fn perf_normalize_stem_batch() {
        let names = [
            "2026년_예산안_최종_v2.hwpx",
            "안전보건관리계획서(수정본).pdf",
            "회의록_20260315_복사본.docx",
            "quarterly_report.xlsx",
            "contract_draft_final2.pdf",
        ];
        measure("normalize_stem 500건 배치", 10, 50, || {
            for _ in 0..100 {
                for n in &names {
                    black_box(crate::utils::filename_normalize::normalize_stem(black_box(
                        n,
                    )));
                }
            }
        });
    }

    #[cfg(feature = "online")]
    #[test]
    fn perf_budgeted_chunk_reads_vs_full() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("bench_chunks.db");
        crate::db::init_database(&db_path).expect("db init");
        let conn = crate::db::get_connection(&db_path).expect("conn");
        let path = "/bench/huge_manual.pdf";
        let fid = crate::db::upsert_file_fts_only_with_garbled(
            &conn,
            path,
            "huge_manual.pdf",
            "pdf",
            5_000_000,
            1_700_000_000,
            false,
        )
        .expect("file");

        conn.execute_batch("BEGIN").expect("begin");
        for i in 0..500usize {
            let body =
                format!("제{}장 운영 규정 및 예산 집행 기준 상세 안내문입니다. ", i).repeat(12);
            crate::db::insert_chunk(
                &conn,
                fid,
                i,
                &body,
                i * 500,
                (i + 1) * 500,
                Some(i + 1),
                None,
                None,
                None,
            )
            .expect("chunk");
        }
        conn.execute_batch("COMMIT").expect("commit");

        measure("DB 전체청크 로드 (500청크)", 5, 50, || {
            let ids = crate::db::get_chunk_ids_for_path(&conn, path).unwrap();
            black_box(crate::db::get_chunks_by_ids(&conn, &ids).unwrap());
        });
        measure("DB LIMIT 선두로드 (20청크)", 5, 50, || {
            black_box(crate::db::get_first_chunks_for_path(&conn, path, 20).unwrap());
        });
        measure("DB vector_indexing_stats(2쿼리)", 5, 100, || {
            black_box(crate::db::get_vector_indexing_stats(&conn).unwrap());
        });
    }

    /// 실 DB 하이브리드 검색 벤치 — `DOCUFINDER_BENCH_DB=<실DB경로>` 로 opt-in.
    ///
    /// T2-2(FTS∥임베딩 rayon 병렬)의 이득 = min(t_fts, t_embed+t_vec) 이므로,
    /// embed 지배 가정하에 FTS 질의 실측치가 곧 병렬화로 숨겨지는 시간이다.
    /// embedder=None 이라 벡터 클로저는 즉시 반환하지만 rayon::join 배관·RRF·
    /// enrich 까지 실 코드 경로 전체를 탄다. DB 는 임시 디렉토리로 복사해
    /// 실행 중인 앱·원본과 격리한다.
    #[test]
    fn perf_hybrid_fts_real_db() {
        let Ok(src) = std::env::var("DOCUFINDER_BENCH_DB") else {
            eprintln!("[perf] DOCUFINDER_BENCH_DB 미설정 — 실DB 하이브리드 벤치 스킵");
            return;
        };
        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("bench.db");
        std::fs::copy(&src, &db_path).expect("실DB 복사");
        // WAL 잔여분까지 복사 (없으면 무시)
        let _ = std::fs::copy(format!("{src}-wal"), tmp.path().join("bench.db-wal"));

        let tok: std::sync::Arc<dyn TextTokenizer> =
            std::sync::Arc::new(LinderaKoTokenizer::new().expect("tokenizer init"));
        let svc = crate::application::services::SearchService::new(
            db_path.clone(),
            None, // embedder 없음 → 벡터 클로저 즉시 반환 (FTS 경로 실측)
            None,
            Some(tok.clone()),
            None,
        );

        // (1) FTS 질의 단독 — rayon 병렬화가 embed 뒤에 숨기는 구간 그 자체
        let filter = crate::search::fts::MetaFilter::default();
        for q in ["보고서", "예산 집행 계획", "안전 점검 결과"] {
            let conn = crate::db::get_connection(&db_path).expect("conn");
            measure(&format!("fts 질의 '{q}'"), 5, 50, || {
                black_box(
                    crate::search::fts::search_with_tokenizer(
                        &conn,
                        black_box(q),
                        50,
                        tok.as_ref(),
                        None,
                        crate::search::KeywordMode::And,
                        &filter,
                    )
                    .expect("fts search"),
                );
            });
        }

        // (2) 하이브리드 end-to-end (FTS+rayon+RRF+enrich) — 경로 전체 건강도
        for q in ["보고서", "예산 집행 계획"] {
            measure(&format!("hybrid e2e(FTS-only) '{q}'"), 5, 50, || {
                black_box(svc.search_hybrid(black_box(q), 50, None).expect("hybrid"));
            });
        }
    }

    /// 실모델 임베딩 벤치 — `DOCUFINDER_BENCH_DB` + `DOCUFINDER_BENCH_MODELS` 로 opt-in.
    ///
    /// ort 는 load-dynamic 이므로 실행 전 `ORT_DYLIB_PATH` 를 models 디렉토리의
    /// ONNX Runtime dylib 로 지정해야 한다. 측정 항목:
    /// ① 쿼리 embed 단건 — T2-2 병렬화에서 FTS 를 뒤에 숨기는 지배 항
    /// ② embed_batch(32) 처리량 — T2-4 스트림 배칭 경로의 순수 임베딩 속도
    ///    (실사용 처리량은 여기에 파싱과 인덱싱 강도 쓰로틀이 더해진다)
    /// ③ 실DB 청크로 빌드한 usearch 인덱스 위 하이브리드 e2e — 임베더 포함 총 지연
    #[test]
    fn perf_embed_real_model() {
        let Ok(db_src) = std::env::var("DOCUFINDER_BENCH_DB") else {
            eprintln!("[perf] DOCUFINDER_BENCH_DB 미설정 — 실모델 임베딩 벤치 스킵");
            return;
        };
        let Ok(models_dir) = std::env::var("DOCUFINDER_BENCH_MODELS") else {
            eprintln!("[perf] DOCUFINDER_BENCH_MODELS 미설정 — 실모델 임베딩 벤치 스킵");
            return;
        };
        let models_dir = std::path::PathBuf::from(models_dir);

        let tmp = tempfile::tempdir().expect("tempdir");
        let db_path = tmp.path().join("bench.db");
        std::fs::copy(&db_src, &db_path).expect("실DB 복사");
        let _ = std::fs::copy(format!("{db_src}-wal"), tmp.path().join("bench.db-wal"));

        let t0 = Instant::now();
        let emb = std::sync::Arc::new(
            crate::embedder::Embedder::new(
                &models_dir.join("model_int8.onnx"),
                &models_dir.join("tokenizer.json"),
            )
            .expect("Embedder 로드 (ORT_DYLIB_PATH 확인)"),
        );
        eprintln!(
            "[perf] Embedder 로드                     {:>9.1}ms",
            t0.elapsed().as_secs_f64() * 1e3
        );

        // ① 쿼리 embed 단건 latency
        for q in ["예산", "예산 집행 계획 및 안전 점검 결과 보고"] {
            measure(
                &format!("embed 쿼리({}자)", q.chars().count()),
                3,
                20,
                || {
                    black_box(emb.embed(black_box(q), true).expect("embed"));
                },
            );
        }

        // ② 실DB 청크 전체 embed_batch(32) — 순수 임베딩 처리량 (+③용 인덱스 빌드)
        let conn = crate::db::get_connection(&db_path).expect("conn");
        let mut stmt = conn
            .prepare("SELECT id, content FROM chunks WHERE content IS NOT NULL")
            .expect("prepare");
        let chunks: Vec<(i64, String)> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .expect("query")
            .filter_map(Result::ok)
            .collect();
        drop(stmt);
        drop(conn);

        let vi = std::sync::Arc::new(
            crate::search::vector::VectorIndex::new(&tmp.path().join("bench.usearch"))
                .expect("VectorIndex"),
        );
        let total_chars: usize = chunks.iter().map(|(_, c)| c.chars().count()).sum();
        let t0 = Instant::now();
        for batch in chunks.chunks(32) {
            let contents: Vec<String> = batch.iter().map(|(_, c)| c.clone()).collect();
            let embeddings = emb.embed_batch(&contents).expect("embed_batch");
            for ((id, _), e) in batch.iter().zip(embeddings.iter()) {
                vi.add(*id, e).expect("vector add");
            }
        }
        let secs = t0.elapsed().as_secs_f64();
        eprintln!(
            "[perf] 벡터 인덱싱 {}청크/{}만자          {:>7.1}s = {:.1} chunks/s, {:.0} chars/s (쓰로틀 제외)",
            chunks.len(),
            total_chars / 10_000,
            secs,
            chunks.len() as f64 / secs,
            total_chars as f64 / secs,
        );

        // ③ 하이브리드 e2e (FTS ∥ embed+vec → RRF → enrich 전 구간 — T2-2 실측)
        let tok: std::sync::Arc<dyn TextTokenizer> =
            std::sync::Arc::new(LinderaKoTokenizer::new().expect("tokenizer init"));
        let svc = crate::application::services::SearchService::new(
            db_path,
            Some(emb),
            Some(vi),
            Some(tok),
            None,
        );
        for q in ["보고서", "예산 집행 계획"] {
            measure(&format!("hybrid e2e(실모델) '{q}'"), 3, 20, || {
                black_box(svc.search_hybrid(black_box(q), 50, None).expect("hybrid"));
            });
        }
    }
}
