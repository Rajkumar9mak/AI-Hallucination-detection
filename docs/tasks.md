# Tasks and Progress Tracker
## Claim-Level Hallucination Detection and Reduction in RAG Systems

> Status note: Audited against the actual repository code and verified test runs. Phase 2 stabilized dependencies (`faiss-cpu`, `rank-bm25`, `python-docx`, `google-genai`, `sentence-transformers`, `transformers`, `scikit-learn`) on Python 3.13.7 CPU-only Windows. Live `cross-encoder/nli-deberta-v3-base` weight download and `GOOGLE_API_KEY` cloud calls still depend on network/API credentials; offline runs and unexecuted large-scale benchmarks remain marked honestly.

## Status Legend
- `[ ]` Not started / not verified
- `[-]` In progress / partial (works with local fallbacks; optional external dependency missing in environment)
- `[x]` Completed and verified
- `[?]` Needs repository/status confirmation

## 1. Repository and Setup
- [x] Inspect the existing repository structure and reuse existing modules.
- [x] Confirm Python version and create/update dependency file. (`requirements.txt`; Python 3.13.7 in local env)
- [x] Add configuration management for model names, paths, and experiment settings. (`config/settings.py`)
- [x] Add `.gitignore` entries for secrets, environments, caches, private documents, indexes, and outputs. (`.gitignore`)
- [x] Add setup and run instructions to README. (`README.md`)

## 2. Document Ingestion
- [x] Implement/verify document loading for supported input formats (PDF via `pypdf`, DOCX via `python-docx`, TXT/MD built-in, CSV via `csv`, with heading/section detection, table extraction, and SHA-256 duplicate document detection). (`ingestion/loaders.py`)
- [x] Extract text and preserve document ID, content hash, page, section, and character offset metadata with structure-aware paragraph/table chunking. (`ingestion/loaders.py`, `ingestion/chunking.py`)
- [x] Implement text cleaning. (`ingestion/cleaning.py`)
- [x] Implement configurable chunk size and overlap and record actual values used. (`ingestion/chunking.py`, `pipeline.py`)
- [x] Surface per-file upload, parsing, and indexing errors without false success messages. (`ingestion/loaders.py`, `pipeline.py`, `ui/pages/ai_chat.py`, `app.py`)
- [x] Test metadata preservation and empty/corrupt/unsupported document errors. (`tests/test_ingestion.py`, `tests/test_pipeline.py`)

## 3. Retrieval
- [x] Implement dense index interface (`faiss_store.py`) with exact NumPy fallback (`faiss-cpu` optional). (`retrieval/faiss_store.py`)
- [x] Implement embedding wrapper (`retrieval/embeddings.py`) with explicit fallback status tracking (`sentence-transformers` optional).
- [x] Persist BM25 and vector indexes with corpus hash + chunking + embedding-model manifest validation. (`retrieval/search.py`, `pipeline.py`)
- [x] Implement BM25 lexical retrieval (`rank-bm25` + built-in `BM25Okapi` fallback). (`retrieval/bm25_store.py`)
- [x] Implement hybrid retrieval using Reciprocal Rank Fusion (`k=60`, configurable `dense_weight`/`bm25_weight`/`alpha`). (`retrieval/hybrid.py`)
- [x] Add configurable Top-K, optional domain-neutral query expansion/rewriting, optional CPU cross-encoder reranking (disabled by default), and multi-signal retrieval confidence assessment (`RELEVANT`, `WEAKLY RELEVANT`, `CONFLICTING`, `MISSING`, `FAILED`). (`retrieval/query_processor.py`, `retrieval/reranker.py`, `retrieval/confidence.py`, `retrieval/search.py`)
- [x] Build a fixed query set for retrieval comparison (`evaluation/datasets.py`).
- [x] Implement Recall@K, Precision@K, MRR, and NDCG@K metrics (`evaluation/retrieval_metrics.py`, `tests/test_evaluation.py`).

## 4. Answer Generation
- [x] Configure generator selection (`gemini-2.0-flash`, `gemini-1.5-flash`, `gemini-1.5-pro`, `extractive-evidence-synthesizer`) and wire chat UI model selection to backend execution. (`config/settings.py`, `ui/pages/ai_chat.py`, `pipeline.py`)
- [x] Implement evidence-grounded answer generation via shared `google-genai` client (`generation/gemini_client.py`) and record requested vs actual model used + sanitized fallback errors, without domain-specific heuristics. (`generation/answer_generator.py`)
- [x] Preserve retrieved source references in generation context and handle empty retrieval/generation failures. (`generation/answer_generator.py`)
- [x] Record generation model/configuration and latency per query. (`generation/answer_generator.py`, `pipeline.py`)

## 5. Claim Extraction and Verification
- [x] Implement atomic factual claim extraction with exact character span tracking (`span_start`, `span_end`, `matched_text`). (`verification/claim_extractor.py`)
- [x] Record actual extraction method used (LLM vs `rule_based_fallback`). (`verification/claim_extractor.py`)
- [x] Implement batched NLI verification (`verify_claims_batch`) alongside explicit error reporting and opt-in heuristic fallback. (`verification/nli_verifier.py`)
- [-] Execute live `cross-encoder/nli-deberta-v3-base` NLI inference in local environment (`sentence-transformers==6.3.0` and `transformers==5.17.0` are installed on CPU, while NLI model weights are not cached locally yet; verified via mocked cross-encoder, inference error handling, and explicit fallback tests).
- [x] Implement 5-level operational verdicts (`Supported`, `Contradicted`, `Insufficient Evidence`, `Partially Supported`, `Not Verifiable`) with transparent rule-based aggregation (`verification/verdict_aggregator.py`, `verification/verdict_mapper.py`).
- [x] Implement numerical/unit/date/entity factual consistency (`verification/factual_consistency.py`), intra-response semantic consistency (`verification/semantic_consistency.py`), and evidence-to-claim matching (`verification/evidence_matcher.py`).
- [x] Upgrade optional Gemini secondary verifier with structured reasoning and uncertainty output (`verification/llm_verifier.py`).
- [x] Implement Phase 5 model-internal signal subsystem (`verification/internal_signals/`: `model_manager.py`, `perplexity.py`, `entropy.py`, `hidden_states.py`, `attention_analysis.py`, `analyzer.py`) with CPU-only lazy/cache-first loading, independent error handling, and pipeline separation from Phase 4 verdicts.
- [-] Execute live `distilgpt2` internal-signal inference (`distilgpt2` weights not cached locally yet; mathematical/CPU/padding/truncation/offline/failure paths verified with synthetic logits, in-memory `GPT2LMHeadModel`, and `scripts/phase5_benchmark.py`).

## 6. Correction and Final Verification
- [x] Implement targeted re-retrieval for problematic claims (`correction/re_retrieval.py`).
- [x] Prefer targeted per-claim edits (`correction/regeneration.py`, `correction/correction_pipeline.py`) and evidence-constrained regeneration when needed.
- [x] Implement targeted removal and abstention strategies (`correction/correction_pipeline.py`).
- [x] Propagate complete deduplicated evidence pool (`initial` + `re_retrieval`) into final claim extraction and final verification for all correction strategies. (`pipeline.py`, `correction/correction_pipeline.py`)
- [x] Preserve original answer, initial verdicts, correction actions, corrected answer, final verdicts, and honest outcome classification (`improved`, `unchanged`, `regressed`, `abstained`, `verification_error`). (`pipeline.py`, `evaluation/claim_metrics.py`)
- [x] Test correction evidence propagation, targeted edits, and final verification across strategies. (`tests/test_correction.py`, `tests/test_pipeline.py`)

## 7. UI / Streamlit
- [x] Two-page Streamlit architecture: Mission Control (`ui/pages/dashboard.py`) and AI Chat (`ui/pages/ai_chat.py`) with persistent SQLite history (`ui/conversation_store.py`).
- [x] Display initial/corrected answers, claim cards (with spans, verifier, error state, evidence), correction delta, and complete evidence pool without heuristic `[Supported]` tags. (`ui/pages/ai_chat.py`, `ui/chat_components.py`)
- [x] Wire Settings modal controls (`chunk_size`, `chunk_overlap`, thresholds, `allow_nli_fallback`, generator model, temperature) into pipeline execution and re-indexing. (`ui/settings_modal.py`)
- [x] Remove fabricated placeholder history from Mission Control and add Markdown/CSV audit export (`ui/pages/dashboard.py`, `ui/sharing.py`).
- [x] Run interactive browser visual verification of Streamlit UI after recent changes (Playwright Chromium verified all 9 pages, light/dark themes, Evidence Explorer sandbox, Document upload validation, and Model Settings).

## 8. Evaluation
- [x] Implement FEVER and RAGTruth subset loaders with SHA-256 dataset version metadata (`evaluation/datasets.py`, `data/datasets/`).
- [x] Keep `Contradicted` and `Insufficient Evidence` distinct across benchmark metrics; support explicit `contradicted_only` and `contradicted_or_insufficient` RAGTruth policies with justification. (`evaluation/benchmark_runner.py`)
- [x] Distinguish missing datasets and failed verifier runs from zero-valued benchmark metrics; record dataset version, thresholds, verifier identity, retrieval settings, and UTC timestamp. (`evaluation/benchmark_runner.py`)
- [x] Implement claim-level metrics and `ExperimentTracker` metadata persistence (`evaluation/claim_metrics.py`, `evaluation/experiment_tracker.py`).
- [ ] Run full-scale empirical benchmarks across retrieval/chunking/LLM/NLI configurations with real `sentence-transformers` and `GOOGLE_API_KEY` (`ragas` optional integration not installed/evaluated).

## 9. Testing and Quality
- [x] Unit and integration tests for ingestion errors, chunking/metadata, retrieval, span preservation, verifier failure/fallback handling, aggregation rules, correction evidence propagation, conversation store, and benchmark runners (`tests/`).
- [x] Verify test suite passes in current environment (`python -m pytest tests/ -v`).

## 10. Documentation
- [x] Align `README.md`, `docs/architecture.md`, `docs/design.md`, and `docs/tasks.md` with actual verified behavior.

## 11. Current Progress Snapshot
| Area | Current status | Evidence / notes |
|---|---|---|
| Pipeline & Reproducibility | Implemented & tested | `pipeline.py`, `tests/test_pipeline.py` (actual chunking/model metadata + manifest cache) |
| Ingestion & Upload Errors | Implemented & tested | `ingestion/` (PDF/DOCX/TXT/MD/CSV, tables, headings, duplicate hashes, structure-aware chunking) |
| Retrieval (BM25 / Dense / Hybrid) | Implemented & tested | `retrieval/` (`faiss-cpu`, `rank-bm25`, `all-MiniLM-L6-v2`, RRF, optional reranker, confidence report) |
| Verification & Failure Handling | Implemented & tested | `verification/` (5-level verdicts, batched NLI, numerical/date/entity/semantic checks, Phase 5 internal signals separated) |
| Correction & Final Verification | Implemented & tested | `correction/`, `pipeline.py` (complete initial + re-retrieval evidence pool propagated) |
| Evaluation & Benchmarks | Implemented & tested | `evaluation/benchmark_runner.py`, `tests/test_benchmark_runner.py`, `tests/test_evaluation.py` |
| Multi-Signal Risk & Calibration (Phase 6) | Implemented & tested | `verification/risk/`, `scripts/phase6_ablation.py`, `scripts/phase6_benchmark.py`, `tests/test_phase6_risk.py` |
| Research Platform UI (Phase 7) | Implemented & Browser/AppTest verified | `app.py`, `ui/navigation.py`, `ui/pages/` (9 pages), `ui/charts.py`, `ui/sharing.py`, `tests/test_phase7_ui.py` |
| Research Validation & Evaluation (Phase 8 / 8.1) | Implemented & empirically evaluated on official FEVER, RAGTruth, FAVA, TruthfulQA + DistilGPT2 CPU | `evaluation/research/` (including `dataset_acquisition.py`, `dataset_validator.py`, `evidence_mapping.py`, `fn_investigation.py`), `scripts/phase8_evaluate.py`, `ui/pages/research_dashboard.py`, `tests/test_phase8_research.py`, `tests/test_phase8_1_validation.py` |

## 12. Phase 6 — Multi-Signal Risk Aggregation & Calibration
- [x] Implement training-only normalization & missing-value handling (`verification/risk/normalization.py`).
- [x] Implement structured feature extraction with explicit missingness flags and schema `phase6_v1` (`verification/risk/feature_extractor.py`).
- [x] Implement transparent heuristic baseline + claim/answer aggregation keeping Phase 4 verdicts unaltered (`verification/risk/aggregator.py`).
- [x] Implement CPU-only sklearn meta-classifiers (Logistic Regression, Random Forest, Gradient Boosting) with schema-checked save/load (`verification/risk/meta_classifier.py`).
- [x] Implement held-out validation calibration (Platt scaling & Isotonic regression) and safe uncalibrated fallback (`verification/risk/calibration.py`).
- [x] Implement classification, calibration (Brier, ECE, Log Loss, reliability bins), and single-class-safe evaluation metrics (`verification/risk/evaluation.py`).
- [x] Implement leakage-free duplicate/document-grouped splitting (`verification/risk/splits.py`), explainability (`verification/risk/explanation.py`), and risk reports (`verification/risk/report.py`).
- [x] Integrate Phase 6 risk reports cleanly into `RAGPipeline.run_query` including artifact persistence, safe missing/invalid fallback, and strict 4-score separation (`pipeline.py`, `config/settings.py`, `verification/risk/`).
- [x] Create Phase 6 ablation study (`scripts/phase6_ablation.py`), CPU benchmark (`scripts/phase6_benchmark.py`), and unit/integration test suite (`tests/test_phase6_risk.py`).
- [ ] Evaluate trained meta-classifiers on larger domain datasets with cached causal LM weights (local FEVER/RAGTruth subsets remain tiny sample diagnostic sets).

## 13. Phase 7 — Research Dashboard and Complete UI Integration
- [x] Implement dual Dark/Light design tokens (`ui/styles.py`) and theme-aware Plotly charts (`ui/charts.py`).
- [x] Implement 9-page navigation shell (`app.py`, `ui/navigation.py`, `ui/state.py`) preserving SQLite conversation history (`ui/conversation_store.py`).
- [x] Implement Overview (`ui/pages/overview.py`), upgraded AI Chat (`ui/pages/ai_chat.py`), Claim Analysis (`ui/pages/claim_analysis.py`), and Evidence Explorer (`ui/pages/evidence_explorer.py`).
- [x] Implement Internal Signals (`ui/pages/internal_signals.py`), Risk Assessment (`ui/pages/risk_assessment.py`) with 4-score separation, Research Dashboard (`ui/pages/research_dashboard.py`), Document Management (`ui/pages/document_management.py`), and Model Settings (`ui/pages/model_settings.py`).
- [x] Implement research exports for JSON, CSV, PyMuPDF PDF, and Markdown (`ui/sharing.py`).
- [x] Add Streamlit `AppTest` + unit regression suite (`tests/test_phase7_ui.py`).

## 14. Phase 8 — Research Validation, Benchmarking, and Experimental Evaluation
- [x] Implement official dataset catalog & adapters for FEVER, RAGTruth, FAVA, and TruthfulQA (`evaluation/research/dataset_registry.py`, `evaluation/research/dataset_adapters.py`).
- [x] Implement leakage-free preprocessing, warm-NLI sequential CPU execution, metrics (`accuracy`, `macro_f1`, `weighted_f1`, `balanced_accuracy`, `mcc`, `ece`, `mce`, `map`), and baselines B1–B7 + Proposed (`evaluation/research/preprocessing.py`, `evaluation/research/metrics.py`, `evaluation/research/baselines.py`).
- [x] Implement ablations A–G, grouped K-fold stability, cross-dataset transfer, Bootstrap CI / McNemar tests, and 7-category error analysis (`evaluation/research/ablation.py`, `cross_dataset.py`, `statistical_tests.py`, `error_analysis.py`).
- [x] Implement immutable experiment persistence, 18-section JSON/CSV/MD/PDF report generation, CLI runner, dashboard integration, and 20-aspect test suite (`result_store.py`, `research_report.py`, `scripts/phase8_evaluate.py`, `tests/test_phase8_research.py`).
- [x] Run empirical evaluations with acquired real datasets (`FEVER`, `RAGTruth`, `FAVA`, `TruthfulQA`) and cached local `distilgpt2` weights (`phase8_1_20261216_145918_06d3d6`; full validation over 29,829 records, diagnostic-mode signal extraction over 160 FEVER / 60 RAGTruth / 60 FAVA / 60 TruthfulQA, 500-query RAGTruth retrieval benchmark).

## 15. Phase 8.1 — Full Dataset Validation & Real-World Experiments
- [x] Acquire official datasets (`fever/paper_dev.jsonl`, `ragtruth/response.jsonl` + `source_info.jsonl`, `fava/annotations.json`, `truthfulqa/TruthfulQA.csv`) with resumable downloads & SHA-256 manifests (`evaluation/research/dataset_acquisition.py`).
- [x] Acquire and verify offline CPU inference for `distilgpt2` (`distilbert/distilgpt2` alias in `verification/internal_signals/model_manager.py`).
- [x] Implement full schema/duplicate/completeness validator generating JSON + Markdown reports (`evaluation/research/dataset_validator.py`).
- [x] Implement FEVER/RAGTruth evidence mapping, 500-query hybrid retrieval benchmark, and RAGTruth false-negative root-cause analyzer (`evaluation/research/evidence_mapping.py`, `evaluation/research/fn_investigation.py`).
- [x] Implement execution modes (`smoke`, `diagnostic`, `research`), intermediate checkpoint resumption, Platt vs Isotonic comparison, internal-signal `F - E` / `G - E` deltas, and extended Phase 8.1 validation suite (`tests/test_phase8_1_validation.py`).
- [ ] Run full-corpus (all `17,790` RAGTruth + `9,999` FEVER with local Wikipedia dump) DeBERTa+DistilGPT2 CPU pass (diagnostic `60-160`/dataset empirical evaluation completed on CPU).

## 16. Phase 8.2 — Experimental Reliability and Independent Validation
- [x] Audit & eliminate Phase 8.1 RAGTruth retrieval leakage (all 9 leakage vectors classified; stripped `Summary`/`Data2txt` prompt copies and `source_info["question"]` from corpus indexing in `evaluation/research/dataset_adapters.py` and `evaluation/research/evidence_mapping.py`).
- [x] Execute independent zero-leakage RAGTruth QA retrieval benchmark (`400` unique `source_id`s, `1,370` chunks) comparing BM25, Dense FAISS (`all-MiniLM-L6-v2`), Hybrid RRF, and offline Cross-Encoder Reranker fallback.
- [x] Protect Platt probability calibration against negative/degenerate validation slopes (`require_positive_slope=True` in `verification/risk/calibration.py`) and add `1,000`-resample grouped bootstrap CIs & paired delta tests preserving `group_id` (`evaluation/research/statistical_tests.py`).
- [x] Implement staged whole-group evaluation, architecture A vs B vs C comparison, calibration comparison, validation-only RAGTruth FN analysis, 20-section Markdown/CSV/PDF report, and Research Dashboard integration (`evaluation/research/architecture_comparison.py`, `evaluation/research/phase8_2_runner.py`, `evaluation/research/phase8_2_report.py`, `scripts/phase8_2_evaluate.py`, `ui/pages/research_dashboard.py`).
- [x] Execute Stage 2B Phase 8.2 CPU validation (`phase8_2_20261216_170716_639179`: `300` whole-group RAGTruth `180/60/60`, full `460`/`391` FAVA, full `790`/`1,580` TruthfulQA evidence-free, `9,999` FEVER `paper_dev` resource audit + `10`-sample inline subset) and add Phase 8.2 regression tests (`tests/test_phase8_2_validation.py`).
- [ ] Acquire `wiki-pages.zip` (`1.71 GB`) and evaluate full `17,790` RAGTruth / `9,999` FEVER Wikipedia corpora if high-RAM/GPU hardware becomes available.

## 17. Phase 9 — Final Architecture, Production Integration & Deployment Readiness
- [x] Consolidate 3-layer production architecture (`config/settings.py`, `pipeline.py`): Layer A authoritative evidence backbone (`dense` default retrieval matching Phase 8.2 findings), Layer B diagnostic risk & optional non-authoritative internal signals, Layer C experimental ML gated behind `ENABLE_EXPERIMENTAL_ML=false`.
- [x] Refine response-level aggregation (`verification/verdict_mapper.py`) distinguishing `ALL_SUPPORTED`, `MINORITY_CONTRADICTION_MIXED`, wholesale `CONTRADICTED`, `PARTIALLY_SUPPORTED_MIXED`, `INSUFFICIENT_EVIDENCE`, `NOT_VERIFIABLE`, and `NO_VERIFIABLE_CLAIMS`.
- [x] Harden document upload/deletion lifecycle & security (`ingestion/loaders.py` magic-byte/content verification, `pipeline.py` `delete_document` / `clear_persisted_index`, `_SecretRedactingFilter`, sanitized exports).
- [x] Harden SQLite WAL persistence (`ui/conversation_store.py`: `busy_timeout=5000`, non-destructive `schema_version=2` `documents_metadata`, `backup_database`, `health_check`), sync `ui/state.py`, and add AI Chat 4-signal separation & Model Settings `System Health` tab.
- [x] Prepare CPU-only deployment & observability (`config/health.py`, `api/health.py`, `Dockerfile`, `.dockerignore`, `docker-compose.yml`), Phase 9 documentation (`docs/installation.md`, `configuration.md`, `deployment.md`, `security.md`, `user_guide.md`, `model_limitations.md`, `phase9_final_report.md`), and production suite (`tests/test_phase9_production.py`, `155 passed`).
- [ ] Run live `docker compose up --build` verification and place behind external reverse-proxy authentication prior to multi-user network deployment.
