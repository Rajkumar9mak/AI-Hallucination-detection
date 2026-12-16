# ClaimGuard AI — Configuration Reference

All application settings are centralized in [config/settings.py](file:///c:/Lest's%20Code/raghallucination%20project/config/settings.py) and loaded from `.env` at startup. See [.env.example](file:///c:/Lest's%20Code/raghallucination%20project/.env.example) for defaults.

## 1. Core Retrieval & Chunking (`RetrievalConfig`)

| Variable | Default | Purpose |
|---|---|---|
| `RETRIEVAL_METHOD` | `dense` | Recommended default per Phase 8.2 RAGTruth QA benchmark (`dense` MRR=0.9597, `hybrid` MRR=0.9569, `bm25` MRR=0.9094). Preserves `hybrid` & `bm25`. |
| `DEFAULT_TOP_K` | `5` | Chunks retrieved per query. |
| `DEFAULT_CHUNK_SIZE` | `512` | Structure-aware chunk size in characters. |
| `DEFAULT_CHUNK_OVERLAP` | `50` | Boundary overlap between adjacent prose chunks. |
| `HYBRID_ALPHA` | `0.5` | Balance between dense and BM25 in weighted fusion. |
| `RRF_K` | `60` | Reciprocal Rank Fusion smoothing constant. |
| `ENABLE_RERANKER` | `false` | Optional cross-encoder reranking (disabled by default on offline/low-RAM CPU). |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder reranker model ID. |
| `ENABLE_QUERY_EXPANSION` | `true` | Optional safe domain-neutral query expansion. |
| `ENABLE_QUERY_REWRITING` | `false` | Optional query rewriting. |

## 2. Layer A — Generation & Verification (`LLMConfig`, `VerificationConfig`)

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | LLM backend identifier. |
| `LLM_MODEL` | `gemini-2.0-flash` | Gemini model (falls back cleanly to `extractive-evidence-synthesizer` if unconfigured/failing). |
| `GOOGLE_API_KEY` | *(unset)* | API credential (never logged or exported). |
| `NLI_MODEL` | `cross-encoder/nli-deberta-v3-base` | Cross-encoder NLI verifier running on CPU. |
| `NLI_DEVICE` | `cpu` | Inference device. |
| `NLI_BATCH_SIZE` | `16` | Claim-evidence NLI inference batch size. |
| `ENTAILMENT_THRESHOLD` | `0.7` | Minimum NLI entailment probability for `Supported`. |
| `CONTRADICTION_THRESHOLD` | `0.7` | Minimum NLI contradiction probability for `Contradicted`. |
| `ALLOW_NLI_FALLBACK` | `false` | If `false`, NLI failure yields `Unverified/Error` (never silently `Supported`). |

## 3. Layer B & Layer C — Risk & Optional Surrogate Signals (`InternalSignalConfig`, `RiskConfig`)

| Variable | Default | Purpose |
|---|---|---|
| `ENABLE_RISK_ASSESSMENT` | `true` | Enables Layer B transparent heuristic risk report alongside Layer A verdicts. |
| `ENABLE_EXPERIMENTAL_ML` | `false` | Gates **Layer C** ML classifiers (`logistic_regression`, `random_forest`, `gradient_boosting`) and validation calibrators off in production by default. |
| `RISK_MODEL_PATH` | *(unset)* | Path to saved `.pkl`/dir classifier (only auto-loaded when `ENABLE_EXPERIMENTAL_ML=true`). |
| `RISK_CALIBRATOR_PATH` | *(unset)* | Path to saved validation calibrator (`require_positive_slope=True` always enforced). |
| `ENABLE_INTERNAL_SIGNALS` | `false` | Optional CPU causal-LM surprise diagnostics (`distilgpt2`). Non-authoritative. |
| `INTERNAL_SIGNAL_MAX_LENGTH` | `512` | Max tokens for causal LM pass. |

## 4. Portable Storage Paths & Limits

| Variable | Default | Purpose |
|---|---|---|
| `MAX_FILE_SIZE_MB` | `50` | Maximum per-file upload cap. |
| `LOG_LEVEL` | `INFO` | Logging verbosity (filtered via `_SecretRedactingFilter`). |
| `CLAIMGUARD_DATA_DIR` | `./data` | Base directory for documents, indexes, results. |
| `CLAIMGUARD_DB_PATH` | `./data/conversations.db` | SQLite WAL persistence path. |
