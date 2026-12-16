# ClaimGuard AI — User Guide

## Navigation Overview (9 Pages)

1. **Overview (`overview.py`):** Real-time SQLite counts of conversations, documents, verified claims, high-risk claims, and quick navigation.
2. **AI Chat (`ai_chat.py`):** Upload documents (`PDF`, `DOCX`, `TXT`, `MD`, `CSV`), select retrieval method (`Dense FAISS` recommended default, `Hybrid RRF`, `BM25`), choose effort level (`Low` = retrieve + extract + verify without correction rewrite; `Medium`/`High` = full verification + targeted correction + final re-verification), and inspect answers across four distinct cards:
   - **Generated Answer** (Gemini or local extractive fallback)
   - **Evidence Verification (Layer A)** (grounded claim-level & response-level verdict)
   - **Hallucination Risk (Layer B/C)** (heuristic + optional experimental ML/calibrated probability)
   - **Model Uncertainty** (optional surrogate LM perplexity/entropy — never overrides Layer A)
3. **Claim Analysis (`claim_analysis.py`):** Inspect individual atomic claims, exact character spans (`span_start..span_end`), NLI probabilities, numerical/date/entity/semantic consistency checks, and cited source passages.
4. **Evidence Explorer (`evidence_explorer.py`):** Inspect retrieved chunks, Dense/BM25/RRF/Reranker scores, conflict flags, and standalone retrieval testing.
5. **Internal Signals (`internal_signals.py`):** Optional CPU diagnostic page computing DistilGPT2 perplexity, token Shannon entropy, and hidden-state activations on demand.
6. **Risk Assessment (`risk_assessment.py`):** Displays all four diagnostic scores strictly separated (Evidence Verdict, Heuristic Score, ML Raw Score, Calibrated Probability).
7. **Research Dashboard (`research_dashboard.py`):** Inspect immutable Phase 8 / 8.1 / 8.2 empirical benchmarks, leakage audits, calibration comparisons, and downloadable PDF/CSV/Markdown artifacts.
8. **Document Management (`document_management.py`):** Upload, validate, inspect page/section/chunk metadata, re-index, or delete documents safely.
9. **Model Settings (`model_settings.py`):** Configure LLM, Retrieval (`Dense` default), NLI thresholds, optional Internal Signals, Layer C Experimental ML gate, and view **System Health**.
