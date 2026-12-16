# Claim-Level Framework for Detecting and Reducing Hallucinations in RAG Systems

A Retrieval-Augmented Generation (RAG) application that compares retrieval strategies, decomposes generated answers into atomic factual claims, verifies each claim against retrieved evidence, applies targeted correction, and verifies the corrected answer again.

> **Academic Project** — Acropolis Institute of Technology and Research, Department of Information Technology.

---

## Overview

RAG systems can generate answers that contain claims unsupported by the retrieved documents. This project implements a **claim-level** pipeline that:

1. **Retrieves** relevant document chunks using BM25, dense (FAISS + Sentence Transformers), or hybrid retrieval.
2. **Generates** an evidence-grounded answer via a configurable LLM.
3. **Extracts** atomic factual claims from the answer.
4. **Verifies** each claim against evidence using an NLI model.
5. **Classifies** claims as **Supported**, **Contradicted**, or **Insufficient Evidence**.
6. **Corrects** problematic claims through targeted re-retrieval, regeneration, removal, or abstention.
7. **Re-verifies** the corrected answer.
8. **Evaluates** performance across retrieval methods, chunking strategies, and verification configurations.

## Architecture

```
Documents → Ingestion → Chunking → Indexing (FAISS + BM25)
                                        ↓
Query → Retrieval (BM25/Dense/Hybrid) → LLM Generation → Claim Extraction
                                                              ↓
                                                    Claim Verification (NLI)
                                                              ↓
                                                    Correction Engine
                                                              ↓
                                                    Final Verification
                                                              ↓
                                                    Answer + Evidence Report
```

## Quick Start

### 1. Clone and Install (Windows PowerShell / CMD)

<<<<<<< HEAD
```powershell
git clone https://github.com/VineetDode/RAG-HALLUCINATION-DETECTION.git
cd RAG-HALLUCINATION-DETECTION
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
=======
```bash
git clone [https://github.com/Rajkumar9mak/AI-Hallucination-detection.git]
cd AI-HALLUCINATION-DETECTION
python -m venv venv
venv\Scripts\activate      # Windows
>>>>>>> d3c5efcf16fadf0670ce681fed6d950e9793e1e5
pip install -r requirements.txt
```

> **CPU-Only / Windows Notes:** Tested on Windows 11 with Python 3.13.7 (CPU-only PyTorch). If `cross-encoder/nli-deberta-v3-base` or `all-MiniLM-L6-v2` is not yet cached locally, the first run downloads them from Hugging Face; set `HF_HUB_OFFLINE=1` when running offline with cached models.

### 2. Configure Environment

```powershell
copy .env.example .env
# Edit .env and add your GOOGLE_API_KEY (from Google AI Studio)
```

### 3. Run the Application

```powershell
python -m streamlit run app.py
```

## Project Structure

```
├── app.py                      # Streamlit 9-page application router & index sync
├── api/
│   └── health.py               # Lightweight FastAPI /health readiness endpoint
├── pipeline.py                 # End-to-end 3-layer RAGPipeline orchestrator
├── config/
│   ├── settings.py             # Portable config, Dense default, Layer C gate & log redaction
│   └── health.py               # CPU/DB/Model/Resource readiness check
├── ingestion/                  # PDF/DOCX/TXT/MD/CSV magic-byte checks, parsing, chunking
├── retrieval/                  # Dense (FAISS default), BM25, Hybrid RRF, optional Reranker
├── generation/                 # Configurable Gemini LLM + explicit extractive synthesizer
├── verification/               # Claim extraction, DeBERTa NLI, consistency, internal signals & risk
├── correction/                 # Targeted edits, re-retrieval, regeneration, removal, abstention
├── evaluation/                 # Claim/retrieval metrics & Phase 8–8.2 research validation suite
├── ui/
│   ├── pages/                  # 9 pages: Overview, Chat, Claims, Evidence, Internal, Risk, Research, Docs, Settings
│   ├── chat_components.py      # Claim cards, verification summaries, correction comparison
│   ├── conversation_store.py   # SQLite WAL store with busy_timeout, migrations & backup
│   └── sharing.py              # Sanitized JSON, CSV, Markdown & PyMuPDF PDF audit exports
├── Dockerfile / docker-compose.yml / .dockerignore  # CPU-only non-root deployment
├── tests/                      # Unit, integration, UI & production suites (pytest)
├── data/                       # Documents, persisted indexes + manifest, datasets, results
└── docs/                       # Installation, config, deployment, security, guide & reports
```

## Verdict Definitions & Aggregation

| Verdict | Meaning |
|---|---|
| **Supported** | Retrieved evidence entails or adequately supports the claim. |
| **Contradicted** | Retrieved evidence conflicts with the claim. |
| **Insufficient Evidence** | Evidence does not provide enough information to support or refute the claim. This does **not** mean the claim is false. |

- **Verifier Failures & Fallbacks:** When the configured NLI cross-encoder fails to load or fails inference (with heuristic fallback disabled, the default), claims are marked **Unverified / Error** (`Insufficient Evidence` operational label with `unverified=True` and error details) — never `Supported`. When heuristic fallback is explicitly enabled, the verifier is recorded as `heuristic-nli-fallback` rather than the NLI model, and uncalibrated confidence scores are omitted (`N/A`).
- **Response-Level Summary Rule:** Evaluated in priority order: (1) any verifier error → `Verification Incomplete (Error)`; (2) 0 factual claims → `Abstained` / `No Verifiable Claims`; (3) any Contradicted → `Contains Contradicted Claims`; (4) Supported + Insufficient → `Partially Supported (Mixed)`; (5) all Insufficient → `Insufficient Evidence`; (6) all Supported → `All Claims Supported` (or `Supported (Heuristic Fallback — Not NLI)`).
- **RAGTruth Evaluation Policies:** `Contradicted` and `Insufficient Evidence` remain separate in claim-level metrics. Response-level detection supports both `contradicted_only` and `contradicted_or_insufficient` (with closed-context justification) and reports both in `policy_comparison`.

## Model-Internal Signal Analysis (Experimental — Phase 5)

ClaimGuard includes an optional, CPU-compatible model-internal signal subsystem in `verification/internal_signals/` that measures:
- **Perplexity (`perplexity.py`):** Sequence-level and token-level NLL/perplexity over non-padded tokens.
- **Token Shannon Entropy (`entropy.py`):** Per-token predictive entropy in nats (`H_t = -sum p * log(p)`) plus mean, median, max, and normalized spread.
- **Hidden-State Diagnostics (`hidden_states.py`):** Selected transformer layer L2-norm statistics, adjacent-token cosine stability, and experimental norm z-score outliers.
- **Optional Attention Statistics (`attention_analysis.py`):** Disabled by default; summarizes layer attention entropy only when the model/attention backend emits attention tensors (`attn_implementation="eager"`), otherwise returning `status="unsupported"`.

### Why a Local Causal LM Is Required
Standard Gemini Developer API responses expose generated text and token usage metadata, **not** full next-token probability distributions, raw logits, hidden layers, or attention maps. Therefore, model-internal signals are computed on CPU using a lightweight local surrogate causal LM (default `distilgpt2`, ~82M parameters, ~330 MB FP32 RAM) via teacher-forced forward passes over the generated text.

### Configuration & Disabling Individual Signals
Set in `.env` or pass flags cleanly to `RAGPipeline.run_query()`:
- `ENABLE_INTERNAL_SIGNALS=false` (master switch; disabled by default)
- `ENABLE_PERPLEXITY=true` / `ENABLE_TOKEN_ENTROPY=true` / `ENABLE_HIDDEN_STATES=false` / `ENABLE_ATTENTION_ANALYSIS=false`
- `INTERNAL_SIGNAL_MODEL=distilgpt2` | `INTERNAL_SIGNAL_DEVICE=cpu` | `INTERNAL_SIGNAL_MAX_LENGTH=512` | `INTERNAL_SIGNAL_BATCH_SIZE=4` | `INTERNAL_SIGNAL_LAYERS=-1`

To pre-cache `distilgpt2` once on Windows PowerShell (when online):
```powershell
python -c "from transformers import AutoTokenizer, AutoModelForCausalLM; AutoTokenizer.from_pretrained('distilgpt2'); AutoModelForCausalLM.from_pretrained('distilgpt2')"
```
To run the CPU benchmark (synthetic + in-memory + cached real model if present):
```powershell
$env:HF_HUB_OFFLINE="1"
python scripts/phase5_benchmark.py
```

### Scientific Limitations & Memory Considerations
- **Uncertainty != Falsehood:** High perplexity or high entropy shows surrogate LM surprise or phrasing ambiguity — **not** that a claim is false. Conversely, low entropy occurs on confident hallucinations too.
- **Independent of Verdicts:** Model-internal signals never override Phase 4 evidence-based verdicts (`Supported`, `Contradicted`, `Partially Supported`, `Insufficient Evidence`, `Not Verifiable`).
- **16 GB CPU RAM Budgeting:** Only one causal LM is kept resident at a time, and loading a local causal LM evicts idle NLI weights cleanly before allocating LM tensors (`avoid_concurrent_nli=True`). Auto-downloading large weights at query time is disabled cleanly; if weights are absent offline, signals report `status="unavailable"` without crashing.

## Phase 6: Multi-Signal Risk Aggregation & Calibration (`verification/risk/`)

Phase 6 combines Phase 3 retrieval diagnostics, Phase 4 evidence/NLI/consistency verification outputs, and Phase 5 experimental model-internal signals into structured, explainable, and statistically evaluated risk reports without altering evidence-based verdicts.

### Key Concepts (Explicit Distinction)
1. **Evidence-based Verdict (`Supported`, `Contradicted`, `Partially Supported`, `Insufficient Evidence`, `Not Verifiable`):** Determined strictly from retrieved evidence, NLI scores, factual checks, and intra-response consistency (never overridden by perplexity or entropy).
2. **Heuristic Risk Score (`score_type="heuristic_uncalibrated"`):** Transparent rule-based score anchored to evidence contradictions/gaps plus a bounded (`<= 0.10`) advisory nudge for internal uncertainty. Operational only (`LOW`, `MODERATE`, `HIGH`, `CRITICAL`, `INSUFFICIENT DATA`) — **not** a probability.
3. **ML Meta-Classifier Raw Score (`score_type="ml_raw_uncalibrated"`):** Uncalibrated decision output from CPU-trained scikit-learn pipelines (`logistic_regression` baseline, `random_forest`, `gradient_boosting`) inside `verification/risk/meta_classifier.py`.
4. **Calibrated Hallucination Probability (`calibrated_hallucination_probability`):** Populated **only** when Platt scaling (`min_samples >= 12`) or Isotonic regression (`min_samples >= 30`) has been successfully fitted on a separate held-out validation split (`is_calibrated=True`). Otherwise remains `None`.

### Components & Safeguards
- **Signal Normalization & Missingness (`normalization.py`, `feature_extractor.py`):** Preserves raw measurements, converts signals with training-only normalization parameters (`SignalNormalizer`), and tracks explicit `*_missing` indicators (`phase6_v1` schema, 31 numeric features).
- **Artifact Persistence & Safe Loading (`meta_classifier.py`, `calibration.py`, `pipeline.py`):** Supports saving/loading both trained `RiskMetaClassifier` models (`RISK_MODEL_PATH`) and fitted validation calibrators (`RISK_CALIBRATOR_PATH`) with schema validation and safe fallback to heuristic/uncalibrated scoring when artifacts are absent or invalid.
- **Data-Leakage Prevention (`splits.py`):** Splits datasets into `train`, `val` (calibration), and `test` sets using normalized-text duplicate grouping and document-level grouping (`GroupShuffleSplit`), flagging tiny sample counts as strictly experimental.
- **Evaluation & Calibration Metrics (`calibration.py`, `evaluation.py`):** Reports Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, FPR, FNR, Brier score, Expected Calibration Error (ECE), Log Loss, reliability diagram bins, per-class metrics, and claim-type breakdowns (leaving single-class undefined ranking metrics as `None`).
- **Explainability (`explanation.py`, `report.py`):** Surfaces risk-increasing/reducing/missing signals, contradiction vs. absent-evidence status, standardized log-odds feature contributions for Logistic Regression, and non-causal global importances for tree ensembles.
- **Ablation & CPU Benchmark (`scripts/phase6_ablation.py`, `scripts/phase6_benchmark.py`):** Executes Experiments A–F across feature subsets and benchmarks CPU latency/RAM:
```powershell
$env:HF_HUB_OFFLINE="1"
python scripts/phase6_ablation.py
python scripts/phase6_benchmark.py
```
- **Dataset & Sample-Size Limitations:** Local `fever_subset.jsonl` (10 samples) and `ragtruth_subset.jsonl` (6 samples) are kept strictly separated and are too small to claim real-world statistical generalization from trained meta-classifiers; Experiments A–F on synthetic stress cohorts verify pipeline mechanics only.

## Technologies

| Component | Technology | Notes |
|---|---|---|
| Language | Python 3.10+ | Tested on Python 3.13.7 (CPU-only) |
| UI | Streamlit (9 Pages) | Overview, AI Chat, Claim Analysis, Evidence Explorer, Internal Signals, Risk, Research, Docs, Settings |
| Dense Retrieval | FAISS + Sentence Transformers | **Recommended default (`dense`)** per Phase 8.2 benchmark (`MRR=0.9597`) |
| Lexical & Fusion | BM25 (`rank-bm25`) & Hybrid RRF | Configurable retrieval alternatives preserved cleanly |
| Answer Generation | Google Gemini (configurable) | Explicit `extractive-evidence-synthesizer` option/fallback with provenance tracking |
| Claim Verification | NLI (`cross-encoder/nli-deberta-v3-base`) | 5 operational verdicts (`Supported`, `Contradicted`, `Partially Supported`, `Insufficient Evidence`, `Not Verifiable`) |
| Supplementary Layer B/C | Heuristic Risk + Experimental ML | Layer C ML disabled by default (`ENABLE_EXPERIMENTAL_ML=false`); positive-slope Platt guard enabled |
| Persistence & Health | SQLite (WAL) + FastAPI `/health` | Schema migration v2 (`documents_metadata`), atomic online backup & log secret redaction |

## Documentation

- [Installation Guide](docs/installation.md)
- [Configuration Reference](docs/configuration.md)
- [CPU Deployment Guide](docs/deployment.md)
- [Security & Privacy](docs/security.md)
- [User Guide](docs/user_guide.md)
- [Model & Scientific Limitations](docs/model_limitations.md)
- [Architecture](docs/architecture.md)
- [Phase 9 Final Production Report](docs/phase9_final_report.md)
- [Task Tracker](docs/tasks.md)

## Team

- Shivam Patel, Utkarsh Singh, Rajkumar Makwana, Vineet Dode
- Guide: Prof. Kapil Sahu | External Guide: Harshal Jadhav

## License

Academic project — not licensed for production use.
