# ClaimGuard AI — Installation Guide

## Hardware & OS Target
- **Verified Environment:** Windows 11 (x64), Python 3.13.7, CPU-only (`i5-13500H`, `16 GB` RAM).
- **Containerized Linux Target:** Debian slim (`python:3.13-slim`), CPU-only, non-root user.
- **No GPU Required:** All dense embedding (`sentence-transformers`), FAISS vector search, NLI (`cross-encoder/nli-deberta-v3-base`), and optional surrogate LM (`distilgpt2`) inference runs on CPU.

## 1. Local Python Setup (Windows PowerShell)

```powershell
git clone https://github.com/VineetDode/RAG-HALLUCINATION-DETECTION.git
cd RAG-HALLUCINATION-DETECTION
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pip check
```

## 2. Environment Configuration

```powershell
copy .env.example .env
```

Edit `.env` to add your Google AI Studio key (`GOOGLE_API_KEY=...`) if using Gemini generation. Without an API key, ClaimGuard safely runs using the local `extractive-evidence-synthesizer` fallback.

## 3. Pre-Caching Models for Offline Execution (Optional)

```powershell
python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/nli-deberta-v3-base')"
```

Optional surrogate internal signal model (`distilgpt2`, ~330 MB FP32 weights):
```powershell
python -c "from transformers import AutoTokenizer, AutoModelForCausalLM; AutoTokenizer.from_pretrained('distilgpt2'); AutoModelForCausalLM.from_pretrained('distilgpt2')"
```

Once cached, set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` when operating without external network access.

## 4. Verify Installation

```powershell
python -c "import json; from config.health import check_system_health; print(json.dumps(check_system_health(), indent=2))"
python -m pytest tests/test_phase9_production.py -v
```
