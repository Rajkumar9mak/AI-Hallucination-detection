"""Phase 2 stability and regression tests: SDKs, fallbacks, ingestion, security, and edge cases."""

from pathlib import Path
import builtins
import numpy as np
import pytest

from config.settings import Verdict
from generation.gemini_client import (
    call_gemini_text,
    is_valid_api_key,
    reset_gemini_cache,
    sanitize_error_message,
)
from generation.answer_generator import generate_answer
from ingestion.loaders import load_document, load_directory_with_report
from retrieval.bm25_store import BM25Store
from retrieval.faiss_store import FAISSStore
from retrieval import embeddings
from verification import nli_verifier
from verification.claim_extractor import extract_claims
from verification.verdict_mapper import verify_all_claims
from ui.pages.ai_chat import _sanitize_upload_filename


# ---------------------------------------------------------------------------
# 1. Gemini SDK integration, key handling, rate limits, & error sanitization
# ---------------------------------------------------------------------------

def test_gemini_missing_and_placeholder_api_keys():
    reset_gemini_cache()
    assert is_valid_api_key(None) is False
    assert is_valid_api_key("") is False
    assert is_valid_api_key("your_google_api_key_here") is False

    res = call_gemini_text("Hello", api_key="")
    assert res["ok"] is False
    assert res["error_type"] == "missing_api_key"


def test_gemini_available_and_unavailable_in_answer_generator(monkeypatch):
    evidence = [
        {"chunk_id": "c1", "source_name": "guide.txt", "page_number": 1, "text": "Water boils at 100 degrees Celsius at standard pressure."}
    ]

    # Case A: Gemini available via mocked call_gemini_text
    monkeypatch.setattr(
        "generation.answer_generator.call_gemini_text",
        lambda **kwargs: {
            "ok": True,
            "text": "Water boils at 100 degrees Celsius (guide.txt, Page 1).",
            "sdk": "google-genai",
            "error_type": None,
            "error": None,
            "token_count": {"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32},
        },
    )
    res_ok = generate_answer("At what temperature does water boil?", evidence, model_name="gemini-2.0-flash", api_key="fake-valid-key-12345")
    assert res_ok["is_fallback"] is False
    assert res_ok["model_used"] == "gemini-2.0-flash"
    assert res_ok["token_count"]["total_tokens"] == 32
    assert "100 degrees Celsius" in res_ok["answer"]

    # Case B: Gemini rate-limited / network error -> falls back cleanly without fabricating Gemini output
    monkeypatch.setattr(
        "generation.answer_generator.call_gemini_text",
        lambda **kwargs: {
            "ok": False,
            "text": None,
            "sdk": "google-genai",
            "error_type": "rate_limited",
            "error": "Gemini API rate limit or quota exceeded (429).",
            "token_count": None,
        },
    )
    res_fb = generate_answer("At what temperature does water boil?", evidence, model_name="gemini-2.0-flash", api_key="fake-valid-key-12345")
    assert res_fb["is_fallback"] is True
    assert res_fb["model_used"] == "extractive-evidence-synthesizer"
    assert res_fb["error_type"] == "rate_limited"
    assert "100 degrees Celsius" in res_fb["answer"]


def test_error_sanitization_redacts_api_keys():
    fake_key = "AIzaSyD-ExampleSecretKeyValue1234567890"
    raw = f"Request failed for key={fake_key} api_key={fake_key}"
    cleaned = sanitize_error_message(raw, secret=fake_key)
    assert fake_key not in cleaned
    assert "REDACTED" in cleaned


# ---------------------------------------------------------------------------
# 2. Empty and Malformed Inputs
# ---------------------------------------------------------------------------

def test_empty_and_malformed_inputs():
    # Empty query
    res_empty_q = generate_answer("   ", [{"chunk_id": "1", "text": "Some text", "page_number": 1}])
    assert res_empty_q["error_type"] == "invalid_input"

    # Empty evidence
    res_empty_ev = generate_answer("What is X?", [])
    assert "no relevant evidence" in res_empty_ev["answer"].lower()

    # Empty answer claim extraction
    c_empty = extract_claims("", method="rule_based")
    assert c_empty["total_claims"] == 0

    # Malformed filename sanitization
    with pytest.raises(ValueError):
        _sanitize_upload_filename("../../secret.pdf")
    with pytest.raises(ValueError):
        _sanitize_upload_filename("bad\x00file.txt")
    assert _sanitize_upload_filename("report_2026.pdf") == "report_2026.pdf"


# ---------------------------------------------------------------------------
# 3. Embedding, FAISS, and BM25 Fallback Paths (and Real Backends)
# ---------------------------------------------------------------------------

def test_embedding_fallback_explicit_status(monkeypatch):
    embeddings._model = None
    embeddings._model_requested = None
    embeddings._model_name = None
    embeddings._use_fallback = False
    embeddings._load_error = None

    real_import = builtins.__import__

    def _block_st(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise ImportError("Simulated missing sentence_transformers")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_st)
    vecs = embeddings.embed_texts(["alpha beta", "gamma delta"], model_name="all-MiniLM-L6-v2")
    assert vecs.shape == (2, 384)
    status = embeddings.get_embedding_status()
    assert status["is_fallback"] is True
    assert status["actual_model"] == "fallback-hash-384"
    assert status["requested_model"] == "all-MiniLM-L6-v2"


def test_faiss_real_and_numpy_fallback(monkeypatch):
    chunks = [
        {"chunk_id": "c1", "source_name": "a.txt", "page_number": 1, "text": "first"},
        {"chunk_id": "c2", "source_name": "a.txt", "page_number": 1, "text": "second"},
    ]
    embs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    # Real FAISS if installed
    from retrieval import faiss_store as fs
    if fs._has_faiss():
        store_real = FAISSStore()
        store_real.build_index(chunks, embs)
        assert store_real.backend == "faiss"
        assert store_real.search(np.array([0.9, 0.1], dtype=np.float32), top_k=1)[0]["chunk_id"] == "c1"

    # Explicit NumPy fallback path
    monkeypatch.setattr(fs, "_has_faiss", lambda: False)
    store_np = FAISSStore()
    store_np.build_index(chunks, embs)
    assert store_np.backend == "numpy"
    assert store_np.search(np.array([0.1, 0.9], dtype=np.float32), top_k=1)[0]["chunk_id"] == "c2"


def test_bm25_real_and_builtin_fallback(monkeypatch):
    from retrieval import bm25_store as bs
    chunks = [
        {"chunk_id": "c1", "source_name": "a.txt", "page_number": 1, "text": "solar energy panels"},
        {"chunk_id": "c2", "source_name": "a.txt", "page_number": 1, "text": "ocean tidal currents"},
    ]

    store_default = BM25Store()
    store_default.build_index(chunks)
    assert store_default.backend in ("rank_bm25", "builtin_bm25_fallback")
    assert store_default.search("solar panels", top_k=1)[0]["chunk_id"] == "c1"

    monkeypatch.setattr(bs, "_get_bm25_class", lambda: (bs._BuiltinBM25Okapi, "builtin_bm25_fallback"))
    store_fb = BM25Store()
    store_fb.build_index(chunks)
    assert store_fb.backend == "builtin_bm25_fallback"
    assert store_fb.search("ocean tidal", top_k=1)[0]["chunk_id"] == "c2"


# ---------------------------------------------------------------------------
# 4. DOCX Ingestion & Invalid Documents
# ---------------------------------------------------------------------------

def test_docx_ingestion_and_invalid_documents(tmp_path: Path):
    import docx

    docx_path = tmp_path / "sample.docx"
    doc = docx.Document()
    doc.add_paragraph("Retrieval-Augmented Generation uses external evidence.")
    tbl = doc.add_table(rows=1, cols=2)
    tbl.cell(0, 0).text = "Metric"
    tbl.cell(0, 1).text = "Value"
    doc.save(str(docx_path))

    pages = load_document(docx_path)
    assert len(pages) == 1
    assert "Retrieval-Augmented Generation" in pages[0]["text"]
    assert "Metric | Value" in pages[0]["text"]
    assert pages[0]["source_name"] == "sample.docx"

    # Zero-byte invalid file
    empty_file = tmp_path / "zero.txt"
    empty_file.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        load_document(empty_file)

    # Corrupt DOCX file + unsupported extension in directory report
    bad_docx = tmp_path / "corrupt.docx"
    bad_docx.write_bytes(b"not a valid zip docx archive")
    bad_ext = tmp_path / "script.py"
    bad_ext.write_text("print(1)", encoding="utf-8")

    report = load_directory_with_report(tmp_path)
    assert "sample.docx" in report["files_loaded"]
    err_files = {e["file"] for e in report["file_errors"]}
    assert "zero.txt" in err_files
    assert "corrupt.docx" in err_files
    assert any("script.py" in w for w in report["warnings"])


# ---------------------------------------------------------------------------
# 5. NLI Available (Mocked) vs Unavailable
# ---------------------------------------------------------------------------

def test_nli_available_vs_unavailable(monkeypatch):
    nli_verifier.reset_nli_cache()

    class _WorkingNLI:
        def predict(self, pairs):
            return [[0.02, 0.94, 0.04] for _ in pairs]

    monkeypatch.setattr(
        nli_verifier,
        "_get_nli_model",
        lambda model_name="cross-encoder/nli-deberta-v3-base", device="cpu", allow_fallback=False: (
            _WorkingNLI(), model_name, False, None
        ),
    )
    ok_res = verify_all_claims(
        claims=[{"claim_id": "c1", "claim_text": "Earth orbits the Sun."}],
        evidence_chunks=[{"chunk_id": "e1", "source_name": "astro.txt", "page_number": 1, "text": "Earth orbits the Sun."}],
    )
    assert ok_res["verification_status"] == "verified"
    assert ok_res["verdicts"][0]["verdict"] == Verdict.SUPPORTED

    # Unavailable NLI
    monkeypatch.setattr(
        nli_verifier,
        "_get_nli_model",
        lambda model_name="cross-encoder/nli-deberta-v3-base", device="cpu", allow_fallback=False: (
            None, "nli_load_error", False, "ImportError: NLI unavailable"
        ),
    )
    err_res = verify_all_claims(
        claims=[{"claim_id": "c1", "claim_text": "Earth orbits the Sun."}],
        evidence_chunks=[{"chunk_id": "e1", "source_name": "astro.txt", "page_number": 1, "text": "Earth orbits the Sun."}],
        allow_fallback=False,
    )
    assert err_res["verification_status"] == "error"
    assert err_res["verdicts"][0]["verdict"] != Verdict.SUPPORTED
    assert err_res["verdicts"][0]["unverified"] is True
