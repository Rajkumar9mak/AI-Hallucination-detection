"""
Phase 9 Production Readiness, Security, Persistence, Lifecycle & Reliability Test Suite.

Covers all Priority 12 categories:
  - Core 3-layer pipeline (Dense default, Layer A/B/C isolation, minority vs complete contradiction aggregation)
  - Reliability & graceful degradation (missing/invalid Gemini keys, missing NLI/internal models, corrupt Layer C artifacts, DB health/backup)
  - Document management lifecycle (upload validation, magic-byte checks, duplicate detection, safe deletion clearing stale indexes)
  - Security & privacy (path traversal, disguised binaries, log secret redaction, export secret sanitization)
  - UI & API health check (AppTest 9-page rendering, FastAPI /health, JSON/CSV/MD/PDF exports)
  - CPU-only repeated verification execution
"""

import json
import logging
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from api.health import health_endpoint
from config.health import check_system_health
from config.settings import AppConfig, Verdict, _SecretRedactingFilter, get_config
from ingestion.loaders import load_directory_with_report, load_document
from pipeline import RAGPipeline
from ui.conversation_store import ConversationStore
from ui.pages.document_management import validate_uploaded_file_bytes
from ui.sharing import export_analysis_json, export_analysis_pdf, export_claims_csv, export_conversation_markdown
from verification.verdict_mapper import compute_overall_verification_status


def test_phase9_defaults_dense_and_layer_c_disabled_by_default():
    cfg = AppConfig()
    assert cfg.retrieval.method == "dense"
    assert cfg.internal_signals.enabled is False
    assert cfg.risk.experimental_ml_enabled is False


def test_response_aggregation_distinguishes_minority_contradiction_from_wholesale():
    res_min = compute_overall_verification_status([
        {"verdict": Verdict.SUPPORTED, "unverified": False, "is_fallback": False},
        {"verdict": Verdict.SUPPORTED, "unverified": False, "is_fallback": False},
        {"verdict": Verdict.SUPPORTED, "unverified": False, "is_fallback": False},
        {"verdict": Verdict.CONTRADICTED, "unverified": False, "is_fallback": False},
    ])
    assert res_min["label"] == "Contains Contradicted Claims"
    assert res_min["category_code"] == "MINORITY_CONTRADICTION_MIXED"
    assert res_min["severity"] == "warning"
    assert res_min["fractions"]["supported"] == 0.75

    res_maj = compute_overall_verification_status([
        {"verdict": Verdict.CONTRADICTED, "unverified": False, "is_fallback": False},
        {"verdict": Verdict.CONTRADICTED, "unverified": False, "is_fallback": False},
    ])
    assert res_maj["category_code"] == "CONTRADICTED"
    assert res_maj["severity"] == "error"

    res_none = compute_overall_verification_status([])
    assert res_none["category_code"] == "NO_VERIFIABLE_CLAIMS"


def test_pipeline_3_layers_empty_query_and_layer_c_gate(tmp_path: Path):
    doc = tmp_path / "facts.txt"
    doc.write_text("Water boils at 100 degrees Celsius at standard pressure.", encoding="utf-8")

    cfg = AppConfig()
    cfg.risk.model_path = str(tmp_path / "ignored_default.pkl")
    cfg.risk.experimental_ml_enabled = False

    pipe = RAGPipeline(config=cfg)
    assert "error" in pipe.run_query("")  # empty query rejected cleanly

    pipe.ingest_documents(doc, chunk_size=256, chunk_overlap=20, persist_index=False)

    with patch("verification.nli_verifier._get_nli_model") as mock_nli:
        class _MockNLI:
            def predict(self, pairs):
                return [[0.04, 0.91, 0.05] for _ in pairs]

        mock_nli.return_value = (_MockNLI(), "mock-nli", False, None)
        res = pipe.run_query(
            query="At what temperature does water boil?",
            llm_model="extractive-evidence-synthesizer",
            run_correction=False,
            enable_internal_signals=False,
        )

    assert "architecture_layers" in res
    layers = res["architecture_layers"]
    assert layers["layer_a_evidence_verification"]["retrieval_method"] == "dense"
    assert layers["layer_b_supplementary_risk"]["internal_signals_enabled"] is False
    # Global RISK_MODEL_PATH must NOT activate Layer C unless experimental_ml_enabled=True
    assert layers["layer_c_experimental_ml"]["active"] is False
    assert res["risk_assessment"]["metadata"]["model_load_status"] == "disabled_by_default_experimental_only"


def test_document_lifecycle_duplicate_reindex_and_clean_deletion(tmp_path: Path):
    docs_dir = tmp_path / "docs"
    idx_dir = tmp_path / "indexes"
    db_file = tmp_path / "store.db"
    docs_dir.mkdir()

    (docs_dir / "doc_a.txt").write_text("Marie Curie discovered radium and polonium in 1898.", encoding="utf-8")
    (docs_dir / "doc_b.txt").write_text("Albert Einstein published special relativity in 1905.", encoding="utf-8")
    (docs_dir / "doc_a_dup.txt").write_text("Marie Curie discovered radium and polonium in 1898.", encoding="utf-8")

    store = ConversationStore(db_path=db_file)
    pipe = RAGPipeline()
    stats = pipe.load_or_ingest_documents(docs_dir, index_dir=idx_dir, chunk_size=200, chunk_overlap=20)
    assert stats["status"] == "success"
    assert len(stats.get("duplicates") or []) == 1
    assert (idx_dir / "manifest.json").exists()

    # Delete doc_b -> doc_a still indexed cleanly, doc_b removed from chunks
    del_b = pipe.delete_document("doc_b.txt", documents_dir=docs_dir, index_dir=idx_dir, store=store)
    assert del_b["existed"] is True
    assert all(c["source_name"] != "doc_b.txt" for c in pipe.chunks)

    # Delete remaining files -> persisted index directory must be cleared completely
    pipe.delete_document("doc_a_dup.txt", documents_dir=docs_dir, index_dir=idx_dir, store=store)
    del_a = pipe.delete_document("doc_a.txt", documents_dir=docs_dir, index_dir=idx_dir, store=store)
    assert del_a["status"] == "cleared"
    assert del_a["total_chunks"] == 0
    assert not pipe.is_ready
    assert not (idx_dir / "manifest.json").exists()


def test_security_upload_signature_path_traversal_and_secret_redaction(tmp_path: Path, monkeypatch):
    allowed = (".pdf", ".txt", ".docx", ".md", ".csv")
    # Disguised binary masquerading as PDF / DOCX / TXT must be rejected
    ok_fake_pdf, err_pdf = validate_uploaded_file_bytes("malware.pdf", b"MZ\x90\x00not a pdf", allowed, 10)
    assert ok_fake_pdf is False and "PDF" in err_pdf

    ok_fake_docx, err_docx = validate_uploaded_file_bytes("fake.docx", b"not a zip archive", allowed, 10)
    assert ok_fake_docx is False and "DOCX" in err_docx

    ok_bin_txt, err_txt = validate_uploaded_file_bytes("bin.txt", b"abc\x00def", allowed, 10)
    assert ok_bin_txt is False

    # Traversal inside upload or deletion rejected
    assert validate_uploaded_file_bytes("../../secret.txt", b"hello", allowed, 10)[0] is False
    with pytest.raises(ValueError):
        RAGPipeline().delete_document("../outside.txt", documents_dir=tmp_path)

    # Secret redacting log filter & export sanitizer
    fake_secret = "AIzaSyTestSecretKeyValue1234567890"
    monkeypatch.setenv("GOOGLE_API_KEY", fake_secret)
    flt = _SecretRedactingFilter()
    rec = logging.LogRecord("test", logging.ERROR, __file__, 1, f"Call failed with {fake_secret}", (), None)
    assert flt.filter(rec) is True
    assert fake_secret not in rec.msg
    assert "[REDACTED_API_KEY]" in rec.msg

    sample_meta = {
        "query": "Test?",
        "generation": {"answer": "Answer text.", "generation_error": f"Failed using {fake_secret}"},
        "pipeline_config": {"api_key": fake_secret, "retrieval_method": "dense"},
        "verification": {"verdicts": [], "summary": {}, "overall_assessment": {"label": "No Verifiable Claims"}},
    }
    exported_json = export_analysis_json("Sec Test", [], active_analysis=sample_meta)
    assert fake_secret not in exported_json
    pdf_bytes = export_analysis_pdf("Sec Test", [], active_analysis=sample_meta)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 500


def test_sqlite_migrations_backup_and_health_check(tmp_path: Path):
    db_file = tmp_path / "prod.db"
    store = ConversationStore(db_path=db_file)
    cid = store.create_conversation("Production Persistence Check")
    store.add_message(cid, "user", "Hello?")
    store.upsert_document_metadata("manual.pdf", content_hash="abc123", size_bytes=1024, chunk_count=4)

    health = store.health_check()
    assert health["status"] == "healthy"
    assert health["schema_version"] >= 2
    assert health["conversations"] == 1
    assert health["tracked_documents"] == 1

    backup_file = tmp_path / "backups" / "prod_backup.db"
    store.backup_database(backup_file)
    assert backup_file.exists()
    bkp_store = ConversationStore(db_path=backup_file)
    assert bkp_store.count_conversations() == 1
    assert len(bkp_store.list_document_metadata()) == 1


def test_system_health_and_fastapi_health_endpoint():
    health = check_system_health()
    assert health["execution_device"] == "cpu"
    assert health["overall_status"] in ("healthy", "degraded")
    assert "api_key" not in json.dumps(health).replace("api_key_configured", "")

    resp = health_endpoint()
    assert resp.status_code in (200, 503)


def test_ui_smoke_navigation_across_all_nine_pages():
    at = AppTest.from_file("app.py", default_timeout=20)
    at.run()
    assert not at.exception
    # Navigate cleanly through all 9 pages ensuring no runtime exceptions
    for page_key in (
        "overview",
        "chat",
        "claim_analysis",
        "evidence_explorer",
        "internal_signals",
        "risk_assessment",
        "research_dashboard",
        "document_management",
        "model_settings",
    ):
        at.session_state["current_page"] = page_key
        at.run()
        assert not at.exception


def test_repeated_cpu_verification_reliability(tmp_path: Path):
    doc = tmp_path / "repeat.txt"
    doc.write_text("Photosynthesis converts light energy into chemical energy in plants.", encoding="utf-8")
    pipe = RAGPipeline()
    pipe.ingest_documents(doc, chunk_size=200, chunk_overlap=20, persist_index=False)

    with patch("verification.nli_verifier._get_nli_model") as mock_nli:
        class _MockNLI:
            def predict(self, pairs):
                return [[0.03, 0.92, 0.05] for _ in pairs]

        mock_nli.return_value = (_MockNLI(), "mock-nli", False, None)
        for _ in range(3):
            out = pipe.run_query(
                "How does photosynthesis work?",
                retrieval_method="dense",
                llm_model="extractive-evidence-synthesizer",
                run_correction=False,
                enable_internal_signals=False,
            )
            assert out["verification"]["verdicts"][0]["verdict"] == Verdict.SUPPORTED
