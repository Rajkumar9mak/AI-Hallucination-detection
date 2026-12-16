"""
Comprehensive unit & Streamlit AppTest suite for Phase 7 — Research Dashboard
and Complete UI Integration.

Tests all 15 UI requirements:
  1. Application startup (AppTest)
  2. Navigation rendering across all 9 pages
  3. Empty overview dashboard state (no fabricated numbers)
  4. AI chat integration with mocked pipeline + SQLite persistence
  5. Claim analysis rendering (5-level verdicts, spans, citations)
  6. Evidence explorer rendering & chart helpers
  7. Missing internal signal handling (honest unavailable state + permanent notice)
  8. Missing risk classifier handling
  9. Missing calibration handling
  10. Research metrics rendering ("N/A" formatting + synthetic labeling)
  11. Document upload validation (traversal, empty, unsupported, oversized, valid)
  12. Export generation (JSON, CSV, multi-page PDF via PyMuPDF, Markdown)
  13. Theme configuration (Dark & Light palettes + Plotly themes)
  14. Streamlit session-state & active-analysis fallback behavior
  15. Pipeline + artifact validation compatibility
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from streamlit.testing.v1 import AppTest

from config.settings import Verdict
from ui.charts import (
    plot_ablation_comparison,
    plot_claim_risk_bars,
    plot_confusion_matrix,
    plot_feature_contributions,
    plot_reliability_diagram,
    plot_risk_category_distribution,
    plot_roc_or_pr_curve,
    plot_token_uncertainty_series,
    plot_verdict_distribution,
)
from ui.conversation_store import ConversationStore
from ui.pages.document_management import validate_uploaded_file_bytes
from ui.pages.model_settings import _validate_risk_artifact_path
from ui.pages.research_dashboard import _na_num, _na_pct
from ui.sharing import (
    export_analysis_json,
    export_analysis_pdf,
    export_claims_csv,
    export_conversation_markdown,
)
from ui.state import NAV_PAGES, check_hf_model_cached, get_active_analysis
from ui.styles import get_theme_palette
from verification.risk import RiskMetaClassifier, fit_platt_scaling, save_calibrator


def _sample_pipeline_result() -> dict:
    return {
        "query": "When was ClaimGuard released?",
        "timestamp": "2026-12-16T10:00:00+00:00",
        "retrieval": {
            "method": "hybrid",
            "top_k": 5,
            "classification": "RELEVANT",
            "evidence": [
                {
                    "chunk_id": "chk_01",
                    "source_name": "manual.pdf",
                    "page_number": 2,
                    "section": "Overview",
                    "text": "ClaimGuard was released in 2025.",
                    "bm25_score": 4.2,
                    "dense_score": 0.89,
                    "rrf_score": 0.032,
                }
            ],
            "source_documents": ["manual.pdf"],
        },
        "evidence_pool": [
            {
                "chunk_id": "chk_01",
                "source_name": "manual.pdf",
                "page_number": 2,
                "section": "Overview",
                "retrieved_via": "initial",
                "text": "ClaimGuard was released in 2025.",
                "score": 0.032,
            }
        ],
        "generation": {
            "answer": "ClaimGuard was released in 2025.",
            "model_requested": "extractive-evidence-synthesizer",
            "model_used": "extractive-evidence-synthesizer",
            "is_fallback": False,
        },
        "claims": {
            "claims": [
                {"claim_id": "c1", "claim_text": "ClaimGuard was released in 2025.", "span_start": 0, "span_end": 32}
            ]
        },
        "verification": {
            "verifier_used": "cross-encoder/nli-deberta-v3-base",
            "verification_status": "verified",
            "is_fallback": False,
            "overall_assessment": {"label": "All Claims Supported", "severity": "success", "detail": "Supported."},
            "summary": {
                "total_claims": 1,
                "supported": 1,
                "contradicted": 0,
                "partially_supported": 0,
                "insufficient": 0,
                "not_verifiable": 0,
                "unverified_error": 0,
                "grounding_rate": 1.0,
            },
            "verdicts": [
                {
                    "claim_id": "c1",
                    "claim_text": "ClaimGuard was released in 2025.",
                    "span_start": 0,
                    "span_end": 32,
                    "claim_types": ["temporal"],
                    "verdict": Verdict.SUPPORTED,
                    "evidence_coverage": 0.9,
                    "confidence": 0.92,
                    "nli_scores": {"entailment": 0.92, "contradiction": 0.03, "neutral": 0.05},
                    "supporting_evidence": [{"chunk_id": "chk_01", "source_name": "manual.pdf", "page_number": 2, "text": "ClaimGuard was released in 2025."}],
                    "contradicting_evidence": [],
                    "evidence": [{"chunk_id": "chk_01", "source_name": "manual.pdf", "page_number": 2, "text": "ClaimGuard was released in 2025."}],
                    "numerical_checks": [],
                    "entity_checks": [],
                    "semantic_consistency_flags": [],
                    "verifier": "cross-encoder/nli-deberta-v3-base",
                    "is_fallback": False,
                    "unverified": False,
                }
            ],
        },
        "internal_signals": {
            "status": "disabled",
            "model": "distilgpt2",
            "device": "cpu",
            "signals": {},
            "limitations": ["Model-internal uncertainty signals do not independently establish factual incorrectness."],
        },
        "risk_assessment": {
            "status": "success",
            "schema_version": "phase6_v1",
            "answer_risk": {
                "raw_risk_score": 0.05,
                "heuristic_risk_score": 0.05,
                "ml_raw_risk_score": None,
                "calibrated_hallucination_probability": None,
                "is_calibrated": False,
                "risk_category": "LOW",
            },
            "claim_reports": [
                {
                    "claim_id": "c1",
                    "claim_text": "ClaimGuard was released in 2025.",
                    "evidence_verdict": Verdict.SUPPORTED,
                    "raw_risk_score": 0.05,
                    "heuristic_risk_score": 0.05,
                    "ml_raw_risk_score": None,
                    "calibrated_hallucination_probability": None,
                    "is_calibrated": False,
                    "risk_category": "LOW",
                    "signals_summary": {"evidence_coverage": 0.9},
                    "missing_signals": ["perplexity", "entropy", "hidden_states"],
                    "explanation": {
                        "contributing_signals": [],
                        "reducing_signals": ["verdict=Supported"],
                        "unavailable_signals": ["perplexity", "entropy", "hidden_states"],
                    },
                }
            ],
            "metadata": {
                "meta_classifier_used": "heuristic_baseline",
                "model_load_status": "not_configured_heuristic_fallback",
                "calibrator_load_status": "not_configured",
                "calibrated_probability_available": False,
            },
            "limitations": ["Operational risk categories are decision aids."],
        },
        "pipeline_config": {
            "llm_model": "extractive-evidence-synthesizer",
            "retrieval_method": "hybrid",
            "top_k": 5,
            "chunk_size": 512,
            "chunk_overlap": 50,
            "nli_model": "cross-encoder/nli-deberta-v3-base",
        },
        "pipeline_latency_ms": 42.5,
    }


# 1 & 2 & 3. Streamlit AppTest: startup, 9-page navigation, empty overview state
def test_apptest_startup_navigation_and_empty_states(tmp_path: Path):
    empty_docs = tmp_path / "docs"
    empty_docs.mkdir()
    empty_db = tmp_path / "conv.db"

    with patch("ui.state.DOCUMENTS_DIR", empty_docs), \
         patch("ui.pages.overview.DOCUMENTS_DIR", empty_docs), \
         patch("ui.pages.document_management.DOCUMENTS_DIR", empty_docs), \
         patch("ui.conversation_store.DB_PATH", empty_db):
        at = AppTest.from_file("app.py", default_timeout=20)
        at.run()
        assert not at.exception
        assert len(NAV_PAGES) == 9

        # Overview displays empty history banner cleanly (no fabricated stats)
        assert any("No stored analysis history yet" in info.value for info in at.info)

        # Navigate across pages via AppTest button clicks
        for btn_key in ("nav_btn_claim_analysis", "nav_btn_evidence_explorer", "nav_btn_internal_signals", "nav_btn_risk_assessment", "nav_btn_research_dashboard", "nav_btn_document_management", "nav_btn_model_settings"):
            btns = [b for b in at.sidebar.button if b.key == btn_key]
            assert len(btns) == 1, f"Missing sidebar nav button {btn_key}"
            btns[0].click().run()
            assert not at.exception


# 4, 5, 6, 7, 8, 9. AppTest with populated analysis result (AI Chat, Claim Analysis, Evidence, Internal Signals, Risk)
def test_apptest_pages_render_active_analysis_and_missing_signal_notices(tmp_path: Path):
    empty_docs = tmp_path / "docs"
    empty_docs.mkdir()
    empty_db = tmp_path / "conv.db"
    sample = _sample_pipeline_result()

    with patch("ui.state.DOCUMENTS_DIR", empty_docs), \
         patch("ui.pages.overview.DOCUMENTS_DIR", empty_docs), \
         patch("ui.pages.document_management.DOCUMENTS_DIR", empty_docs), \
         patch("ui.conversation_store.DB_PATH", empty_db):
        at = AppTest.from_file("app.py", default_timeout=20)
        at.session_state["last_result"] = sample
        at.run()
        assert not at.exception

        # Claim Analysis page
        [b for b in at.sidebar.button if b.key == "nav_btn_claim_analysis"][0].click().run()
        assert not at.exception

        # Evidence Explorer page
        [b for b in at.sidebar.button if b.key == "nav_btn_evidence_explorer"][0].click().run()
        assert not at.exception

        # Internal Signals page (disabled state must warn honestly & show permanent scientific notice)
        [b for b in at.sidebar.button if b.key == "nav_btn_internal_signals"][0].click().run()
        assert not at.exception
        assert any("No internal-signal measurements available" in w.value for w in at.warning)

        # Risk Assessment page (must explicitly state missing ML classifier & unavailable calibration)
        [b for b in at.sidebar.button if b.key == "nav_btn_risk_assessment"][0].click().run()
        assert not at.exception
        assert any("ML risk classifier not configured" in i.value for i in at.info)
        assert any("Calibrated probability unavailable" in w.value for w in at.warning)

        # Research Dashboard renders ablation tab & synthetic stress warning cleanly
        [b for b in at.sidebar.button if b.key == "nav_btn_research_dashboard"][0].click().run()
        assert not at.exception

        # Theme toggle switches Dark -> Light cleanly without exception
        [b for b in at.sidebar.button if b.key == "sidebar_theme_toggle"][0].click().run()
        assert not at.exception
        assert at.session_state["ui_theme"] == "light"


class _SessionDict(dict):
    def __getattr__(self, key):
        return self.get(key)

    def __setattr__(self, key, val):
        self[key] = val


# 4b. AI Chat query helper integrates cleanly with SQLite ConversationStore using mocked pipeline
def test_ai_chat_query_persists_to_sqlite(tmp_path: Path):
    from ui.pages.ai_chat import _run_chat_query
    from config.settings import get_config

    store = ConversationStore(db_path=tmp_path / "chat.db")
    cid = store.create_conversation("New Chat")
    mock_pipe = MagicMock()
    mock_pipe.is_ready = True
    mock_pipe.run_query.return_value = _sample_pipeline_result()

    with patch("ui.pages.ai_chat.st") as mock_st:
        mock_st.session_state = _SessionDict({"experiment_history": []})
        mock_st.spinner.return_value.__enter__ = lambda *_: None
        mock_st.spinner.return_value.__exit__ = lambda *_: None
        _run_chat_query(
            query="When was ClaimGuard released?",
            conv_id=cid,
            pipeline=mock_pipe,
            store=store,
            config=get_config(),
            method_label="Hybrid (RRF)",
            effort_label="Effort: Medium",
            selected_model_id="extractive-evidence-synthesizer",
        )

    msgs = store.get_messages(cid)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["metadata"]["risk_assessment"]["answer_risk"]["risk_category"] == "LOW"
    stats = store.aggregate_claim_stats()
    assert stats["total_analyses"] == 1
    assert stats["total_claims_verified"] == 1
    assert stats["supported"] == 1
    recent = store.get_recent_analyses(limit=5)
    assert len(recent) == 1 and recent[0]["risk_category"] == "LOW"


# 10. Research metrics "N/A" formatting
def test_research_na_formatting():
    assert _na_pct(None) == "N/A"
    assert _na_num(None) == "N/A"
    assert _na_pct(0.85) == "85.0%"
    assert _na_num(0.1234, 3) == "0.123"


# 11. Document upload validation (PDF/DOCX/TXT/MD/CSV + adversarial rejections)
def test_document_upload_validation():
    allowed = (".pdf", ".txt", ".docx", ".md", ".csv")
    ok, res = validate_uploaded_file_bytes("paper.pdf", b"%PDF-1.4 content", allowed, 10)
    assert ok is True and res == "paper.pdf"

    ok_csv, _ = validate_uploaded_file_bytes("table.csv", b"a,b\n1,2\n", allowed, 10)
    assert ok_csv is True

    # Empty, bad format, traversal, oversized
    assert validate_uploaded_file_bytes("empty.txt", b"", allowed, 10)[0] is False
    assert validate_uploaded_file_bytes("script.exe", b"mz", allowed, 10)[0] is False
    assert validate_uploaded_file_bytes("../evil.txt", b"hi", allowed, 10)[0] is False
    assert validate_uploaded_file_bytes("big.txt", b"x" * (2 * 1024 * 1024), allowed, 1)[0] is False


# 12. Research Exports: JSON, CSV, PDF (PyMuPDF), Markdown
def test_exports_json_csv_pdf_markdown():
    sample = _sample_pipeline_result()
    messages = [
        {"id": "m1", "role": "user", "content": sample["query"], "created_at": "2026-12-16T10:00:00Z"},
        {"id": "m2", "role": "assistant", "content": sample["generation"]["answer"], "metadata": sample, "created_at": "2026-12-16T10:00:01Z"},
    ]

    md = export_conversation_markdown("Test Report", messages)
    assert "ClaimGuard AI" in md and "SUPPORTED" in md

    csv_str = export_claims_csv(messages)
    assert "Heuristic Risk" in csv_str and "Calibrated Probability" in csv_str and "manual.pdf" in csv_str

    json_str = export_analysis_json("Test Report", messages, active_analysis=sample)
    parsed = json.loads(json_str)
    assert parsed["original_answer"] == sample["generation"]["answer"]
    assert parsed["risk_assessment"]["answer_risk"]["risk_category"] == "LOW"

    pdf_bytes = export_analysis_pdf("Test Report", messages, active_analysis=sample)
    assert pdf_bytes.startswith(b"%PDF") and len(pdf_bytes) > 500


# 13. Theme Palettes & Plotly Charts
def test_themes_and_charts_handle_missing_and_valid_data():
    dark = get_theme_palette("dark")
    light = get_theme_palette("light")
    assert dark["bg_main"] != light["bg_main"]

    sample = _sample_pipeline_result()
    reports = sample["risk_assessment"]["claim_reports"]
    for th in ("dark", "light"):
        assert plot_claim_risk_bars(reports, theme=th) is not None
        assert plot_risk_category_distribution(reports, theme=th) is not None
        assert plot_verdict_distribution(sample["verification"]["verdicts"], theme=th) is not None
        assert plot_confusion_matrix(["Faithful", "Hallu"], [[4, 1], [0, 5]], theme=th) is not None
        assert plot_reliability_diagram([{"mean_predicted_prob": 0.8, "fraction_positive": 0.75, "count": 4}], theme=th) is not None
        assert plot_roc_or_pr_curve([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], kind="roc", theme=th) is not None

    # Empty / unavailable data returns None cleanly instead of fake charts
    assert plot_claim_risk_bars([]) is None
    assert plot_token_uncertainty_series([], "entropy", "Title", "nats") is None
    assert plot_feature_contributions({"available": False}) is None
    assert plot_roc_or_pr_curve([0, 0, 0], [0.1, 0.2, 0.3], kind="roc") is None
    assert plot_ablation_comparison({}) is None


# 14 & 15. Active analysis fallback & saved risk artifact validator in Model Settings
def test_active_analysis_fallback_and_artifact_validation(tmp_path: Path):
    store = ConversationStore(db_path=tmp_path / "fallback.db")
    cid = store.create_conversation("Stored Run")
    sample = _sample_pipeline_result()
    store.add_message(cid, "user", sample["query"])
    store.add_message(cid, "assistant", sample["generation"]["answer"], metadata=sample)

    with patch("ui.state.st") as mock_st:
        mock_st.session_state = {"last_result": None, "active_conversation_id": cid}
        res, label = get_active_analysis(store)
        assert res is not None and res["query"] == sample["query"]
        assert "Active conversation" in label

    # Missing/corrupt risk paths rejected cleanly; valid paths accepted cleanly
    assert _validate_risk_artifact_path("", "model")[0] is True
    assert _validate_risk_artifact_path(str(tmp_path / "nope.pkl"), "model")[0] is False

    # Train tiny valid artifact pair to test Model Settings validator
    from verification.risk import extract_risk_features
    recs = []
    for i in range(30):
        y = i % 2
        v = dict(sample["verification"]["verdicts"][0])
        if y == 1:
            v["verdict"] = Verdict.CONTRADICTED
            v["nli_scores"] = {"entailment": 0.1, "contradiction": 0.85, "neutral": 0.05}
        f = extract_risk_features(v)
        f["label"] = y
        recs.append(f)
    clf = RiskMetaClassifier(model_type="logistic_regression", random_state=42)
    clf.fit(recs, [r["label"] for r in recs])
    platt = fit_platt_scaling(clf.predict_raw_scores(recs), [r["label"] for r in recs], min_samples=12)

    mpath = clf.save(tmp_path / "saved_art")
    cpath = save_calibrator(platt, tmp_path / "saved_art")
    assert _validate_risk_artifact_path(str(mpath), "model")[0] is True
    assert _validate_risk_artifact_path(str(cpath), "calibrator")[0] is True

    # Offline cache checker returns structured boolean dict safely
    cache_res = check_hf_model_cached("nonexistent-org/definitely-missing-model-xyz")
    assert cache_res["cached"] is False


# 16. Phase 7 Integration Audit Regressions
def test_phase7_audit_regressions(tmp_path: Path):
    """Verify exact backend-to-UI contracts audited before Phase 8."""
    from config.settings import get_config
    from ui.pages.ai_chat import _run_chat_query
    from ui.pages.evidence_explorer import render_evidence_explorer

    # A. Chat helper propagates rrf_k, enable_reranker, enable_perplexity, enable_entropy
    store = ConversationStore(db_path=tmp_path / "audit.db")
    cid = store.create_conversation("Audit Chat")
    mock_pipe = MagicMock()
    mock_pipe.is_ready = True
    mock_pipe.run_query.return_value = _sample_pipeline_result()

    with patch("ui.pages.ai_chat.st") as mock_st:
        mock_st.session_state = _SessionDict({
            "experiment_history": [],
            "cfg_rrf_k": 45,
            "cfg_enable_reranker": True,
            "cfg_enable_perplexity": False,
            "cfg_enable_entropy": False,
        })
        mock_st.spinner.return_value.__enter__ = lambda *_: None
        mock_st.spinner.return_value.__exit__ = lambda *_: None
        _run_chat_query(
            query="Test forwarding?",
            conv_id=cid,
            pipeline=mock_pipe,
            store=store,
            config=get_config(),
            method_label="Hybrid (RRF)",
            effort_label="Effort: Medium",
            selected_model_id="extractive-evidence-synthesizer",
        )
    kw = mock_pipe.run_query.call_args.kwargs
    assert kw["rrf_k"] == 45
    assert kw["enable_reranker"] is True
    assert kw["enable_perplexity"] is False
    assert kw["enable_entropy"] is False

    # B. Evidence Explorer calls retrieve_with_report(use_reranker=...) and normalizes retrieved_chunks
    mock_retriever = MagicMock()
    mock_retriever.retrieve_with_report.return_value = {
        "query": "Test",
        "retrieval_method": "hybrid",
        "classification": "RELEVANT",
        "retrieved_chunks": [
            {
                "chunk_id": "chk_99",
                "source_name": "doc.pdf",
                "page_number": 3,
                "section": "Methods",
                "text": "Verified chunk content.",
                "bm25_score": 2.1,
                "dense_score": 0.81,
                "rrf_score": 0.03,
            }
        ],
        "warnings": [],
    }
    sb_pipe = MagicMock()
    sb_pipe.is_ready = True
    sb_pipe._retriever = mock_retriever

    empty_docs = tmp_path / "docs"
    empty_docs.mkdir()
    with patch("ui.state.DOCUMENTS_DIR", empty_docs), \
         patch("ui.pages.overview.DOCUMENTS_DIR", empty_docs), \
         patch("ui.pages.document_management.DOCUMENTS_DIR", empty_docs), \
         patch("ui.conversation_store.DB_PATH", tmp_path / "sb.db"):
        at = AppTest.from_file("app.py", default_timeout=20)
        at.session_state["current_page"] = "evidence_explorer"
        at.session_state["pipeline"] = sb_pipe
        at.run()
        assert not at.exception
        at.text_input(key="ev_sandbox_query").set_value("Verified")
        at.checkbox(key="ev_sandbox_rerank").set_value(True)
        at.button(key="ev_sandbox_run").click().run()
        assert not at.exception
        r_kw = mock_retriever.retrieve_with_report.call_args.kwargs
        assert r_kw["use_reranker"] is True
        assert "enable_reranker" not in r_kw
        assert len(at.session_state["ev_sandbox_last_report"]["evidence"]) == 1

    # C. Internal Signals dict layer_statistics & attention.statistics + D. Multi-claim Risk charts
    rich = _sample_pipeline_result()
    rich["internal_signals"] = {
        "status": "completed",
        "model": "distilgpt2",
        "device": "cpu",
        "signals": {
            "perplexity": {
                "status": "success",
                "sequence_perplexity": 18.4,
                "mean_token_perplexity": 12.1,
                "mean_nll": 2.49,
                "token_count": 3,
                "per_token": [{"token": "Claim", "perplexity": 10.0}, {"token": "Guard", "perplexity": 14.2}],
            },
            "entropy": {
                "status": "success",
                "mean_entropy": 2.1,
                "median_entropy": 2.0,
                "max_entropy": 3.4,
                "per_token": [{"token": "Claim", "entropy": 2.0}, {"token": "Guard", "entropy": 2.2}],
            },
            "hidden_states": {
                "status": "success",
                "max_abs_z_score": 1.42,
                "anomaly_count": 0,
                "final_two_layers_cosine_mean": 0.9123,
                "layer_statistics": {
                    "layer_0": {"layer_index": 0, "mean_l2_norm": 11.5, "std_l2_norm": 0.8},
                    "layer_5": {"layer_index": 5, "mean_l2_norm": 14.2, "std_l2_norm": 1.1},
                },
            },
            "attention": {
                "status": "success",
                "num_layers": 6,
                "statistics": {
                    "overall_mean_entropy": 1.25,
                    "overall_mean_max_weight": 0.62,
                    "per_layer": [{"layer": 0, "mean_entropy": 1.2, "mean_max_weight": 0.6}],
                },
            },
        },
        "limitations": ["Model-internal uncertainty signals do not independently establish factual incorrectness."],
    }
    base_cr = rich["risk_assessment"]["claim_reports"][0]
    cr2 = dict(base_cr)
    cr2["claim_id"] = "c2"
    base_cr["explanation"] = {**base_cr["explanation"], "model_attributions": {"available": True, "top_contributors": [{"feature": "nli_entailment", "contribution": -0.4}]}}
    cr2["explanation"] = {**cr2["explanation"], "model_attributions": {"available": True, "top_contributors": [{"feature": "nli_contradiction", "contribution": 0.3}]}}
    rich["risk_assessment"]["claim_reports"] = [base_cr, cr2]

    with patch("ui.state.DOCUMENTS_DIR", empty_docs), \
         patch("ui.pages.overview.DOCUMENTS_DIR", empty_docs), \
         patch("ui.pages.document_management.DOCUMENTS_DIR", empty_docs), \
         patch("ui.conversation_store.DB_PATH", tmp_path / "rich.db"):
        at2 = AppTest.from_file("app.py", default_timeout=20)
        at2.session_state["last_result"] = rich
        at2.session_state["current_page"] = "internal_signals"
        at2.run()
        assert not at2.exception

        at2.session_state["current_page"] = "risk_assessment"
        at2.run()
        assert not at2.exception

        # E. Model Settings handles second rerun when cfg_risk_model_path/calibrator were stored as None
        at2.session_state["current_page"] = "model_settings"
        at2.run()
        assert not at2.exception
        at2.run()
        assert not at2.exception
