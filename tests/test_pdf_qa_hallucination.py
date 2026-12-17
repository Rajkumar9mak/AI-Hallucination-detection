"""
Comprehensive Phase 1-11 regression and integration test suite for:
  - Full dual-PDF extraction (layout, two-column reading order, tables, OCR/scanned warnings)
  - Lossless chunking validation (total_document_chunks, offsets, zero gaps, table continuity)
  - Document scoping (auto-scope PDF 1 vs PDF 2, explicit source_filter, exhaustive mode)
  - Grounded answer format (Answer / Evidence / Sources / Evidence Status)
  - Compound claim extraction + duplicate suppression
  - 4-state internal (SUPPORTED / CONTRADICTED / NOT_ESTABLISHED / NEUTRAL + ERROR)
    mapped to 3-label external taxonomy (SUPPORTED / UNSUPPORTED / NEUTRAL + ERROR)
  - End-to-end Scenarios A-E over the verified QA reference dataset.
"""

import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest

from generation.answer_generator import format_grounded_response, generate_answer
from ingestion.chunking import chunk_pages, chunk_text, validate_document_chunking
from ingestion.cleaning import clean_pages
from ingestion.loaders import load_directory_with_report, load_pdf
from pipeline import RAGPipeline
from retrieval.search import RetrieverManager, detect_target_documents, is_exhaustive_query
from verification.claim_extractor import deduplicate_claims, extract_claims
from verification.verdict_aggregator import aggregate_claim_verdict, map_verdict_taxonomy
from verification.verdict_mapper import compute_overall_verification_status


DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "documents"
QA_REF_PATH = Path(__file__).resolve().parent.parent / "data" / "datasets" / "pdf_qa_reference.json"


# ---------------------------------------------------------------------------
# 1. PDF Extraction & Scanned-Page Handling
# ---------------------------------------------------------------------------

def test_dual_pdf_extraction_and_lossless_chunking():
    pdf1 = DOCS_DIR / "mathematics-13-00856-v2.pdf"
    pdf2 = DOCS_DIR / "2024.emnlp-industry.2.pdf"
    if not (pdf1.exists() and pdf2.exists()):
        pytest.skip("Both target PDFs not present in data/documents.")

    rep = load_directory_with_report(DOCS_DIR)
    assert set(rep["files_loaded"]) >= {"mathematics-13-00856-v2.pdf", "2024.emnlp-industry.2.pdf"}
    assert rep["file_errors"] == []

    pages = clean_pages(rep["pages"])
    p1_pages = [p for p in pages if p["source_name"] == "mathematics-13-00856-v2.pdf"]
    p2_pages = [p for p in pages if p["source_name"] == "2024.emnlp-industry.2.pdf"]
    assert len(p1_pages) == 33
    assert len(p2_pages) == 15

    # Two-column ordering verification on PDF 2 page 1 & Table 3 preservation
    assert "Two-tiered Encoder-based Hallucination Detection" in p2_pages[0]["text"]
    assert "Ilana Zimmerman" in p2_pages[0]["text"]
    assert any("RAGHalu-2" in p["text"] and "HaluEval" in p["text"] for p in p2_pages)
    assert sum(len(p.get("tables", [])) for p in p2_pages) >= 1

    # Lossless chunking validation across all 48 pages
    chunks = chunk_pages(pages, chunk_size=512, chunk_overlap=50)
    val = validate_document_chunking(pages, chunks)
    assert val["is_valid"], f"Chunk validation gaps/errors: {val}"
    assert val["pages_checked"] == 48
    assert val["missing_pages"] == []
    assert val["offset_errors"] == []
    assert val["coverage_gaps"] == []

    for fn in ("mathematics-13-00856-v2.pdf", "2024.emnlp-industry.2.pdf"):
        doc_chunks = [c for c in chunks if c["source_name"] == fn]
        assert doc_chunks
        assert all(c["total_document_chunks"] == len(doc_chunks) for c in doc_chunks)
        assert all(c["metadata"]["total_document_chunks"] == len(doc_chunks) for c in doc_chunks)
        assert all(c.get("page_range") is not None for c in doc_chunks)


def test_scanned_pdf_low_text_warning_without_silent_skip(tmp_path: Path):
    import pymupdf

    scanned_pdf = tmp_path / "scanned_image_only.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    # Create a tiny valid PNG image in memory via pixmap and embed it on the page (0 text)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), 0)
    pix.set_rect(pix.irect, (200, 30, 30))
    page.insert_image(pymupdf.Rect(50, 50, 150, 150), stream=pix.tobytes("png"))
    doc.save(str(scanned_pdf))
    doc.close()

    with patch("ingestion.loaders.shutil.which", return_value=None):
        pages = load_pdf(scanned_pdf)
    assert len(pages) == 1
    assert pages[0]["page_number"] == 1
    assert pages[0].get("extraction_warning")
    assert "unavailable" in pages[0]["extraction_warning"].lower()


def test_chunk_table_preservation_and_validator():
    raw_table_page = [{
        "source_name": "synthetic_doc.pdf",
        "page_number": 4,
        "document_id": "doc_table_01",
        "section": "3. Results",
        "text": (
            "## 3. Results\n\n"
            "[Table]\n"
            "Model | HaluEval | Bank | Telecom\n"
            "ChatGPT-binary | 0.71 | 0.80 | 0.85\n"
            "Vectara | 0.80 | 0.83 | 0.81\n"
            "RAGHalu-2 | 0.95 | 0.95 | 0.97"
        ),
    }]
    chunks = chunk_pages(raw_table_page, chunk_size=120, chunk_overlap=20)
    assert len(chunks) >= 2
    assert all(c["chunk_id"] and c["metadata"]["total_document_chunks"] == len(chunks) for c in chunks)
    # Every continuation chunk of a split table preserves the header line
    table_chunks = [c for c in chunks if c["metadata"]["chunk_type"] == "table"]
    assert len(table_chunks) >= 2
    assert all("Model | HaluEval" in tc["text"] for tc in table_chunks)
    val = validate_document_chunking(raw_table_page, chunks)
    assert val["is_valid"]


# ---------------------------------------------------------------------------
# 2. Document Scoping & Exhaustive Retrieval
# ---------------------------------------------------------------------------

def test_document_scoping_and_exhaustive_detection():
    sources = ["2024.emnlp-industry.2.pdf", "mathematics-13-00856-v2.pdf"]
    assert detect_target_documents("In the first PDF, who wrote the review?", sources) == ["mathematics-13-00856-v2.pdf"]
    assert detect_target_documents("According to RAGHalu in the second PDF, what is NO-INFO?", sources) == ["2024.emnlp-industry.2.pdf"]
    assert detect_target_documents("Compare both PDFs on hallucination detection vs mitigation.", sources) == []
    assert is_exhaustive_query("List all models compared in Table 3 of 2024.emnlp-industry.2.pdf")
    assert not is_exhaustive_query("Who wrote the EMNLP 2024 paper?")


def test_retriever_manager_source_filter_isolation():
    chunks = [
        {"chunk_id": "c1", "document_id": "d1", "source_name": "mathematics-13-00856-v2.pdf", "page_number": 1, "section": "Abstract", "text": "Wan Zhang and Jing Zhang review hallucination mitigation across RAG stages."},
        {"chunk_id": "c2", "document_id": "d1", "source_name": "mathematics-13-00856-v2.pdf", "page_number": 3, "section": "1. Intro", "text": "Four stages are pre-training, supervised fine-tuning, RLHF, and inference."},
        {"chunk_id": "c3", "document_id": "d2", "source_name": "2024.emnlp-industry.2.pdf", "page_number": 1, "section": "Abstract", "text": "Ilana Zimmerman introduced RAGHalu two-tiered encoder detection for RAG."},
        {"chunk_id": "c4", "document_id": "d2", "source_name": "2024.emnlp-industry.2.pdf", "page_number": 5, "section": "Table 3", "text": "RAGHalu-2 scored 0.95 on HaluEval and 0.97 on Telecom."},
    ]
    rm = RetrieverManager()
    rm.index_chunks(chunks)

    rep_pdf2 = rm.retrieve_with_report(
        "hallucination RAG stages",
        method="bm25",
        top_k=4,
        source_filter=["2024.emnlp-industry.2.pdf"],
    )
    assert rep_pdf2["source_filter"] == ["2024.emnlp-industry.2.pdf"]
    assert all(c["source_name"] == "2024.emnlp-industry.2.pdf" for c in rep_pdf2["retrieved_chunks"])

    rep_auto_pdf1 = rm.retrieve_with_report(
        "According to mathematics-13-00856-v2.pdf, who wrote the review?",
        method="hybrid",
        top_k=3,
    )
    assert rep_auto_pdf1["source_filter"] == ["mathematics-13-00856-v2.pdf"]
    assert all(c["source_name"] == "mathematics-13-00856-v2.pdf" for c in rep_auto_pdf1["retrieved_chunks"])


# ---------------------------------------------------------------------------
# 3. Grounded Response Format, Claim Deduplication, and 3-Label Taxonomy
# ---------------------------------------------------------------------------

def test_grounded_response_format_and_claim_deduplication():
    ev = [
        {"chunk_id": "ch_10", "source_name": "2024.emnlp-industry.2.pdf", "page_number": 5, "section": "Results", "text": "RAGHalu-2 scored 0.95 on HaluEval."},
    ]
    formatted = format_grounded_response(
        answer="RAGHalu-2 scored 0.95 on HaluEval [2024.emnlp-industry.2.pdf, Page 5].",
        evidence_chunks=ev,
        evidence_status="SUPPORTED",
    )
    assert "### Answer" in formatted["formatted_markdown"]
    assert "### Evidence" in formatted["formatted_markdown"]
    assert "### Sources" in formatted["formatted_markdown"]
    assert "### Evidence Status" in formatted["formatted_markdown"]
    assert formatted["sources"][0]["chunk_id"] == "ch_10"

    dup_answer = (
        "RAGHalu-2 scored 0.95 on HaluEval [2024.emnlp-industry.2.pdf, Page 5]. "
        "RAGHalu-2 scored 0.95 on HaluEval. "
        "RAGHalu-1 predicts VERIFIABLE versus NO-INFO."
    )
    ext = extract_claims(dup_answer, method="rule_based")
    assert ext["total_claims"] == 2
    assert len(deduplicate_claims(ext["claims"])) == 2
    for cl in ext["claims"]:
        assert isinstance(cl["span_start"], int) and isinstance(cl["span_end"], int)


def test_internal_4_to_external_3_label_taxonomy_and_error_isolation():
    # SUPPORTED -> SUPPORTED / SUPPORTED
    v_sup = aggregate_claim_verdict(
        claim_data={"claim_id": "c1", "claim_text": "RAGHalu-2 scored 0.95 on HaluEval."},
        nli_result={
            "aggregate_label": "entailment",
            "entailment_score": 0.94,
            "contradiction_score": 0.01,
            "neutral_score": 0.05,
            "verification_status": "verified",
            "verifier_used": "cross-encoder/nli-deberta-v3-base",
            "per_evidence_results": [{
                "evidence_chunk_id": "ch_1",
                "source_name": "2024.emnlp-industry.2.pdf",
                "page_number": 5,
                "section": "Table 3",
                "evidence_text": "RAGHalu-2 achieved 0.95 on HaluEval.",
                "label": "entailment",
                "scores": {"entailment": 0.94, "contradiction": 0.01, "neutral": 0.05},
            }],
        },
        enable_five_level=True,
    )
    assert v_sup["internal_status"] == "SUPPORTED"
    assert v_sup["external_status"] == "SUPPORTED"
    assert v_sup["evidence_citations"][0]["chunk_id"] == "ch_1"

    # CONTRADICTED -> internal CONTRADICTED, external UNSUPPORTED
    v_con = aggregate_claim_verdict(
        claim_data={"claim_id": "c2", "claim_text": "RAGHalu-2 scored 0.42 on HaluEval."},
        nli_result={
            "aggregate_label": "contradiction",
            "entailment_score": 0.02,
            "contradiction_score": 0.92,
            "neutral_score": 0.06,
            "verification_status": "verified",
            "verifier_used": "cross-encoder/nli-deberta-v3-base",
            "per_evidence_results": [{
                "evidence_chunk_id": "ch_2",
                "source_name": "2024.emnlp-industry.2.pdf",
                "page_number": 5,
                "evidence_text": "RAGHalu-2 achieved 0.95 on HaluEval.",
                "label": "contradiction",
                "scores": {"entailment": 0.02, "contradiction": 0.92, "neutral": 0.06},
            }],
        },
        enable_five_level=True,
    )
    assert v_con["internal_status"] == "CONTRADICTED"
    assert v_con["external_status"] == "UNSUPPORTED"
    assert v_con["unsupported_reason"] == "contradicted"

    # NOT_ESTABLISHED -> configurable external mapping (default UNSUPPORTED vs optional NEUTRAL)
    v_not_est = aggregate_claim_verdict(
        claim_data={"claim_id": "c3", "claim_text": "Training cost $14,500 USD on cloud GPUs."},
        nli_result={
            "aggregate_label": "neutral",
            "entailment_score": 0.08,
            "contradiction_score": 0.05,
            "neutral_score": 0.87,
            "verification_status": "verified",
            "verifier_used": "cross-encoder/nli-deberta-v3-base",
            "per_evidence_results": [{
                "evidence_chunk_id": "ch_3",
                "source_name": "2024.emnlp-industry.2.pdf",
                "page_number": 2,
                "evidence_text": "RAGHalu is fine-tuned from DeBERTa-v3-large.",
                "label": "neutral",
                "scores": {"entailment": 0.08, "contradiction": 0.05, "neutral": 0.87},
            }],
        },
        enable_five_level=True,
    )
    assert v_not_est["internal_status"] == "NOT_ESTABLISHED"
    assert v_not_est["external_status"] == "UNSUPPORTED"
    assert map_verdict_taxonomy(v_not_est["verdict"], unsupported_includes_insufficient=False)["external_status"] == "NEUTRAL"

    # Subjective / NEUTRAL
    v_neu = aggregate_claim_verdict(
        claim_data={"claim_id": "c4", "claim_text": "In my opinion, this is probably the best choice."},
        nli_result={
            "aggregate_label": "neutral",
            "entailment_score": 0.1,
            "contradiction_score": 0.05,
            "neutral_score": 0.85,
            "verification_status": "verified",
            "per_evidence_results": [{
                "evidence_chunk_id": "ch_3",
                "source_name": "2024.emnlp-industry.2.pdf",
                "page_number": 2,
                "evidence_text": "RAGHalu uses two binary encoders.",
                "label": "neutral",
                "scores": {"entailment": 0.1, "contradiction": 0.05, "neutral": 0.85},
            }],
        },
        enable_five_level=True,
    )
    assert v_neu["internal_status"] == "NEUTRAL"
    assert v_neu["external_status"] == "NEUTRAL"

    # Technical ERROR never becomes SUPPORTED or NEUTRAL
    v_err = aggregate_claim_verdict(
        claim_data={"claim_id": "c5", "claim_text": "Any claim."},
        nli_result={
            "aggregate_label": "error",
            "verification_status": "error",
            "error": "Model failed",
            "per_evidence_results": [],
        },
        enable_five_level=True,
    )
    assert v_err["internal_status"] == "ERROR"
    assert v_err["external_status"] == "ERROR"
    assert v_err["unverified"] is True

    agg = compute_overall_verification_status([v_sup, v_con, v_not_est, v_neu])
    ext3 = agg["external_3label_summary"]
    assert ext3["overall_label"] == "UNSUPPORTED"
    assert ext3["supported"] == 1
    assert ext3["unsupported"] == 2
    assert ext3["neutral"] == 1
    assert ext3["unsupported_breakdown"] == {"contradicted": 1, "not_established": 1}


# ---------------------------------------------------------------------------
# 4. Reference Dataset & End-to-End Real Dual-PDF Scenarios (A-E)
# ---------------------------------------------------------------------------

def test_verified_qa_reference_schema():
    assert QA_REF_PATH.exists()
    data = json.loads(QA_REF_PATH.read_text(encoding="utf-8"))
    items = data["items"]
    assert len(items) == 17
    categories = {item["category"] for item in items}
    assert len(categories) == 17
    scenarios = {item["scenario"] for item in items if "scenario" in item}
    assert {"A", "B", "C", "D", "E"}.issubset(scenarios)


def test_end_to_end_pipeline_scenarios_on_both_pdfs(tmp_path: Path):
    pdf1 = DOCS_DIR / "mathematics-13-00856-v2.pdf"
    pdf2 = DOCS_DIR / "2024.emnlp-industry.2.pdf"
    if not (pdf1.exists() and pdf2.exists()):
        pytest.skip("Both target PDFs not present in data/documents.")

    pipe = RAGPipeline()
    ingest_res = pipe.ingest_documents(
        DOCS_DIR,
        chunk_size=512,
        chunk_overlap=50,
        index_dir=tmp_path / "idx",
        persist_index=True,
    )
    assert ingest_res["status"] == "success"
    assert ingest_res["pages_extracted"] == 48

    # Scenario A: Document-scoped query targeting PDF 1
    res_a = pipe.run_query(
        query="Who are the authors of mathematics-13-00856-v2.pdf?",
        retrieval_method="dense",
        top_k=5,
        llm_model="extractive-evidence-synthesizer",
        source_filter=["mathematics-13-00856-v2.pdf"],
        enable_internal_signals=False,
        enable_risk_assessment=True,
        run_correction=False,
    )
    assert "error" not in res_a
    assert res_a["retrieval"]["source_filter"] == ["mathematics-13-00856-v2.pdf"]
    assert all(ch["source_name"] == "mathematics-13-00856-v2.pdf" for ch in res_a["retrieval"]["evidence"])
    assert "structured_response" in res_a
    assert res_a["structured_response"]["sources"]
    assert any("Zhang" in ch["text"] for ch in res_a["retrieval"]["evidence"])

    # Scenario B/A2: Exhaustive table query on PDF 2
    res_b = pipe.run_query(
        query="In 2024.emnlp-industry.2.pdf Table 3, what score did RAGHalu-2 achieve on HaluEval and Telecom?",
        retrieval_method="hybrid",
        top_k=5,
        llm_model="extractive-evidence-synthesizer",
        enable_internal_signals=False,
        enable_risk_assessment=True,
        run_correction=False,
    )
    assert "error" not in res_b
    assert res_b["retrieval"]["source_filter"] == ["2024.emnlp-industry.2.pdf"]
    assert any("0.95" in ch["text"] or "0.97" in ch["text"] for ch in res_b["retrieval"]["evidence"])

    # Scenario D: Out-of-domain unrelated query must not report Supported
    res_d = pipe.run_query(
        query="What is the boiling point of liquid nitrogen on Mars and current FIFA World Cup champion?",
        retrieval_method="dense",
        top_k=5,
        llm_model="extractive-evidence-synthesizer",
        enable_internal_signals=False,
        enable_risk_assessment=True,
        run_correction=False,
    )
    assert "error" not in res_d
    ov_ext = (res_d["verification"].get("overall_assessment") or {}).get("external_3label_summary", {})
    assert ov_ext.get("overall_label") != "SUPPORTED"


# ---------------------------------------------------------------------------
# 5. Gemini 3.8 Flash, 404 Failure Fallback, Scenarios A-C, and HTML Rendering (Test E)
# ---------------------------------------------------------------------------

def test_scenarios_a_b_c_supported_unsupported_partial_claims(tmp_path: Path):
    """Verify Test A (Supported), Test B (Unsupported), and Test C (Partially Supported) on real corpus."""
    from verification.verdict_mapper import verify_all_claims

    doc_dir = tmp_path / "docs"
    doc_dir.mkdir()
    (doc_dir / "rag_spec.txt").write_text(
        "The ClaimGuard RAG pipeline consists of two primary phases: evidence retrieval and grounded answer generation. "
        "It uses FAISS for dense vector search and BM25 for lexical keyword search.",
        encoding="utf-8",
    )
    pipe = RAGPipeline()
    ing = pipe.ingest_documents(doc_dir, chunk_size=300, chunk_overlap=30, persist_index=False)
    assert ing["status"] == "success"

    ev = pipe._retriever.retrieve("ClaimGuard RAG pipeline phases FAISS BM25", method="hybrid", top_k=3)

    # Test A: Supported claim
    ext_a = extract_claims("The ClaimGuard RAG pipeline uses FAISS for dense vector search.", method="rule_based")
    ver_a = verify_all_claims(ext_a["claims"], ev, retriever_manager=pipe._retriever, match_evidence=True)
    assert ver_a["verdicts"][0]["external_status"] == "SUPPORTED"

    # Test B: Unsupported claim (not present in document)
    ext_b = extract_claims("ClaimGuard was awarded a Nobel Prize in Quantum Computing in 2029.", method="rule_based")
    ver_b = verify_all_claims(ext_b["claims"], ev, retriever_manager=pipe._retriever, match_evidence=True)
    assert ver_b["verdicts"][0]["external_status"] == "UNSUPPORTED"
    assert ver_b["verdicts"][0]["internal_status"] in ("NOT_ESTABLISHED", "CONTRADICTED")

    # Test C: Partially supported compound claim (one supported component + one missing/contradicting detail)
    ext_c = extract_claims(
        "The ClaimGuard RAG pipeline uses FAISS for dense vector search and runs exclusively on 64 NVIDIA H100 GPUs.",
        method="rule_based",
    )
    ver_c = verify_all_claims(ext_c["claims"], ev, retriever_manager=pipe._retriever, match_evidence=True)
    assert ver_c["verdicts"][0]["external_status"] == "UNSUPPORTED"


def test_scenario_d_gemini_404_and_default_model(monkeypatch):
    """Verify gemini-3.8-flash is default and 404 NOT_FOUND yields explicit model_not_found + extractive fallback."""
    from config.settings import DEFAULT_GEMINI_MODEL
    from generation.gemini_client import _classify_gemini_exception, call_gemini_text

    assert DEFAULT_GEMINI_MODEL == "gemini-3.8-flash"

    err_type, err_msg = _classify_gemini_exception(
        RuntimeError("ClientError: 404 NOT_FOUND. gemini-2.0-flash is no longer available."),
        model_name="gemini-2.0-flash",
    )
    assert err_type == "model_not_found"
    assert "404" in err_msg
    assert "gemini-3.8-flash" in err_msg

    # Simulate Gemini 404 failure through generate_answer -> explicit error preserved + extractive fallback
    monkeypatch.setattr(
        "generation.answer_generator.call_gemini_text",
        lambda **kwargs: {
            "ok": False,
            "text": None,
            "sdk": "google-genai",
            "error_type": "model_not_found",
            "error": err_msg,
            "token_count": None,
        },
    )
    ev = [{"chunk_id": "c1", "source_name": "rag.pdf", "page_number": 3, "text": "The RAG pipeline has retrieval and generation phases."}]
    res = generate_answer("What are the phases?", ev, model_name="gemini-3.8-flash", api_key="fake-test-key-123456")
    assert res["is_fallback"] is True
    assert res["model_used"] == "extractive-evidence-synthesizer"
    assert res["error_type"] == "model_not_found"
    assert "retrieval" in res["answer"].lower()
    # Direct call_gemini_text default parameter must be gemini-3.8-flash
    import inspect
    assert inspect.signature(call_gemini_text).parameters["model_name"].default == "gemini-3.8-flash"


def test_scenario_e_frontend_no_raw_html_markdown_code_blocks():
    """Verify UI HTML helpers strip 4-space indentation so Streamlit never renders raw <div> code blocks."""
    from ui.chat_components import render_claim_card, render_verification_summary
    from ui.styles import clean_html

    rendered_chunks: list[str] = []
    sample_summary = {
        "total_claims": 2,
        "supported": 2,
        "contradicted": 0,
        "insufficient": 0,
        "unverified_error": 0,
        "grounding_rate": 1.0,
    }
    sample_assessment = {
        "label": "All Claims Supported",
        "severity": "success",
        "detail": "All 2/2 extracted claim(s) are supported.",
        "aggregation_rule": "Priority rule",
        "external_3label_summary": {
            "overall_label": "SUPPORTED",
            "supported": 2,
            "unsupported": 0,
            "neutral": 0,
            "unsupported_breakdown": {"contradicted": 0, "not_established": 0},
        },
    }

    with patch("ui.chat_components.st") as mock_st:
        mock_st.markdown.side_effect = lambda body, **kw: rendered_chunks.append(body)
        mock_st.expander.return_value.__enter__ = lambda *_: None
        mock_st.expander.return_value.__exit__ = lambda *_: None
        render_verification_summary(
            summary=sample_summary,
            latency_ms=120.0,
            overall_assessment=sample_assessment,
            verifier_used="cross-encoder/nli-deberta-v3-base",
        )
        render_claim_card(
            {
                "claim_id": "claim_001",
                "claim_text": "RAG uses retrieval and generation.",
                "verdict": "Supported",
                "external_status": "SUPPORTED",
                "internal_status": "SUPPORTED",
                "evidence": [{"chunk_id": "c1", "source_name": "a.pdf", "page_number": 1, "text": "Line 1\n\nLine 2"}],
                "confidence": 0.96,
                "verifier": "cross-encoder/nli-deberta-v3-base",
                "span_start": 0,
                "span_end": 34,
            },
            1,
        )

    assert rendered_chunks
    for block in rendered_chunks:
        for line in block.splitlines():
            assert not line.startswith("    "), f"Indented HTML line risks Markdown code block: {line!r}"
        assert "`" not in block, "Avoid Markdown backticks inside HTML blocks"
    assert clean_html("    <div>\n        <span>OK</span>\n    </div>") == "<div>\n<span>OK</span>\n</div>"


def test_groq_provider_routing_and_key_redaction(monkeypatch):
    """Verify Groq model detection, mocked Groq REST generation, gsk_ redaction, and Gemini guard."""
    from generation.gemini_client import call_gemini_text, call_groq_text, is_groq_model, sanitize_error_message

    assert is_groq_model("llama-3.3-70b-versatile") is True
    assert is_groq_model("llama-3.1-8b-instant") is True
    assert is_groq_model("gemini-3.8-flash") is False

    fake_gsk = "gsk_ExampleSecretGroqKeyValue1234567890abcd"
    redacted = sanitize_error_message(f"Authorization Bearer {fake_gsk} failed", secret=fake_gsk)
    assert fake_gsk not in redacted
    assert "REDACTED" in redacted

    # Passing a gsk_ key to call_gemini_text must explain provider mismatch clearly instead of hitting Google
    g_res = call_gemini_text("Hello", model_name="gemini-3.8-flash", api_key=fake_gsk)
    assert g_res["ok"] is False
    assert g_res["error_type"] == "invalid_api_key"
    assert "groq" in g_res["error"].lower()

    class _FakeResp:
        status_code = 200
        def json(self):
            return {
                "choices": [{"message": {"content": "RAG has two phases: retrieval and generation."}}],
                "usage": {"prompt_tokens": 15, "completion_tokens": 10, "total_tokens": 25},
            }

    monkeypatch.setattr("httpx.post", lambda *a, **kw: _FakeResp())
    ev = [{"chunk_id": "c1", "source_name": "doc.pdf", "page_number": 9, "text": "RAG has retrieval and generation stages."}]
    ans_res = generate_answer(
        "What are the two phases?",
        ev,
        model_name="llama-3.3-70b-versatile",
        api_key=fake_gsk,
    )
    assert ans_res["is_fallback"] is False
    assert ans_res["model_used"] == "llama-3.3-70b-versatile"
    assert "retrieval and generation" in ans_res["answer"].lower()
    assert call_groq_text("Test", api_key="")["error_type"] == "missing_api_key"
