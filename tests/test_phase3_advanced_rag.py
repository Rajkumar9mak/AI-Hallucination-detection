"""Comprehensive Phase 3 tests: Advanced ingestion, structure-aware chunking,
query processing, hybrid RRF, reranking, retrieval confidence, and traceability."""

import sys
import types
from pathlib import Path
import numpy as np
import pytest

from config.settings import get_config
from ingestion.chunking import chunk_pages, chunk_text
from ingestion.loaders import (
    detect_headings_and_sections,
    load_csv,
    load_directory_with_report,
    load_document,
)
from pipeline import RAGPipeline
from retrieval.confidence import RetrievalConfidence, assess_retrieval_confidence
from retrieval.hybrid import reciprocal_rank_fusion
from retrieval.query_processor import process_query
from retrieval.reranker import rerank_chunks, reset_reranker_cache
from retrieval.search import RetrieverManager


def _write_two_page_pdf(pdf_path: Path) -> None:
    """Create a real 2-page PDF using pypdf for deterministic page-level tests."""
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    font_dict = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    font_ref = writer._add_object(font_dict)
    resources = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref}),
    })

    for page_idx, lines in enumerate([
        ["1. Overview", "ClaimGuard uses FAISS and BM25."],
        ["2. Verification", "Page two confirms NLI checks."],
    ], start=1):
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = resources
        stream = DecodedStreamObject()
        content = "\n".join(
            f"BT /F1 12 Tf 72 {720 - i * 24} Td ({ln}) Tj ET"
            for i, ln in enumerate(lines)
        )
        stream.set_data(content.encode("latin-1"))
        stream_ref = writer._add_object(stream)
        page[NameObject("/Contents")] = stream_ref

    with open(pdf_path, "wb") as f:
        writer.write(f)


def test_pdf_ingestion_real_page_level_traceability(tmp_path: Path):
    pdf_path = tmp_path / "sample_multi_page.pdf"
    _write_two_page_pdf(pdf_path)

    pages = load_document(pdf_path)
    assert len(pages) == 2
    assert [p["page_number"] for p in pages] == [1, 2]
    assert "FAISS" in pages[0]["text"]
    assert "NLI" in pages[1]["text"]
    assert pages[0]["section"] == "1. Overview"
    assert pages[1]["section"] == "2. Verification"
    for p in pages:
        assert p["source_name"] == "sample_multi_page.pdf"
        assert p["file_format"] == ".pdf"
        assert len(p["document_id"]) == 12
        assert len(p["content_hash"]) == 64


def test_docx_ingestion_headings_and_tables(tmp_path: Path):
    import docx

    docx_path = tmp_path / "spec.docx"
    doc = docx.Document()
    doc.add_heading("1. Architecture Overview", level=1)
    doc.add_paragraph("ClaimGuard uses hybrid retrieval over indexed documents.")
    tbl = doc.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Component"
    tbl.cell(0, 1).text = "Backend"
    tbl.cell(1, 0).text = "Dense"
    tbl.cell(1, 1).text = "FAISS"
    doc.save(docx_path)

    pages = load_document(docx_path)
    assert len(pages) == 1
    assert pages[0]["file_format"] == ".docx"
    assert pages[0]["section"] == "1. Architecture Overview"
    assert len(pages[0]["tables"]) == 1
    assert "Component" in pages[0]["tables"][0]["headers"]
    assert "FAISS" in pages[0]["text"]


def test_csv_ingestion_and_malformed_binary(tmp_path: Path):
    csv_path = tmp_path / "metrics.csv"
    rows = ["model,score,notes"]
    for i in range(30):
        rows.append(f"model_{i},{0.8 + i * 0.001:.3f},ok")
    csv_path.write_text("\n".join(rows), encoding="utf-8")

    pages = load_csv(csv_path, rows_per_section=25)
    assert len(pages) == 2
    assert pages[0]["section"] == "Rows 1-25"
    assert pages[1]["section"] == "Rows 26-30"
    assert "model | score | notes" in pages[1]["text"]
    assert pages[0]["tables"][0]["headers"] == ["model", "score", "notes"]

    bad_csv = tmp_path / "corrupt.csv"
    bad_csv.write_bytes(b"\x00\x01\x02binary_garbage")
    with pytest.raises(ValueError, match="binary"):
        load_document(bad_csv)


def test_heading_detection_and_structure_aware_chunk_boundaries():
    md_text = (
        "# Introduction\n\n"
        "Retrieval-Augmented Generation grounds language models with external sources. "
        "It helps minimize fabricated statements in knowledge-intensive tasks.\n\n"
        "## Empirical Results\n\n"
        "[Table]\n"
        "Method | Recall@5 | MRR\n"
        "BM25 | 0.72 | 0.65\n"
        "Dense | 0.79 | 0.71\n"
        "Hybrid | 0.86 | 0.78\n\n"
        "Hybrid fusion outperforms single backends cleanly on mixed benchmarks."
    )
    headings, first_sec = detect_headings_and_sections(md_text, is_markdown=True)
    assert first_sec == "Introduction"
    assert [h["title"] for h in headings] == ["Introduction", "Empirical Results"]

    # Chunk with small chunk_size so table must split across row boundaries cleanly
    chunks = chunk_text(
        md_text,
        chunk_size=140,
        chunk_overlap=20,
        source_name="report.md",
        page_number=1,
    )
    assert len(chunks) >= 2
    assert chunks[0]["section"] == "Introduction"
    assert any(c.get("section") == "Empirical Results" for c in chunks)

    table_chunks = [c for c in chunks if c["metadata"]["chunk_type"] == "table"]
    assert len(table_chunks) >= 1
    # Every split table chunk repeats header columns for interpretability
    for tc in table_chunks:
        assert "Method | Recall@5 | MRR" in tc["text"]


def test_duplicate_document_detection(tmp_path: Path):
    f1 = tmp_path / "alpha.txt"
    f2 = tmp_path / "beta_copy.txt"
    f3 = tmp_path / "gamma.txt"
    f1.write_text("Shared identical document content for hash test.", encoding="utf-8")
    f2.write_text("Shared identical document content for hash test.", encoding="utf-8")
    f3.write_text("Unique secondary document about neural retrieval.", encoding="utf-8")

    report = load_directory_with_report(tmp_path, deduplicate=True)
    assert len(report["duplicates"]) == 1
    assert report["duplicates"][0]["file"] == "beta_copy.txt"
    assert report["duplicates"][0]["duplicate_of"] == "alpha.txt"
    assert report["files_loaded"] == ["alpha.txt", "gamma.txt"]
    assert any("Duplicate document detected" in w for w in report["warnings"])


def test_query_processor_traceable_and_toggleable():
    res_on = process_query(
        "Could you please explain dense vs sparse info",
        enable_expansion=True,
        enable_rewriting=True,
    )
    assert res_on["original_query"] == "Could you please explain dense vs sparse info"
    assert res_on["rewriting_applied"] is True
    assert res_on["expansion_applied"] is True
    assert "versus" in res_on["effective_query"]
    assert "information" in res_on["effective_query"]

    res_off = process_query(
        "dense vs sparse info",
        enable_expansion=False,
        enable_rewriting=False,
    )
    assert res_off["effective_query"] == "dense vs sparse info"
    assert res_off["expansion_applied"] is False
    assert res_off["added_terms"] == []


def test_rrf_ranking_weights_and_score_preservation():
    bm25_res = [
        {"chunk_id": "c_bm25", "source_name": "a.txt", "page_number": 1, "text": "keyword exact hit", "score": 4.2},
        {"chunk_id": "c_shared", "source_name": "b.txt", "page_number": 2, "text": "shared chunk", "score": 2.1},
    ]
    dense_res = [
        {"chunk_id": "c_dense", "source_name": "c.txt", "page_number": 3, "text": "semantic hit", "score": 0.89},
        {"chunk_id": "c_shared", "source_name": "b.txt", "page_number": 2, "text": "shared chunk", "score": 0.77},
    ]

    fused_dense_heavy = reciprocal_rank_fusion(
        bm25_results=bm25_res,
        dense_results=dense_res,
        k_constant=60,
        top_k=3,
        dense_weight=0.9,
        bm25_weight=0.1,
    )
    assert fused_dense_heavy[0]["chunk_id"] == "c_dense"
    assert fused_dense_heavy[0]["dense_score"] == pytest.approx(0.89)
    assert "rrf_score" in fused_dense_heavy[0]["retrieval_scores"]


def test_reranker_batch_threshold_and_fallback(monkeypatch):
    reset_reranker_cache()
    chunks = [
        {"chunk_id": "c1", "source_name": "a.txt", "page_number": 1, "text": "Irrelevant note", "score": 0.9},
        {"chunk_id": "c2", "source_name": "a.txt", "page_number": 2, "text": "Exact answer on Python", "score": 0.5},
    ]

    class _MockCrossEncoder:
        def __init__(self, *args, **kwargs):
            pass

        def predict(self, pairs, batch_size=16):
            return [-2.4 if "Irrelevant" in p[1] else 4.1 for p in pairs]

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        types.SimpleNamespace(CrossEncoder=_MockCrossEncoder),
    )

    out = rerank_chunks(
        query="Python answer",
        chunks=chunks,
        model_name="mock/reranker",
        score_threshold=0.0,
        top_k=5,
    )
    assert out["applied"] is True
    assert len(out["chunks"]) == 1
    assert out["chunks"][0]["chunk_id"] == "c2"
    assert out["chunks"][0]["rerank_score"] == pytest.approx(4.1)
    assert out["filtered_below_threshold"] == 1

    # Fallback when CrossEncoder fails to load
    reset_reranker_cache()

    def _boom(*args, **kwargs):
        raise RuntimeError("reranker unavailable")

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        types.SimpleNamespace(CrossEncoder=_boom),
    )
    out_fb = rerank_chunks(query="Python answer", chunks=chunks, model_name="missing/reranker")
    assert out_fb["applied"] is False
    assert out_fb["reranker_used"] == "unavailable"
    assert [c["chunk_id"] for c in out_fb["chunks"]] == ["c1", "c2"]


def test_retrieval_confidence_relevant_weak_conflicting_missing_failed():
    q = "What is the system retrieval chunk size?"

    rel = assess_retrieval_confidence(
        query=q,
        chunks=[{
            "chunk_id": "c1",
            "document_id": "d1",
            "source_name": "guide.md",
            "page_number": 1,
            "section": "Configuration",
            "text": "The system retrieval chunk size defaults to 512 characters.",
            "dense_score": 0.72,
            "bm25_score": 3.5,
        }],
        retrieval_method="hybrid",
        dense_scores=[{"chunk_id": "c1", "score": 0.72}],
        bm25_scores=[{"chunk_id": "c1", "score": 3.5}],
    )
    assert rel["classification"] == RetrievalConfidence.RELEVANT
    assert rel["page_numbers"] == [1]
    assert rel["sections"] == ["Configuration"]

    weak = assess_retrieval_confidence(
        query="distributed consensus quorum protocol latency",
        chunks=[{
            "chunk_id": "c2",
            "source_name": "guide.md",
            "page_number": 2,
            "text": "System latency measurements are logged after requests finish.",
            "dense_score": 0.34,
        }],
        retrieval_method="dense",
        dense_scores=[{"chunk_id": "c2", "score": 0.34}],
    )
    assert weak["classification"] == RetrievalConfidence.WEAKLY_RELEVANT
    assert len(weak["missing_evidence_warnings"]) >= 1

    missing = assess_retrieval_confidence(
        query="quantum superconductivity critical field",
        chunks=[{
            "chunk_id": "c3",
            "source_name": "guide.md",
            "page_number": 1,
            "text": "Cooking recipes use fresh basil and olive oil.",
            "dense_score": 0.11,
        }],
        retrieval_method="dense",
        dense_scores=[{"chunk_id": "c3", "score": 0.11}],
    )
    assert missing["classification"] == RetrievalConfidence.MISSING

    conflicting = assess_retrieval_confidence(
        query="What is the default chunk size?",
        chunks=[
            {
                "chunk_id": "c4",
                "source_name": "doc_old.md",
                "page_number": 1,
                "text": "The default retrieval chunk size for indexing is 512 characters.",
                "dense_score": 0.7,
            },
            {
                "chunk_id": "c5",
                "source_name": "doc_new.md",
                "page_number": 4,
                "text": "The default retrieval chunk size for indexing is 1024 characters.",
                "dense_score": 0.68,
            },
        ],
        retrieval_method="hybrid",
        dense_scores=[{"chunk_id": "c4", "score": 0.7}, {"chunk_id": "c5", "score": 0.68}],
    )
    assert conflicting["classification"] == RetrievalConfidence.CONFLICTING
    assert len(conflicting["conflicts_detected"]) >= 1

    failed = assess_retrieval_confidence(
        query=q,
        chunks=[],
        retrieval_method="dense",
        retrieval_error="RuntimeError: FAISS index corrupted",
    )
    assert failed["classification"] == RetrievalConfidence.FAILED


def test_retriever_modes_fallbacks_and_pipeline_traceability(tmp_path: Path, monkeypatch):
    doc_dir = tmp_path / "docs"
    doc_dir.mkdir()
    (doc_dir / "manual.md").write_text(
        "# Retrieval Architecture\n\n"
        "Hybrid search combines BM25 lexical scoring and FAISS dense search using RRF.\n\n"
        "## Reranking\n\n"
        "Optional cross-encoder reranking refines the candidate ranking on CPU.",
        encoding="utf-8",
    )

    pipeline = RAGPipeline()
    ingest_res = pipeline.ingest_documents(doc_dir, chunk_size=220, chunk_overlap=25)
    assert ingest_res["status"] == "success"

    rm = pipeline._retriever
    assert rm is not None

    for mode in ("bm25", "dense", "hybrid"):
        report = rm.retrieve_with_report("How does hybrid search combine BM25 and FAISS?", method=mode, top_k=2)
        assert report["retrieval_method"] == mode
        assert len(report["retrieved_chunks"]) >= 1
        ch = report["retrieved_chunks"][0]
        assert ch["document_id"]
        assert ch["source_name"] == "manual.md"
        assert ch["chunk_id"]
        assert ch["page_number"] == 1
        assert ch["retrieval_method"] == mode
        assert "retrieval_scores" in ch
        assert ch["text"]

    # Hybrid fallback when BM25 index is absent
    rm_dense_only = RetrieverManager()
    rm_dense_only.faiss_store = rm.faiss_store
    fb_res = rm_dense_only.retrieve("hybrid search BM25 FAISS", method="hybrid", top_k=2)
    assert len(fb_res) >= 1

    # Mock NLI verifier so run_query completes cleanly without network
    from verification import nli_verifier

    class _MockNLI:
        def predict(self, pairs):
            return [[0.02, 0.94, 0.04] for _ in pairs]

    monkeypatch.setattr(
        nli_verifier,
        "_get_nli_model",
        lambda model_name="cross-encoder/nli-deberta-v3-base", device="cpu", allow_fallback=False: (
            _MockNLI(), "mock-nli", False, None
        ),
    )

    out = pipeline.run_query(
        query="How does hybrid search combine BM25 and FAISS?",
        retrieval_method="hybrid",
        top_k=2,
        enable_reranker=False,
    )
    assert out["retrieval"]["classification"] in (
        RetrievalConfidence.RELEVANT,
        RetrievalConfidence.WEAKLY_RELEVANT,
    )
    assert out["retrieval"]["source_documents"] == ["manual.md"]
    assert out["retrieval"]["page_numbers"] == [1]
    assert len(out["retrieval"]["rrf_scores"]) >= 1
    assert out["pipeline_config"]["rrf_k"] == 60
    assert out["pipeline_config"]["reranker_enabled"] is False
