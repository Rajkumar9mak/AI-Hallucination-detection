"""End-to-end integration test for the RAG pipeline."""

import pytest
from pathlib import Path
from pipeline import RAGPipeline
from config.settings import Verdict


def test_full_pipeline_flow(tmp_path: Path):
    # 1. Create a sample test document
    doc_path = tmp_path / "rag_survey.txt"
    doc_path.write_text(
        "Retrieval-Augmented Generation (RAG) is a technique that combines information retrieval "
        "with large language model text generation. It was introduced by Patrick Lewis and colleagues in 2020. "
        "Dense retrieval uses vector embeddings from models like Sentence Transformers, while BM25 is a lexical "
        "probabilistic ranking algorithm. Hybrid retrieval combines lexical and dense retrieval signals using "
        "Reciprocal Rank Fusion. Claim verification classifies claims into Supported, Contradicted, or Insufficient Evidence.",
        encoding="utf-8",
    )

    # 2. Ingest document
    pipeline = RAGPipeline()
    stats = pipeline.ingest_documents(
        source_path=doc_path,
        chunk_size=150,
        chunk_overlap=30,
    )
    assert stats["status"] == "success"
    assert stats["total_chunks"] > 0
    assert pipeline.is_ready

    # 3. Test retrieval across all three modes
    bm25_res = pipeline._retriever.retrieve("When was RAG introduced?", method="bm25", top_k=2)
    assert len(bm25_res) > 0
    assert "score" in bm25_res[0]

    dense_res = pipeline._retriever.retrieve("When was RAG introduced?", method="dense", top_k=2)
    assert len(dense_res) > 0
    assert "score" in dense_res[0]

    hybrid_res = pipeline._retriever.retrieve("When was RAG introduced?", method="hybrid", top_k=2)
    assert len(hybrid_res) > 0
    assert "score" in hybrid_res[0]

    # 4. Verify claim evaluation with simulated claim structure
    from verification.verdict_mapper import verify_all_claims

    test_claims = [
        {"claim_id": "c1", "claim_text": "RAG was introduced by Patrick Lewis in 2020."},
        {"claim_id": "c2", "claim_text": "RAG was invented by Albert Einstein in 1905."},
        {"claim_id": "c3", "claim_text": "Quantum computers operate at absolute zero."},
    ]

    verif_res = verify_all_claims(
        claims=test_claims,
        evidence_chunks=hybrid_res,
    )
    assert "verdicts" in verif_res
    assert len(verif_res["verdicts"]) == 3
    summary = verif_res["summary"]
    assert "grounding_rate" in summary
    assert "contradiction_rate" in summary
    assert "insufficient_rate" in summary

    # 5. Test correction on problematic claims
    from correction.correction_pipeline import correct_claims

    orig_answer = (
        "RAG was introduced in 2020. RAG was invented by Albert Einstein in 1905. "
        "Quantum computers operate at absolute zero."
    )
    corr_res = correct_claims(
        original_answer=orig_answer,
        verdicts=verif_res["verdicts"],
        evidence_chunks=hybrid_res,
        strategy="removal",
    )
    assert "corrected_answer" in corr_res
    assert corr_res["claims_corrected"] >= 1


def test_pipeline_run_query_metadata_and_final_verification_evidence(tmp_path: Path, monkeypatch):
    doc_dir = tmp_path / "docs"
    doc_dir.mkdir()
    (doc_dir / "facts.txt").write_text(
        "Python was created by Guido van Rossum in 1991. "
        "It supports object-oriented and functional programming.",
        encoding="utf-8",
    )
    index_dir = tmp_path / "idx"

    pipeline = RAGPipeline()
    stats = pipeline.load_or_ingest_documents(
        source_path=doc_dir,
        index_dir=index_dir,
        chunk_size=140,
        chunk_overlap=20,
    )
    assert stats["status"] == "success"
    assert stats["loaded_from_cache"] is False

    # Reloading with identical corpus + chunking reuses persisted index
    pipeline_cached = RAGPipeline()
    stats_cached = pipeline_cached.load_or_ingest_documents(
        source_path=doc_dir,
        index_dir=index_dir,
        chunk_size=140,
        chunk_overlap=20,
    )
    assert stats_cached["loaded_from_cache"] is True

    # Reloading with changed chunk_size invalidates cache and rebuilds
    pipeline_rebuilt = RAGPipeline()
    stats_rebuilt = pipeline_rebuilt.load_or_ingest_documents(
        source_path=doc_dir,
        index_dir=index_dir,
        chunk_size=220,
        chunk_overlap=20,
    )
    assert stats_rebuilt["loaded_from_cache"] is False

    # Mock NLI verifier so correction + final verification run with controlled verdicts
    from verification import nli_verifier

    class _ControlledNLI:
        def predict(self, pairs):
            out = []
            for premise, hypo in pairs:
                if "1991" in hypo and "1991" in premise:
                    out.append([0.02, 0.95, 0.03])
                elif "1985" in hypo:
                    out.append([0.92, 0.03, 0.05])
                else:
                    out.append([0.1, 0.2, 0.7])
            return out

    monkeypatch.setattr(
        nli_verifier,
        "_get_nli_model",
        lambda model_name="cross-encoder/nli-deberta-v3-base", device="cpu", allow_fallback=False: (
            _ControlledNLI(), "mock-nli-deberta", False, None
        ),
    )
    import generation.answer_generator as ag
    monkeypatch.setattr(
        ag,
        "generate_answer",
        lambda **kwargs: {
            "answer": "Python was created in 1991. Python was created in 1985.",
            "query": kwargs["query"],
            "evidence_chunks": kwargs["evidence_chunks"],
            "model": kwargs["model_name"],
            "model_requested": kwargs["model_name"],
            "model_used": kwargs["model_name"],
            "is_fallback": False,
            "generation_error": None,
            "latency_ms": 1.0,
            "token_count": None,
            "prompt": "",
        },
    )

    res = pipeline_rebuilt.run_query(
        query="When was Python created?",
        retrieval_method="hybrid",
        top_k=1,
        correction_strategy="hybrid",
        run_correction=True,
        llm_model="gemini-1.5-flash",
    )

    cfg = res["pipeline_config"]
    assert cfg["chunk_size"] == 220
    assert cfg["chunk_overlap"] == 20
    assert cfg["llm_model_requested"] == "gemini-1.5-flash"
    assert cfg["nli_model"] == "mock-nli-deberta"
    assert res["correction"] is not None
    assert res["final_verification"] is not None
    assert "evidence_used" in res["final_verification"]
    # Complete evidence pool includes both initial and re-retrieved chunks
    assert len(res["final_verification"]["evidence_used"]) >= len(res["retrieval"]["evidence"])
    assert res["correction_comparison"]["outcome"] == "improved"
    assert res["correction_comparison"]["final_grounding_rate"] > res["correction_comparison"]["initial_grounding_rate"]


def test_pipeline_error_ingestion_surfaces_errors(tmp_path: Path):
    doc_dir = tmp_path / "bad_docs"
    doc_dir.mkdir()
    (doc_dir / "broken.pdf").write_bytes(b"corrupted bytes")

    pipeline = RAGPipeline()
    stats = pipeline.ingest_documents(doc_dir)
    assert stats["status"] == "error"
    assert len(stats["file_errors"]) == 1
    assert stats["file_errors"][0]["file"] == "broken.pdf"
    assert pipeline.is_ready is False


def test_pipeline_final_verification_runs_for_abstention_and_regeneration(tmp_path: Path, monkeypatch):
    doc_dir = tmp_path / "docs"
    doc_dir.mkdir()
    (doc_dir / "facts.txt").write_text(
        "Python was created by Guido van Rossum in 1991.",
        encoding="utf-8",
    )
    pipeline = RAGPipeline()
    pipeline.ingest_documents(doc_dir, chunk_size=200, chunk_overlap=20)

    from verification import nli_verifier
    import generation.answer_generator as ag

    class _ControlledNLI:
        def predict(self, pairs):
            out = []
            for premise, hypo in pairs:
                if "1991" in hypo and "1991" in premise:
                    out.append([0.02, 0.95, 0.03])
                else:
                    out.append([0.1, 0.2, 0.7])
            return out

    monkeypatch.setattr(
        nli_verifier,
        "_get_nli_model",
        lambda model_name="cross-encoder/nli-deberta-v3-base", device="cpu", allow_fallback=False: (
            _ControlledNLI(), "mock-nli-deberta", False, None
        ),
    )
    monkeypatch.setattr(
        ag,
        "generate_answer",
        lambda **kwargs: {
            "answer": "Python was created in 1991. Python also powers Mars rovers.",
            "query": kwargs["query"],
            "evidence_chunks": kwargs["evidence_chunks"],
            "model": "extractive-evidence-synthesizer",
            "model_requested": "extractive-evidence-synthesizer",
            "model_used": "extractive-evidence-synthesizer",
            "is_fallback": False,
            "generation_error": None,
            "latency_ms": 1.0,
            "token_count": None,
            "prompt": "",
        },
    )

    res_abs = pipeline.run_query(
        query="Tell me about Python",
        correction_strategy="abstention",
        run_correction=True,
    )
    assert res_abs["correction"]["abstained"] is True
    assert res_abs["final_verification"] is not None
    # Factual body still contains the unsupported claim, so outcome must be unchanged (not falsely improved!)
    assert res_abs["correction_comparison"]["outcome"] == "unchanged"

    res_regen = pipeline.run_query(
        query="Tell me about Python",
        correction_strategy="regeneration",
        run_correction=True,
    )
    assert res_regen["final_verification"] is not None
    assert "evidence_used" in res_regen["final_verification"]
