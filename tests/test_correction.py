"""Unit tests for hallucination correction pipeline."""

import pytest
from config.settings import Verdict
from correction.correction_pipeline import (
    identify_problematic_claims,
    correct_claims,
    merge_evidence_chunks,
    _apply_removal,
    _apply_abstention,
)


def test_identify_problematic_claims():
    verdicts = [
        {"claim_id": "c1", "verdict": Verdict.SUPPORTED},
        {"claim_id": "c2", "verdict": Verdict.CONTRADICTED},
        {"claim_id": "c3", "verdict": Verdict.INSUFFICIENT},
    ]
    prob = identify_problematic_claims(verdicts)
    assert len(prob) == 2
    assert prob[0]["claim_id"] == "c2"
    assert prob[1]["claim_id"] == "c3"


def test_apply_removal_strategy():
    answer = "Python was invented in 1991. Guido was born in Canada. Python is easy to learn."
    problematic = [
        {"claim_id": "c2", "claim_text": "Guido was born in Canada.", "verdict": Verdict.CONTRADICTED}
    ]
    corrected, actions = _apply_removal(answer, problematic)
    assert "Guido was born in Canada." not in corrected
    assert "Python was invented in 1991." in corrected
    assert len(actions) == 1
    assert actions[0]["action"] == "removed"


def test_apply_abstention_strategy():
    answer = "The moon orbit is 27 days. The core temperature is 50000 degrees."
    problematic = [
        {"claim_id": "c2", "claim_text": "The core temperature is 50000 degrees.", "verdict": Verdict.INSUFFICIENT}
    ]
    corrected, actions = _apply_abstention(answer, problematic)
    assert "Insufficient evidence to verify" in corrected
    assert len(actions) == 1
    assert actions[0]["action"] == "disclaimer_added"


def test_re_retrieval_propagates_evidence_and_preserves_supported():
    class _MockRetriever:
        def retrieve(self, query, method="hybrid", top_k=10, alpha=0.5):
            return [
                {
                    "chunk_id": "new_chunk_1",
                    "source_name": "extra.txt",
                    "page_number": 2,
                    "text": "The core temperature is around 5700 K.",
                }
            ]

    initial_evidence = [
        {
            "chunk_id": "init_chunk_1",
            "source_name": "moon.txt",
            "page_number": 1,
            "text": "The moon orbit is 27 days.",
        }
    ]
    answer = "The moon orbit is 27 days. The core temperature is 50000 degrees."
    verdicts = [
        {
            "claim_id": "c1",
            "claim_text": "The moon orbit is 27 days.",
            "span_start": 0,
            "span_end": 26,
            "matched_text": "The moon orbit is 27 days.",
            "verdict": Verdict.SUPPORTED,
        },
        {
            "claim_id": "c2",
            "claim_text": "The core temperature is 50000 degrees.",
            "span_start": 27,
            "span_end": 65,
            "matched_text": "The core temperature is 50000 degrees.",
            "verdict": Verdict.CONTRADICTED,
        },
    ]

    res = correct_claims(
        original_answer=answer,
        verdicts=verdicts,
        evidence_chunks=initial_evidence,
        retriever_manager=_MockRetriever(),
        strategy="hybrid",
    )

    ev_ids = [c["chunk_id"] for c in res["evidence_used"]]
    assert "init_chunk_1" in ev_ids
    assert "new_chunk_1" in ev_ids
    assert len(res["additional_evidence"]) == 1
    assert res["evidence_used"][0]["retrieved_via"] == "initial"
    assert res["evidence_used"][1]["retrieved_via"] == "re_retrieval"
    # Supported claim preserved intact; contradicted claim removed/targeted
    assert "The moon orbit is 27 days." in res["corrected_answer"]
    assert "The core temperature is 50000 degrees." not in res["corrected_answer"]


def test_merge_evidence_chunks_deduplicates():
    init = [{"chunk_id": "a", "text": "hello"}, {"chunk_id": "b", "text": "world"}]
    add = [{"chunk_id": "b", "text": "world"}, {"chunk_id": "c", "text": "new"}]
    merged = merge_evidence_chunks(init, add)
    assert [c["chunk_id"] for c in merged] == ["a", "b", "c"]
    assert merged[0]["retrieved_via"] == "initial"
    assert merged[2]["retrieved_via"] == "re_retrieval"
