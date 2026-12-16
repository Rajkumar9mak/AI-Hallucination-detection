"""Unit tests for claim extraction and verification verdict mapping."""

import pytest
from config.settings import Verdict
from verification.claim_extractor import _parse_numbered_claims, _fallback_extraction
from verification.verdict_mapper import map_nli_to_verdict, create_claim_verdict


def test_parse_numbered_claims():
    raw_llm_output = (
        "1. Guido van Rossum created Python in 1991.\n"
        "2. Python is dynamically typed.\n"
        "3. It supports object-oriented programming.\n"
    )
    source_ans = "Guido van Rossum created Python in 1991. Python is dynamically typed and supports OOP."
    claims = _parse_numbered_claims(raw_llm_output, source_ans)
    assert len(claims) == 3
    assert claims[0]["claim_id"] == "claim_001"
    assert claims[0]["claim_text"] == "Guido van Rossum created Python in 1991."
    assert claims[1]["claim_id"] == "claim_002"
    assert claims[2]["claim_id"] == "claim_003"


def test_fallback_claim_extraction():
    ans = "Paris is the capital of France. It has a population of over two million people."
    claims = _fallback_extraction(ans)
    assert len(claims) >= 2
    assert "Paris is the capital of France." in [c["claim_text"] for c in claims]


def test_map_nli_to_verdict():
    # Entailment above threshold -> Supported
    assert map_nli_to_verdict("entailment", entailment_score=0.85, entailment_threshold=0.7) == Verdict.SUPPORTED

    # Entailment below threshold -> Insufficient Evidence
    assert map_nli_to_verdict("entailment", entailment_score=0.60, entailment_threshold=0.7) == Verdict.INSUFFICIENT

    # Contradiction above threshold -> Contradicted
    assert map_nli_to_verdict("contradiction", contradiction_score=0.90, contradiction_threshold=0.7) == Verdict.CONTRADICTED

    # Contradiction below threshold -> Insufficient Evidence
    assert map_nli_to_verdict("contradiction", contradiction_score=0.55, contradiction_threshold=0.7) == Verdict.INSUFFICIENT

    # Neutral -> Insufficient Evidence (CRITICAL: never treat neutral as false/contradicted)
    assert map_nli_to_verdict("neutral") == Verdict.INSUFFICIENT


def test_create_claim_verdict():
    claim_data = {
        "claim_id": "claim_001",
        "claim_text": "Python was created in 1991.",
        "source_answer": "Python was created in 1991.",
    }
    nli_result = {
        "aggregate_label": "entailment",
        "entailment_score": 0.95,
        "contradiction_score": 0.02,
        "per_evidence_results": [
            {
                "evidence_chunk_id": "chk_1",
                "source_name": "python_history.pdf",
                "page_number": 1,
                "evidence_text": "Python was released in 1991 by Guido van Rossum.",
                "label": "entailment",
                "scores": {"entailment": 0.95, "contradiction": 0.02, "neutral": 0.03},
            }
        ],
    }

    result = create_claim_verdict(claim_data, nli_result, entailment_threshold=0.7)
    assert result["verdict"] == Verdict.SUPPORTED
    assert result["confidence"] == 0.95
    assert len(result["evidence"]) == 1
    assert result["evidence"][0]["source_name"] == "python_history.pdf"


def test_claim_span_preservation():
    from verification.claim_extractor import extract_claims

    answer = "Python was created in 1991. It supports dynamic typing."
    res = extract_claims(answer, method="rule_based")
    assert len(res["claims"]) == 2
    for c in res["claims"]:
        assert isinstance(c["span_start"], int)
        assert isinstance(c["span_end"], int)
        assert c["span_start"] < c["span_end"]
        assert c["matched_text"] == answer[c["span_start"]:c["span_end"]]


def test_verifier_failure_marks_unverified_never_supported(monkeypatch):
    from verification import nli_verifier
    from verification.verdict_mapper import verify_all_claims

    nli_verifier.reset_nli_cache()
    # Force CrossEncoder import/load failure via unresolvable model with allow_fallback=False
    claims = [{"claim_id": "c1", "claim_text": "Python was created in 1991."}]
    evidence = [{"chunk_id": "chk_1", "source_name": "doc.txt", "page_number": 1, "text": "Python was created in 1991."}]

    # Simulate failure even if sentence_transformers were installed
    monkeypatch.setattr(
        nli_verifier,
        "_get_nli_model",
        lambda model_name="cross-encoder/nli-deberta-v3-base", device="cpu", allow_fallback=False: (
            None, "nli_load_error", False, "RuntimeError: simulated model load failure"
        ),
    )

    res = verify_all_claims(claims=claims, evidence_chunks=evidence, allow_fallback=False)
    assert res["verification_status"] == "error"
    assert res["verifier_used"] == "nli_load_error"
    assert res["verdicts"][0]["verdict"] == Verdict.INSUFFICIENT
    assert res["verdicts"][0]["verdict"] != Verdict.SUPPORTED
    assert res["verdicts"][0]["unverified"] is True
    assert "simulated model load failure" in res["verdicts"][0]["error"]
    assert res["overall_assessment"]["label"] == "Verification Incomplete (Error)"


def test_verifier_inference_exception_marks_error(monkeypatch):
    from verification import nli_verifier
    from verification.verdict_mapper import verify_all_claims

    class _ExplodingModel:
        def predict(self, pairs):
            raise RuntimeError("CUDA OOM")

    monkeypatch.setattr(
        nli_verifier,
        "_get_nli_model",
        lambda model_name="cross-encoder/nli-deberta-v3-base", device="cpu", allow_fallback=False: (
            _ExplodingModel(), "mock-nli", False, None
        ),
    )

    res = verify_all_claims(
        claims=[{"claim_id": "c1", "claim_text": "Test claim."}],
        evidence_chunks=[{"chunk_id": "chk_1", "source_name": "doc.txt", "page_number": 1, "text": "Test claim."}],
    )
    assert res["verification_status"] == "error"
    assert res["verdicts"][0]["unverified"] is True
    assert res["verdicts"][0]["verdict"] == Verdict.INSUFFICIENT
    assert "CUDA OOM" in res["verdicts"][0]["error"]


def test_explicit_fallback_does_not_masquerade_as_nli(monkeypatch):
    import sys
    import types
    from verification import nli_verifier
    from verification.verdict_mapper import verify_all_claims

    def _fail_load(*args, **kwargs):
        raise RuntimeError("NLI model download disabled in unit test")

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        types.SimpleNamespace(CrossEncoder=_fail_load),
    )
    nli_verifier.reset_nli_cache()
    res = verify_all_claims(
        claims=[{"claim_id": "c1", "claim_text": "Python was created in 1991."}],
        evidence_chunks=[{"chunk_id": "chk_1", "source_name": "doc.txt", "page_number": 1, "text": "Python was created in 1991."}],
        nli_model_name="cross-encoder/nli-deberta-v3-base",
        allow_fallback=True,
    )
    assert res["is_fallback"] is True
    assert res["verifier_requested"] == "cross-encoder/nli-deberta-v3-base"
    assert res["verifier_used"] == "heuristic-nli-fallback"
    assert res["verdicts"][0]["verifier"] == "heuristic-nli-fallback"
    assert res["verdicts"][0]["confidence"] is None


def test_overall_aggregation_rules():
    from verification.verdict_mapper import compute_overall_verification_status

    mixed_contra = [
        {"verdict": Verdict.SUPPORTED, "unverified": False, "is_fallback": False},
        {"verdict": Verdict.CONTRADICTED, "unverified": False, "is_fallback": False},
    ]
    assert compute_overall_verification_status(mixed_contra)["label"] == "Contains Contradicted Claims"

    mixed_insuf = [
        {"verdict": Verdict.SUPPORTED, "unverified": False, "is_fallback": False},
        {"verdict": Verdict.INSUFFICIENT, "unverified": False, "is_fallback": False},
    ]
    assert compute_overall_verification_status(mixed_insuf)["label"] == "Partially Supported (Mixed)"

    all_insuf = [
        {"verdict": Verdict.INSUFFICIENT, "unverified": False, "is_fallback": False},
    ]
    res_insuf = compute_overall_verification_status(all_insuf)
    assert res_insuf["label"] == "Insufficient Evidence"
    assert "does not mean false" in res_insuf["detail"].lower()

    all_supp_fb = [
        {"verdict": Verdict.SUPPORTED, "unverified": False, "is_fallback": True},
    ]
    assert "Heuristic Fallback" in compute_overall_verification_status(all_supp_fb)["label"]

    abstained = compute_overall_verification_status([], abstained=True)
    assert "Abstained" in abstained["label"]
