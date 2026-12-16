"""Comprehensive Phase 4 tests: Atomic claim extraction, batched NLI,
numerical/date/entity consistency, intra-response semantic consistency,
evidence-to-claim matching, Gemini secondary verifier, and 5-level aggregation."""

import sys
import types
import pytest

from config.settings import Verdict
from generation import gemini_client
from verification import nli_verifier
from verification.claim_extractor import extract_claims, _fallback_extraction
from verification.evidence_matcher import match_evidence_to_claims
from verification.factual_consistency import analyze_factual_consistency
from verification.llm_verifier import _parse_llm_verdict, verify_claim_with_llm
from verification.semantic_consistency import analyze_semantic_consistency
from verification.verdict_mapper import verify_all_claims


def _install_mock_nli(monkeypatch, predict_fn, call_counter=None):
    class _MockNLI:
        def predict(self, pairs, batch_size=16):
            if call_counter is not None:
                call_counter.append({"num_pairs": len(pairs), "batch_size": batch_size})
            return predict_fn(pairs)

    nli_verifier.reset_nli_cache()
    monkeypatch.setattr(
        nli_verifier,
        "_get_nli_model",
        lambda model_name="cross-encoder/nli-deberta-v3-base", device="cpu", allow_fallback=False: (
            _MockNLI(), "mock-nli-deberta", False, None
        ),
    )


def test_multi_claim_sentence_extraction_and_spans():
    answer = (
        "Python was released in 1991 because Guido van Rossum designed it cleanly, "
        "and FAISS uses 384-dimensional vectors while BM25 ranks lexical terms."
    )
    res = extract_claims(answer, method="rule_based")
    claims = res["claims"]
    assert len(claims) >= 2
    for c in claims:
        assert isinstance(c["span_start"], int)
        assert isinstance(c["span_end"], int)
        assert c["span_start"] < c["span_end"]
        assert c["matched_text"] == answer[c["span_start"]:c["span_end"]]
        assert isinstance(c["claim_types"], list) and len(c["claim_types"]) >= 1


def test_numerical_date_and_unit_consistency_normalization():
    ev = [{
        "chunk_id": "chk_1",
        "source_name": "report.pdf",
        "page_number": 3,
        "text": (
            "The city population reached 1,500,000 residents on 2021-01-05. "
            "The test track measured 1500 meters with an accuracy of 92%."
        ),
    }]

    # Formatting / unit equivalence should be CONSISTENT (never false contradiction)
    ok = analyze_factual_consistency(
        "The city population reached 1.5 million residents on January 5, 2021 over a 1.5 km track at 92 percent accuracy.",
        ev,
    )
    assert ok["status"] == "consistent"
    assert all(c["status"] == "consistent" for c in ok["numerical_checks"])

    # True numerical, percentage, and date contradictions must be caught
    bad_num = analyze_factual_consistency(
        "The test track accuracy reached 40% in 2021.",
        ev,
    )
    assert any(c["status"] == "contradicted" for c in bad_num["numerical_checks"])

    bad_date = analyze_factual_consistency(
        "The city population milestone occurred on May 12, 2021.",
        ev,
    )
    assert any(c["status"] == "contradicted" for c in bad_date["numerical_checks"])


def test_entity_consistency_normalization_and_mismatch():
    ev = [{
        "chunk_id": "chk_e1",
        "source_name": "geo.txt",
        "page_number": 1,
        "text": "Canberra is the capital city of Australia, located south of the U.S. embassy district.",
    }]

    # Punctuation difference U.S. vs US is consistent
    norm_ok = analyze_factual_consistency("The US embassy operates near Canberra in Australia.", ev)
    assert norm_ok["status"] == "consistent"

    # Competing entity on identical predicate ('capital ... Australia') is contradicted
    mismatch = analyze_factual_consistency("Sydney is the capital city of Australia.", ev)
    assert mismatch["status"] == "contradicted"
    assert any(c["status"] == "contradicted" and c["claim_entity"] == "Sydney" for c in mismatch["entity_checks"])


def test_semantic_consistency_conflicts_vs_different_periods():
    # Genuine contradiction on same topic/period
    conflicting = [
        {"claim_id": "c1", "claim_text": "Python was created in 1991."},
        {"claim_id": "c2", "claim_text": "Python was created in 1985."},
    ]
    rep_bad = analyze_semantic_consistency(conflicting)
    assert rep_bad["is_consistent"] is False
    assert rep_bad["conflicts"][0]["conflict_type"] == "conflicting_dates"

    # Numeric conflict without differing time scope
    num_conflict = [
        {"claim_id": "c1", "claim_text": "Default chunk size for indexing is 512 characters."},
        {"claim_id": "c2", "claim_text": "Default chunk size for indexing is 1024 characters."},
    ]
    rep_num = analyze_semantic_consistency(num_conflict)
    assert rep_num["is_consistent"] is False
    assert rep_num["conflicts"][0]["conflict_type"] == "conflicting_numerical_values"

    # Distinct time periods on non-origin metric must NOT falsely flag contradiction
    distinct_periods = [
        {"claim_id": "c1", "claim_text": "The company workforce in 2020 was 120 engineers."},
        {"claim_id": "c2", "claim_text": "The company workforce in 2024 was 260 engineers."},
    ]
    rep_ok = analyze_semantic_consistency(distinct_periods)
    assert rep_ok["is_consistent"] is True


def test_evidence_matcher_excludes_unrelated_passages():
    claims = [
        {"claim_id": "c1", "claim_text": "BM25 scores lexical term frequencies cleanly."},
        {"claim_id": "c2", "claim_text": "Cooking pasta requires salted boiling water."},
    ]
    evidence = [
        {"chunk_id": "e1", "source_name": "ir.txt", "page_number": 1, "text": "BM25 is a lexical algorithm that scores term frequencies.", "dense_score": 0.8},
        {"chunk_id": "e2", "source_name": "other.txt", "page_number": 2, "text": "Astronomy telescopes observe distant galaxies.", "dense_score": 0.1},
    ]
    matched = match_evidence_to_claims(claims, evidence, allow_targeted_retrieval=False)
    assert len(matched[0]["matched_evidence"]) == 1
    assert matched[0]["matched_evidence"][0]["chunk_id"] == "e1"
    assert matched[0]["evidence_coverage"] > 0.4
    assert matched[1]["matched_evidence"] == []
    assert matched[1]["evidence_coverage"] == 0.0


def test_five_level_verdicts_and_batched_inference(monkeypatch):
    call_counter = []

    def _predict(pairs):
        out = []
        for premise, hypo in pairs:
            if "Mars" in hypo or "unfounded" in hypo or "5000" in hypo or "probably" in hypo:
                out.append([0.05, 0.15, 0.80])  # neutral
            elif "wrong year" in hypo or "1985" in hypo or "Sydney" in hypo:
                out.append([0.92, 0.03, 0.05])  # contradiction
            elif "40%" in hypo:
                # High entailment from loose NLI but deterministic numeric check catches conflict -> Partially Supported
                out.append([0.05, 0.85, 0.10])
            else:
                out.append([0.02, 0.94, 0.04])  # entailment
        return out

    _install_mock_nli(monkeypatch, _predict, call_counter=call_counter)

    claims = [
        {"claim_id": "c1", "claim_text": "Python was created in 1991.", "span_start": 0, "span_end": 27, "matched_text": "Python was created in 1991."},
        {"claim_id": "c2", "claim_text": "Python was created in 1985.", "span_start": 28, "span_end": 55, "matched_text": "Python was created in 1985."},
        {"claim_id": "c3", "claim_text": "Test benchmark accuracy was 40% in 2021.", "span_start": 56, "span_end": 96, "matched_text": "Test benchmark accuracy was 40% in 2021."},
        {"claim_id": "c4", "claim_text": "Python benchmarks achieved 5000 ops/sec on ARM.", "span_start": 97, "span_end": 144, "matched_text": "Python benchmarks achieved 5000 ops/sec on ARM."},
        {"claim_id": "c5", "claim_text": "Python is probably the best programming language ever made.", "span_start": 145, "span_end": 204, "matched_text": "Python is probably the best programming language ever made."},
    ]
    evidence = [{
        "chunk_id": "chk_1",
        "source_name": "python.pdf",
        "page_number": 2,
        "section": "History",
        "text": "Python was created in 1991. Test benchmark accuracy was 92% in 2021.",
    }]

    res = verify_all_claims(
        claims=claims,
        evidence_chunks=evidence,
        batch_size=8,
        enable_five_level=True,
    )

    # Single batched model.predict call across all claim-evidence pairs (not 5 calls)
    assert len(call_counter) == 1
    assert call_counter[0]["batch_size"] == 8

    verdicts = {v["claim_id"]: v for v in res["verdicts"]}
    assert verdicts["c1"]["verdict"] == Verdict.SUPPORTED
    assert verdicts["c2"]["verdict"] == Verdict.CONTRADICTED
    assert verdicts["c3"]["verdict"] == Verdict.PARTIALLY_SUPPORTED
    assert verdicts["c4"]["verdict"] == Verdict.INSUFFICIENT
    assert verdicts["c5"]["verdict"] == Verdict.NOT_VERIFIABLE

    # Verify structured Phase 4 fields and distinct confidences
    v1 = verdicts["c1"]
    assert v1["nli_scores"] == {"entailment": 0.94, "contradiction": 0.02, "neutral": 0.04}
    assert v1["model_confidence"] == pytest.approx(0.94)
    assert len(v1["supporting_evidence"]) == 1
    assert v1["verification_status"] == "completed"
    assert v1["explanation"]


def test_conflicting_evidence_yields_partially_supported(monkeypatch):
    def _predict(pairs):
        out = []
        for premise, hypo in pairs:
            if "1991" in premise:
                out.append([0.02, 0.93, 0.05])
            else:
                out.append([0.90, 0.05, 0.05])
        return out

    _install_mock_nli(monkeypatch, _predict)

    claims = [{"claim_id": "c1", "claim_text": "Python was released in 1991."}]
    conflicting_ev = [
        {"chunk_id": "e1", "source_name": "doc_a.txt", "page_number": 1, "text": "Python was released in 1991."},
        {"chunk_id": "e2", "source_name": "doc_b.txt", "page_number": 4, "text": "Python was released in 1989."},
    ]
    res = verify_all_claims(claims=claims, evidence_chunks=conflicting_ev, enable_five_level=True)
    v = res["verdicts"][0]
    assert v["verdict"] == Verdict.PARTIALLY_SUPPORTED
    assert len(v["supporting_evidence"]) == 1
    assert len(v["contradicting_evidence"]) == 1


def test_missing_nli_and_inference_failure_never_supported(monkeypatch):
    nli_verifier.reset_nli_cache()
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        types.SimpleNamespace(CrossEncoder=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("No local model"))),
    )
    res_missing = verify_all_claims(
        claims=[{"claim_id": "c1", "claim_text": "Python was created in 1991."}],
        evidence_chunks=[{"chunk_id": "e1", "source_name": "a.txt", "page_number": 1, "text": "Python was created in 1991."}],
        allow_fallback=False,
    )
    assert res_missing["verification_status"] == "error"
    assert res_missing["verdicts"][0]["verdict"] != Verdict.SUPPORTED
    assert res_missing["verdicts"][0]["unverified"] is True
    assert res_missing["verdicts"][0]["nli_scores"] is None

    def _explode(pairs):
        raise RuntimeError("Inference timeout")

    _install_mock_nli(monkeypatch, _explode)
    res_fail = verify_all_claims(
        claims=[{"claim_id": "c1", "claim_text": "Python was created in 1991."}],
        evidence_chunks=[{"chunk_id": "e1", "source_name": "a.txt", "page_number": 1, "text": "Python was created in 1991."}],
    )
    assert res_fail["verification_status"] == "error"
    assert res_fail["verdicts"][0]["verdict"] != Verdict.SUPPORTED
    assert "Inference timeout" in res_fail["verdicts"][0]["error"]


def test_gemini_verifier_parsing_and_unavailable_graceful(monkeypatch):
    # JSON response parsing across all 5 verdicts
    lbl, reason, uncert = _parse_llm_verdict(
        '{"verdict": "PARTIALLY SUPPORTED", "reasoning": "Matches [1] on year.", "uncertainty": "Percentage unconfirmed."}'
    )
    assert lbl == Verdict.PARTIALLY_SUPPORTED
    assert "Matches [1]" in reason
    assert "Percentage" in uncert

    lbl2, _, _ = _parse_llm_verdict('{"verdict": "NOT VERIFIABLE", "reasoning": "Subjective", "uncertainty": "Opinion"}')
    assert lbl2 == Verdict.NOT_VERIFIABLE

    # Unavailable Gemini must not crash NLI verification
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    gem_unavail = verify_claim_with_llm(
        "Python was created in 1991.",
        [{"chunk_id": "e1", "source_name": "a.txt", "page_number": 1, "text": "Python was created in 1991."}],
        api_key=None,
    )
    assert gem_unavail["unverified"] is True
    assert gem_unavail["error_type"] == "missing_api_key"

    _install_mock_nli(monkeypatch, lambda pairs: [[0.02, 0.95, 0.03] for _ in pairs])
    combined = verify_all_claims(
        claims=[{"claim_id": "c1", "claim_text": "Python was created in 1991."}],
        evidence_chunks=[{"chunk_id": "e1", "source_name": "a.txt", "page_number": 1, "text": "Python was created in 1991."}],
        use_llm_verifier=True,
        enable_five_level=True,
    )
    assert combined["verdicts"][0]["verdict"] == Verdict.SUPPORTED
    assert combined["verdicts"][0]["gemini_verification"]["unverified"] is True
