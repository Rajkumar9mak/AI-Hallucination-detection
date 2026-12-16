"""Unit tests for FEVER and RAGTruth benchmark runners."""

from pathlib import Path
import sys
import types
import pytest
from evaluation.benchmark_runner import run_fever_benchmark, run_ragtruth_benchmark
from verification import nli_verifier


def _mock_missing_cross_encoder(monkeypatch):
    def _fail_load(*args, **kwargs):
        raise RuntimeError("NLI model download disabled in unit test")

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        types.SimpleNamespace(CrossEncoder=_fail_load),
    )


def test_fever_benchmark_missing_dataset(tmp_path: Path):
    res = run_fever_benchmark(dataset_path=tmp_path / "does_not_exist.jsonl")
    assert res["status"] == "missing_dataset"
    assert "not found" in res["error"].lower()


def test_fever_benchmark_fails_explicitly_without_nli_or_fallback(monkeypatch):
    monkeypatch.setattr(
        nli_verifier,
        "_get_nli_model",
        lambda model_name="cross-encoder/nli-deberta-v3-base", device="cpu", allow_fallback=False: (
            None, "nli_load_error", False, "ImportError: no sentence_transformers"
        ),
    )
    res = run_fever_benchmark(allow_fallback=False)
    assert res["status"] == "failed"
    assert "no sentence_transformers" in res["error"]
    assert res["verifier_used"] == "nli_load_error"


def test_fever_benchmark_explicit_fallback_records_metadata(monkeypatch):
    _mock_missing_cross_encoder(monkeypatch)
    nli_verifier.reset_nli_cache()
    res = run_fever_benchmark(allow_fallback=True)
    assert res["status"] == "completed"
    assert res["total_samples"] == 10
    assert res["is_fallback"] is True
    assert res["verifier_used"] == "heuristic-nli-fallback"
    assert res["verifier_requested"] == "cross-encoder/nli-deberta-v3-base"
    assert res["dataset_version"].startswith("sha256:")
    assert "thresholds" in res
    assert "retrieval_settings" in res
    assert "timestamp" in res
    assert "confusion_matrix" in res
    assert "macro_f1" in res
    assert len(res["sample_results"]) == 10


def test_ragtruth_benchmark_explicit_policies_and_distinct_rates(monkeypatch):
    _mock_missing_cross_encoder(monkeypatch)
    nli_verifier.reset_nli_cache()
    res = run_ragtruth_benchmark(
        allow_fallback=True,
        hallucination_rule="contradicted_only",
    )
    assert res["status"] == "completed"
    assert res["total_samples"] == 6
    assert res["hallucination_rule"] == "contradicted_only"
    assert "aggregation_justification" in res
    assert "aggregate_contradiction_rate" in res
    assert "aggregate_insufficient_rate" in res
    assert "policy_comparison" in res
    assert "contradicted_only" in res["policy_comparison"]
    assert "contradicted_or_insufficient" in res["policy_comparison"]
    assert res["is_fallback"] is True
    assert res["verifier_used"] == "heuristic-nli-fallback"
    assert res["total_claims_evaluated"] > 0
    assert len(res["sample_results"]) == 6

    with pytest.raises(ValueError):
        run_ragtruth_benchmark(hallucination_rule="invalid_policy")
