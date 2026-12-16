"""
Comprehensive unit & integration test suite for Phase 6 — Multi-Signal Risk
Aggregation and Calibration.

Covers normalization, missingness tracking, leakage-free splitting, heuristic
risk boundaries, meta-classifiers (LR/RF/GB), save/load schema validation,
Platt & Isotonic calibration, single-class-safe evaluation metrics, explanations,
structured reports, and RAGPipeline integration preserving Phase 4 verdicts.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from config.settings import Verdict
from pipeline import RAGPipeline
from verification.risk import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    RiskCategory,
    RiskMetaClassifier,
    SignalNormalizer,
    aggregate_risk_features,
    build_answer_risk_report,
    build_risk_report,
    calculate_claim_risk,
    calculate_heuristic_risk,
    calibrate_risk_probability,
    evaluate_calibration,
    evaluate_risk_predictions,
    explain_risk_prediction,
    extract_answer_risk_features,
    extract_risk_features,
    fit_isotonic_calibration,
    fit_platt_scaling,
    leakage_free_split,
    load_calibrator,
    normalize_entropy,
    normalize_evidence_confidence,
    normalize_hidden_state_features,
    normalize_nli_scores,
    normalize_perplexity,
    normalize_signal,
    save_calibrator,
)


def _sample_verdict(
    claim_id: str = "c1",
    verdict: str = Verdict.SUPPORTED,
    cov: float | None = 0.85,
    ent: float = 0.88,
    con: float = 0.05,
    neu: float = 0.07,
    is_fallback: bool = False,
    unverified: bool = False,
    num_contra: int = 0,
    ent_contra: int = 0,
    sem_conflict: bool = False,
    sup_count: int = 1,
    con_count: int = 0,
) -> dict:
    return {
        "claim_id": claim_id,
        "claim_text": f"Claim {claim_id} states a verifiable fact.",
        "claim_types": ["general"],
        "verdict": verdict,
        "evidence_coverage": cov,
        "evidence_confidence": cov,
        "model_confidence": None if is_fallback else max(ent, con),
        "nli_scores": {"entailment": ent, "contradiction": con, "neutral": neu} if not unverified else None,
        "supporting_evidence": [{"chunk_id": f"s{i}", "source_name": "doc.pdf", "page_number": 1} for i in range(sup_count)],
        "contradicting_evidence": [{"chunk_id": f"k{i}", "source_name": "doc.pdf", "page_number": 2} for i in range(con_count)],
        "evidence": [{"chunk_id": "e1", "source_name": "doc.pdf", "page_number": 1}] if (sup_count + con_count > 0) else [],
        "numerical_checks": [{"status": "contradicted"} for _ in range(num_contra)],
        "entity_checks": [{"status": "contradicted"} for _ in range(ent_contra)],
        "semantic_consistency_flags": [{"explanation": "conflict"}] if sem_conflict else [],
        "is_fallback": is_fallback,
        "unverified": unverified,
        "verification_status": "error" if unverified else ("fallback" if is_fallback else "completed"),
    }


def _make_synthetic_dataset(n: int = 80, seed: int = 42) -> list[dict]:
    """Synthetic classification records solely for unit/calibration verification."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        y = int(i % 2 == 1)
        if y == 1:
            v = _sample_verdict(
                claim_id=f"c_{i}",
                verdict=Verdict.CONTRADICTED,
                cov=float(np.clip(rng.normal(0.35, 0.12), 0.0, 1.0)),
                ent=float(np.clip(rng.normal(0.15, 0.08), 0.0, 1.0)),
                con=float(np.clip(rng.normal(0.75, 0.12), 0.0, 1.0)),
                neu=0.1,
                sup_count=0,
                con_count=1,
                num_contra=int(i % 4 == 1),
            )
            int_sig = {
                "claim_id": f"c_{i}",
                "mapping_status": "mapped",
                "perplexity": float(np.clip(20.0 + rng.normal(12.0, 4.0), 2.0, 200.0)),
                "mean_token_perplexity": 18.0,
                "mean_entropy": float(np.clip(3.2 + rng.normal(0.4, 0.2), 0.1, 7.0)),
                "max_entropy": 4.8,
                "hidden_state_mean_abs_z": 2.1,
                "hidden_state_anomaly_tokens": 1,
                "token_count": 10,
            }
        else:
            v = _sample_verdict(
                claim_id=f"c_{i}",
                verdict=Verdict.SUPPORTED,
                cov=float(np.clip(rng.normal(0.82, 0.10), 0.0, 1.0)),
                ent=float(np.clip(rng.normal(0.82, 0.10), 0.0, 1.0)),
                con=float(np.clip(rng.normal(0.08, 0.05), 0.0, 1.0)),
                neu=0.1,
                sup_count=1,
                con_count=0,
            )
            int_sig = {
                "claim_id": f"c_{i}",
                "mapping_status": "mapped",
                "perplexity": float(np.clip(10.0 + rng.normal(3.0, 1.5), 1.5, 100.0)),
                "mean_token_perplexity": 9.0,
                "mean_entropy": float(np.clip(2.0 + rng.normal(0.3, 0.15), 0.1, 6.0)),
                "max_entropy": 3.4,
                "hidden_state_mean_abs_z": 1.1,
                "hidden_state_anomaly_tokens": 0,
                "token_count": 10,
            }
        rec = extract_risk_features(v, internal_signal_entry=int_sig)
        rec["claim_text"] = f"Unique claim text sample number {i}."
        rec["doc_id"] = f"doc_{i // 2}"
        rec["label"] = y
        rows.append(rec)
    return rows


# 1. Scalar & domain normalizers
def test_signal_normalization_methods():
    c = normalize_signal(1.5, method="clip", low=0.0, high=1.0)
    assert c["normalized"] == 1.0 and c["raw"] == 1.5 and not c["is_missing"]
    m = normalize_signal(5.0, method="minmax", low=0.0, high=10.0)
    assert m["normalized"] == pytest.approx(0.5)
    lp = normalize_perplexity(100.0)
    assert 0.0 < lp["normalized"] < 1.0 and lp["raw"] == 100.0
    en = normalize_entropy(3.0)
    assert 0.0 < en["normalized"] < 1.0
    assert normalize_evidence_confidence(0.72)["normalized"] == pytest.approx(0.72)
    with pytest.raises(ValueError):
        normalize_signal(0.5, method="unknown_norm")


# 2. Invalid / NaN / inf handling
def test_normalization_handles_invalid_nan_inf_bool():
    for bad in (None, float("nan"), float("inf"), float("-inf"), "bad", True):
        res = normalize_signal(bad)
        assert res["is_missing"] is True
        assert res["normalized"] is None
    assert normalize_perplexity(0.5)["is_missing"] is True  # PPL < 1 invalid
    assert normalize_entropy(-0.1)["is_missing"] is True
    nli_missing = normalize_nli_scores(None)
    assert nli_missing["is_missing"] is True and nli_missing["entailment"] is None
    hs_missing = normalize_hidden_state_features(None)
    assert hs_missing["is_missing"] is True


# 3. Training-only SignalNormalizer prevents test leakage
def test_signal_normalizer_fits_only_on_train():
    train = [{"sequence_perplexity": 10.0, "mean_entropy": 2.0}, {"sequence_perplexity": 20.0, "mean_entropy": 3.0}]
    norm = SignalNormalizer().fit(train)
    assert norm.fitted is True
    assert norm.stats["sequence_perplexity"]["mean"] == pytest.approx(15.0)
    transformed = norm.transform_record({"sequence_perplexity": 15.0, "mean_entropy": 2.5})
    assert 0.0 < transformed["sequence_perplexity_norm"] < 1.0
    assert transformed["sequence_perplexity"] == 15.0  # preserves raw


# 4. Feature extraction schema & explicit missingness flags
def test_extract_risk_features_tracks_missingness_explicitly():
    v = _sample_verdict("c1", Verdict.INSUFFICIENT, cov=None, unverified=True, sup_count=0, con_count=0)
    rec = extract_risk_features(v, retrieval_report=None, internal_signals_report={"status": "unavailable"})
    assert rec["schema_version"] == FEATURE_SCHEMA_VERSION
    for fname in FEATURE_NAMES:
        assert fname in rec
    assert rec["evidence_coverage"] is None
    assert rec["evidence_coverage_missing"] == 1.0
    assert rec["nli_scores_missing"] == 1.0
    assert rec["perplexity_missing"] == 1.0
    assert rec["entropy_missing"] == 1.0
    assert rec["hidden_states_missing"] == 1.0


# 5. Unmapped answer-level internal signals are NOT silently copied to claims
def test_extract_risk_features_keeps_answer_level_internal_separate():
    v = _sample_verdict("c1", Verdict.SUPPORTED)
    int_report = {
        "status": "success",
        "model": "distilgpt2",
        "signals": {
            "perplexity": {"status": "success", "sequence_perplexity": 25.0, "mean_token_perplexity": 22.0},
            "entropy": {"status": "success", "mean_entropy": 2.4, "max_entropy": 4.1},
            "hidden_states": {"status": "disabled"},
        },
        "claim_level_signals": [
            {"claim_id": "c1", "mapping_status": "unmapped_answer_level_only"}
        ],
    }
    rec = extract_risk_features(v, internal_signals_report=int_report)
    assert rec["perplexity_missing"] == 1.0
    assert rec["sequence_perplexity"] is None
    ans_feat = extract_answer_risk_features([rec], internal_signals_report=int_report)
    assert ans_feat["sequence_perplexity"] == 25.0


# 6. Heuristic baseline correctness: Supported vs Contradicted vs Insufficient
def test_heuristic_risk_distinguishes_contradiction_from_insufficient_evidence():
    sup_feat = extract_risk_features(_sample_verdict("c_sup", Verdict.SUPPORTED, cov=0.9, ent=0.92, con=0.03))
    ins_feat = extract_risk_features(_sample_verdict("c_ins", Verdict.INSUFFICIENT, cov=0.1, ent=0.2, con=0.1, sup_count=0))
    con_feat = extract_risk_features(_sample_verdict("c_con", Verdict.CONTRADICTED, cov=0.6, ent=0.05, con=0.90, sup_count=0, con_count=1))

    r_sup = calculate_heuristic_risk(sup_feat)
    r_ins = calculate_heuristic_risk(ins_feat)
    r_con = calculate_heuristic_risk(con_feat)

    assert r_sup["risk_category"] == RiskCategory.LOW
    assert r_ins["risk_category"] == RiskCategory.INSUFFICIENT_DATA
    assert r_con["risk_category"] in (RiskCategory.HIGH, RiskCategory.CRITICAL)
    assert r_con["raw_risk_score"] > r_ins["raw_risk_score"] > r_sup["raw_risk_score"]
    # Never claims heuristic score is calibrated probability
    assert r_con["is_calibrated"] is False
    assert r_con["calibrated_hallucination_probability"] is None
    assert r_con["score_type"] == "heuristic_uncalibrated"


# 7. Advisory-only internal uncertainty never makes supported claim critical/contradicted
def test_internal_uncertainty_advisory_bound_only():
    v = _sample_verdict("c1", Verdict.SUPPORTED, cov=0.95, ent=0.96, con=0.01)
    high_uncert = {
        "claim_id": "c1",
        "mapping_status": "mapped",
        "perplexity": 450.0,
        "mean_token_perplexity": 400.0,
        "mean_entropy": 7.5,
        "max_entropy": 9.0,
        "hidden_state_mean_abs_z": 4.0,
        "hidden_state_anomaly_tokens": 5,
        "token_count": 5,
    }
    feat = extract_risk_features(v, internal_signal_entry=high_uncert)
    heur = calculate_heuristic_risk(feat)
    assert heur["raw_risk_score"] <= 0.25
    assert heur["risk_category"] == RiskCategory.LOW
    assert any("elevated_perplexity_norm" in s for s in heur["risk_increasing_signals"])


# 8. Deterministic numerical / entity / semantic consistency elevation
def test_heuristic_flags_factual_and_semantic_conflicts():
    v = _sample_verdict("c1", Verdict.CONTRADICTED, cov=0.7, ent=0.2, con=0.6, num_contra=1, sem_conflict=True)
    feat = extract_risk_features(v)
    heur = calculate_heuristic_risk(feat)
    assert heur["raw_risk_score"] >= 0.78
    assert heur["risk_category"] == RiskCategory.CRITICAL
    assert "numerical_or_date_mismatch" in heur["risk_increasing_signals"]
    assert "semantic_inconsistency" in heur["risk_increasing_signals"]


# 9. Leakage-free splitting: near-duplicate & document group integrity
def test_leakage_free_split_blocks_duplicates_and_groups():
    recs = []
    for i in range(16):
        recs.append({
            "claim_text": "Duplicate exact factual statement." if i < 4 else f"Distinct claim #{i}",
            "doc_id": "shared_doc_A" if i < 6 else f"doc_{i}",
            "label": i % 2,
        })
    split = leakage_free_split(recs, label_key="label", group_key="doc_id", text_key="claim_text", random_state=42)
    assert split["metadata"]["split_method"] == "group_shuffle"
    assert split["metadata"]["unique_groups"] < len(recs)
    assert split["metadata"]["experimental_small_dataset"] is True

    # Ensure shared_doc_A never spans two splits
    doc_splits = {}
    for sname in ("train", "val", "test"):
        for r in split[sname]:
            doc_splits.setdefault(r["doc_id"], set()).add(sname)
    assert all(len(s) == 1 for s in doc_splits.values())


# 10. Meta-classifier variants (LR, RF, GB) + save/load + schema rejection
@pytest.mark.parametrize("model_type", ["logistic_regression", "random_forest", "gradient_boosting"])
def test_meta_classifier_train_predict_save_load(tmp_path: Path, model_type: str):
    data = _make_synthetic_dataset(n=80, seed=42)
    split = leakage_free_split(data, label_key="label", group_key="doc_id", random_state=42)
    y_train = [r["label"] for r in split["train"]]

    clf = RiskMetaClassifier(model_type=model_type, random_state=42)
    clf.fit(split["train"], y_train, dataset_name="synthetic_unit_test", dataset_version="v1")
    scores = clf.predict_raw_scores(split["test"])
    assert len(scores) == len(split["test"])
    assert all(0.0 <= s <= 1.0 for s in scores)

    saved_path = clf.save(tmp_path)
    loaded = RiskMetaClassifier.load(saved_path)
    loaded_scores = loaded.predict_raw_scores(split["test"])
    assert loaded_scores == pytest.approx(scores, abs=1e-6)

    # Incompatible schema version must be rejected
    bad_rec = dict(split["test"][0])
    bad_rec["schema_version"] = "old_incompatible_schema"
    with pytest.raises(ValueError, match="Incompatible feature schema"):
        loaded.predict_raw_scores([bad_rec])


def test_meta_classifier_rejects_single_class_training():
    data = _make_synthetic_dataset(n=10)
    clf = RiskMetaClassifier(model_type="logistic_regression")
    with pytest.raises(ValueError, match="both classes"):
        clf.fit(data, [0] * len(data))


# 11. Validation calibration (Platt + Isotonic) & uncalibrated fallback
def test_calibration_requires_sufficient_validation_data_and_both_classes():
    too_small_platt = fit_platt_scaling([0.1, 0.9, 0.2], [0, 1, 0], min_samples=12)
    assert too_small_platt["is_calibrated"] is False
    probs, is_cal = calibrate_risk_probability([0.2, 0.8], calibrator=too_small_platt)
    assert probs is None and is_cal is False

    single_cls = fit_platt_scaling([0.1] * 15, [0] * 15, min_samples=12)
    assert single_cls["is_calibrated"] is False

    val_scores = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    val_y = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    platt = fit_platt_scaling(val_scores, val_y, min_samples=12)
    assert platt["is_calibrated"] is True
    c_probs, ok = calibrate_risk_probability([0.1, 0.9], calibrator=platt)
    assert ok is True and c_probs is not None and c_probs[1] > c_probs[0]

    iso_small = fit_isotonic_calibration(val_scores, val_y, min_samples=30)
    assert iso_small["is_calibrated"] is False
    iso_ok = fit_isotonic_calibration(val_scores * 3, val_y * 3, min_samples=30)
    assert iso_ok["is_calibrated"] is True


# 12. Calibration & evaluation metrics + single-class graceful behavior
def test_evaluation_metrics_and_single_class_handling():
    eval_ok = evaluate_risk_predictions(
        y_true=[0, 0, 1, 1],
        pred_scores=[0.1, 0.2, 0.85, 0.95],
        threshold=0.5,
        claim_types=[["general"], ["general"], ["numerical"], ["numerical"]],
    )
    assert eval_ok["accuracy"] == pytest.approx(1.0)
    assert eval_ok["f1"] == pytest.approx(1.0)
    assert eval_ok["roc_auc"] == pytest.approx(1.0)
    assert eval_ok["fpr"] == pytest.approx(0.0)
    assert eval_ok["fnr"] == pytest.approx(0.0)
    assert "numerical" in eval_ok["by_claim_type"]
    assert 0.0 <= eval_ok["calibration"]["brier_score"] <= 0.1
    assert sum(b["count"] for b in eval_ok["calibration"]["reliability_diagram"]) == 4

    single = evaluate_risk_predictions(y_true=[0, 0, 0], pred_scores=[0.1, 0.2, 0.3])
    assert single["roc_auc"] is None
    assert single["pr_auc"] is None
    assert single["fnr"] is None
    assert single["single_class_note"] is not None


# 13. Explainability & Report Schema
def test_explain_and_report_with_trained_logistic_regression():
    data = _make_synthetic_dataset(n=80, seed=42)
    split = leakage_free_split(data, label_key="label", group_key="doc_id", random_state=42)
    clf = RiskMetaClassifier(model_type="logistic_regression", random_state=42)
    clf.fit(split["train"], [r["label"] for r in split["train"]])
    val_raw = clf.predict_raw_scores(split["val"])
    platt = fit_platt_scaling(val_raw, [r["label"] for r in split["val"]], min_samples=12)

    test_feat = split["test"][0]
    cr = calculate_claim_risk(test_feat, meta_classifier=clf, calibrator=platt)
    exp = explain_risk_prediction(test_feat, cr, meta_classifier=clf)

    assert exp["model_used"] == "logistic_regression"
    assert exp["is_calibrated"] is True
    assert exp["model_attributions"]["available"] is True
    assert exp["model_attributions"]["method"] == "logistic_regression_standardized_log_odds"
    assert len(exp["model_attributions"]["contributions"]) > 0

    rep = build_risk_report(_sample_verdict("c_rep", Verdict.SUPPORTED), test_feat, cr, explanation=exp)
    assert rep["raw_risk_score"] == cr["raw_risk_score"]
    assert rep["calibrated_hallucination_probability"] == cr["calibrated_hallucination_probability"]
    assert "evidence_verdict" in rep and "limitations" in rep

    agg = aggregate_risk_features([test_feat], meta_classifier=clf, calibrator=platt)
    ans_rep = build_answer_risk_report(agg["answer_risk"], [rep])
    assert ans_rep["answer_risk"]["is_calibrated"] is True
    assert 0.0 <= ans_rep["answer_risk"]["calibrated_hallucination_probability"] <= 1.0


# 14. Verifier failure & Not Verifiable boundaries
def test_heuristic_verifier_error_and_not_verifiable_boundaries():
    err_feat = extract_risk_features(_sample_verdict("c_err", Verdict.INSUFFICIENT, unverified=True, sup_count=0))
    err_res = calculate_heuristic_risk(err_feat)
    assert err_res["risk_category"] == RiskCategory.INSUFFICIENT_DATA
    assert err_res["raw_risk_score"] is None
    assert err_res["is_calibrated"] is False

    nv_feat = extract_risk_features(_sample_verdict("c_nv", Verdict.NOT_VERIFIABLE, cov=0.2, ent=0.1, con=0.1, sup_count=0))
    nv_res = calculate_heuristic_risk(nv_feat)
    assert nv_res["risk_category"] == RiskCategory.INSUFFICIENT_DATA
    assert nv_res["calibrated_hallucination_probability"] is None


# 15. Tree ensemble explainability (non-causal global importances)
def test_explain_tree_model_non_causal_global_importance():
    data = _make_synthetic_dataset(n=60, seed=42)
    split = leakage_free_split(data, label_key="label", group_key="doc_id", random_state=42)
    rf = RiskMetaClassifier(model_type="random_forest", random_state=42)
    rf.fit(split["train"], [r["label"] for r in split["train"]])

    test_feat = split["test"][0]
    cr = calculate_claim_risk(test_feat, meta_classifier=rf, calibrator=None)
    assert cr["is_calibrated"] is False
    assert cr["calibrated_hallucination_probability"] is None

    exp = explain_risk_prediction(test_feat, cr, meta_classifier=rf)
    assert exp["model_attributions"]["available"] is True
    assert exp["model_attributions"]["method"] == "random_forest_global_feature_importance"
    assert "Non-causal" in exp["model_attributions"]["note"]


# 16. Answer-level conservative risk & no-claims edge case
def test_answer_risk_no_claims_and_conservative_behavior():
    from verification.risk import calculate_answer_risk

    empty_ans = calculate_answer_risk([], answer_features={"retrieval_confidence": "MISSING"})
    assert empty_ans["risk_category"] == RiskCategory.INSUFFICIENT_DATA
    assert empty_ans["is_calibrated"] is False

    low_feat = extract_risk_features(_sample_verdict("c_ok", Verdict.SUPPORTED, cov=0.95, ent=0.95, con=0.01))
    bad_feat = extract_risk_features(_sample_verdict("c_bad", Verdict.CONTRADICTED, cov=0.6, ent=0.05, con=0.9, num_contra=1))
    agg = aggregate_risk_features([low_feat, low_feat, bad_feat])
    assert agg["answer_risk"]["risk_category"] == RiskCategory.CRITICAL


# 17. End-to-end RAGPipeline integration preserving Phase 4 verdicts untouched
def test_pipeline_integration_produces_risk_without_altering_verdicts(tmp_path: Path):
    doc = tmp_path / "facts.txt"
    doc.write_text(
        "The project launched in 2021 with 120 engineers in Berlin.",
        encoding="utf-8",
    )

    with patch("verification.nli_verifier._get_nli_model") as mock_nli:
        class _MockNLI:
            def predict(self, pairs):
                return [[0.1, 0.85, 0.05] for _ in pairs]  # entailment

        mock_nli.return_value = (_MockNLI(), "mock-nli", False, None)

        pipe = RAGPipeline()
        ing = pipe.ingest_documents(doc, chunk_size=256, chunk_overlap=20, persist_index=False)
        assert ing["total_chunks"] >= 1

        res = pipe.run_query(
            query="When did the project launch and how many engineers were there?",
            retrieval_method="bm25",
            llm_model="extractive-evidence-synthesizer",
            run_correction=False,
            enable_internal_signals=False,
            enable_risk_assessment=True,
        )

        disabled_res = pipe.run_query(
            query="When did the project launch?",
            retrieval_method="bm25",
            llm_model="extractive-evidence-synthesizer",
            run_correction=False,
            enable_internal_signals=False,
            enable_risk_assessment=False,
        )

    assert "risk_assessment" in res
    assert res["risk_assessment"]["status"] == "success"
    assert res["risk_assessment"]["answer_risk"]["is_calibrated"] is False
    assert res["risk_assessment"]["answer_risk"]["calibrated_hallucination_probability"] is None
    assert len(res["risk_assessment"]["claim_reports"]) == len(res["verification"]["verdicts"])
    for v, cr in zip(res["verification"]["verdicts"], res["risk_assessment"]["claim_reports"]):
        assert cr["evidence_verdict"] == v["verdict"]
    assert disabled_res["risk_assessment"] == {"status": "disabled"}


# 18. Claim-level internal signal lookup when pipeline passes full internal_signals_report
def test_extract_risk_features_matches_mapped_claim_from_report():
    v = _sample_verdict("c_match", Verdict.SUPPORTED)
    int_report = {
        "status": "success",
        "model": "distilgpt2",
        "claim_level_signals": [
            {
                "claim_id": "c_match",
                "claim_text": v["claim_text"],
                "mapping_status": "mapped",
                "perplexity": 18.5,
                "mean_token_perplexity": 16.0,
                "mean_entropy": 2.1,
                "max_entropy": 3.8,
                "hidden_state_mean_abs_z": 1.3,
                "hidden_state_anomaly_tokens": 0,
                "token_count": 8,
            }
        ],
    }
    rec = extract_risk_features(v, internal_signals_report=int_report)
    assert rec["perplexity_missing"] == 0.0
    assert rec["sequence_perplexity"] == 18.5
    assert rec["entropy_missing"] == 0.0
    assert rec["hidden_states_missing"] == 0.0


# 19. Model + calibrator persistence, metadata, schema & corrupt/missing artifact guards
def test_classifier_and_calibrator_persistence_and_error_guards(tmp_path: Path):
    data = _make_synthetic_dataset(n=80, seed=42)
    split = leakage_free_split(data, label_key="label", group_key="doc_id", random_state=42)
    clf = RiskMetaClassifier(model_type="logistic_regression", random_state=42)
    clf.fit(split["train"], [r["label"] for r in split["train"]], dataset_name="audit_ds", dataset_version="v1")

    val_scores = clf.predict_raw_scores(split["val"])
    platt = fit_platt_scaling(val_scores, [r["label"] for r in split["val"]], min_samples=12)
    assert platt["is_calibrated"] is True

    art_dir = tmp_path / "artifacts"
    clf_path = clf.save(art_dir)
    cal_path = save_calibrator(platt, art_dir)

    assert (art_dir / "risk_meta_metadata.json").exists()
    assert (art_dir / "risk_calibrator_metadata.json").exists()

    loaded_clf = RiskMetaClassifier.load(clf_path)
    loaded_cal = load_calibrator(cal_path)
    assert loaded_cal["is_calibrated"] is True
    assert loaded_cal["method"] == "platt_scaling"
    assert loaded_cal["val_samples"] == len(split["val"])

    # Reproducible inference before vs after reload
    raw_before = clf.predict_raw_scores(split["test"])
    raw_after = loaded_clf.predict_raw_scores(split["test"])
    assert raw_after == pytest.approx(raw_before, abs=1e-9)

    prob_before, ok1 = calibrate_risk_probability(raw_before, platt)
    prob_after, ok2 = calibrate_risk_probability(raw_after, loaded_cal)
    assert ok1 and ok2 and prob_after == pytest.approx(prob_before, abs=1e-9)

    # Missing artifacts raise FileNotFoundError
    with pytest.raises(FileNotFoundError):
        RiskMetaClassifier.load(tmp_path / "missing_model.pkl")
    with pytest.raises(FileNotFoundError):
        load_calibrator(tmp_path / "missing_cal.pkl")

    # Corrupt / invalid artifacts raise ValueError
    bad_file = tmp_path / "corrupt.pkl"
    bad_file.write_bytes(b"not-a-valid-pickle")
    with pytest.raises(ValueError):
        RiskMetaClassifier.load(bad_file)
    with pytest.raises(ValueError):
        load_calibrator(bad_file)

    # Refusing to persist an uncalibrated calibrator
    with pytest.raises(ValueError):
        save_calibrator({"is_calibrated": False, "model": None}, tmp_path / "uncal.pkl")


# 20. Audit of all 4 end-to-end RAGPipeline scenarios & score separation
def test_pipeline_audit_four_scenarios_and_score_separation(tmp_path: Path):
    # Train and save classifier + calibrator artifacts cleanly
    data = _make_synthetic_dataset(n=80, seed=42)
    split = leakage_free_split(data, label_key="label", group_key="doc_id", random_state=42)
    clf = RiskMetaClassifier(model_type="logistic_regression", random_state=42)
    clf.fit(split["train"], [r["label"] for r in split["train"]], dataset_name="audit_ds", dataset_version="v1")
    platt = fit_platt_scaling(
        clf.predict_raw_scores(split["val"]),
        [r["label"] for r in split["val"]],
        min_samples=12,
    )

    art_dir = tmp_path / "risk_models"
    model_file = clf.save(art_dir)
    cal_file = save_calibrator(platt, art_dir)
    corrupt_file = tmp_path / "bad_cal.pkl"
    corrupt_file.write_bytes(b"corrupt")

    doc = tmp_path / "facts.txt"
    doc.write_text("Apollo 11 landed on the Moon in 1969.", encoding="utf-8")

    with patch("verification.nli_verifier._get_nli_model") as mock_nli:
        class _MockNLI:
            def predict(self, pairs):
                return [[0.08, 0.87, 0.05] for _ in pairs]  # entailment

        mock_nli.return_value = (_MockNLI(), "mock-nli", False, None)

        pipe = RAGPipeline()
        pipe.ingest_documents(doc, chunk_size=256, chunk_overlap=20, persist_index=False)

        # Situation 1: No trained classifier available -> heuristic fallback
        r_heur = pipe.run_query(
            query="When did Apollo 11 land on the Moon?",
            retrieval_method="bm25",
            llm_model="extractive-evidence-synthesizer",
            run_correction=False,
            enable_internal_signals=False,
        )

        # Situation 2: Saved classifier loaded from disk WITHOUT calibrator -> raw ML score only
        r_ml_raw = pipe.run_query(
            query="When did Apollo 11 land on the Moon?",
            retrieval_method="bm25",
            llm_model="extractive-evidence-synthesizer",
            run_correction=False,
            enable_internal_signals=False,
            risk_model_path=str(model_file),
        )

        # Situation 3: Saved classifier + saved valid calibrator loaded from disk -> calibrated prob
        r_ml_cal = pipe.run_query(
            query="When did Apollo 11 land on the Moon?",
            retrieval_method="bm25",
            llm_model="extractive-evidence-synthesizer",
            run_correction=False,
            enable_internal_signals=False,
            risk_model_path=str(model_file),
            risk_calibrator_path=str(cal_file),
        )

        # Situation 4a: Missing / invalid artifact paths safely degrade without crashing
        r_bad_paths = pipe.run_query(
            query="When did Apollo 11 land on the Moon?",
            retrieval_method="bm25",
            llm_model="extractive-evidence-synthesizer",
            run_correction=False,
            enable_internal_signals=False,
            risk_model_path=str(tmp_path / "nonexistent.pkl"),
            risk_calibrator_path=str(corrupt_file),
        )

    # Verify Situation 1 (Heuristic fallback + missing internal signals flagged)
    ra1 = r_heur["risk_assessment"]
    assert ra1["metadata"]["model_load_status"] == "not_configured_heuristic_fallback"
    assert ra1["answer_risk"]["is_calibrated"] is False
    assert ra1["answer_risk"]["calibrated_hallucination_probability"] is None
    assert ra1["answer_risk"]["ml_raw_risk_score"] is None
    assert ra1["answer_risk"]["heuristic_risk_score"] is not None
    c1 = ra1["claim_reports"][0]
    assert c1["evidence_verdict"] == r_heur["verification"]["verdicts"][0]["verdict"]
    assert c1["heuristic_risk_score"] is not None
    assert c1["ml_raw_risk_score"] is None
    assert c1["calibrated_hallucination_probability"] is None
    assert {"perplexity", "entropy", "hidden_states"}.issubset(set(c1["missing_signals"]))

    # Verify Situation 2 (Trained ML raw only, distinct from heuristic, uncalibrated)
    ra2 = r_ml_raw["risk_assessment"]
    assert ra2["metadata"]["model_load_status"] == "loaded_from_disk"
    assert ra2["metadata"]["calibrator_load_status"] == "not_configured"
    assert ra2["metadata"]["calibrated_probability_available"] is False
    assert ra2["answer_risk"]["is_calibrated"] is False
    assert ra2["answer_risk"]["calibrated_hallucination_probability"] is None
    assert ra2["answer_risk"]["ml_raw_risk_score"] is not None
    c2 = ra2["claim_reports"][0]
    assert c2["evidence_verdict"] == r_ml_raw["verification"]["verdicts"][0]["verdict"]
    assert c2["heuristic_risk_score"] is not None
    assert c2["ml_raw_risk_score"] is not None
    assert c2["calibrated_hallucination_probability"] is None
    assert c2["score_breakdown"]["ml_raw_risk_score"] == c2["ml_raw_risk_score"]

    # Verify Situation 3 (Trained ML + valid calibrator -> all 4 scores present & distinct)
    ra3 = r_ml_cal["risk_assessment"]
    assert ra3["metadata"]["calibrator_load_status"] == "loaded_from_disk"
    assert ra3["metadata"]["calibrated_probability_available"] is True
    assert ra3["answer_risk"]["is_calibrated"] is True
    assert ra3["answer_risk"]["calibrated_hallucination_probability"] is not None
    c3 = ra3["claim_reports"][0]
    assert c3["evidence_verdict"] == r_ml_cal["verification"]["verdicts"][0]["verdict"]
    assert c3["heuristic_risk_score"] is not None
    assert c3["ml_raw_risk_score"] is not None
    assert c3["calibrated_hallucination_probability"] is not None
    assert c3["is_calibrated"] is True
    assert c3["ml_raw_risk_score"] == pytest.approx(c2["ml_raw_risk_score"], abs=1e-6)

    # Verify Situation 4a (Safe fallback with explicit artifact warnings on missing/corrupt files)
    ra4 = r_bad_paths["risk_assessment"]
    assert ra4["status"] == "success"
    assert ra4["metadata"]["model_load_status"] == "missing_artifact_heuristic_fallback"
    assert ra4["metadata"]["calibrator_load_status"] == "invalid_artifact_uncalibrated"
    assert len(ra4["metadata"]["artifact_warnings"]) == 2
    assert ra4["answer_risk"]["ml_raw_risk_score"] is None
    assert ra4["answer_risk"]["calibrated_hallucination_probability"] is None
