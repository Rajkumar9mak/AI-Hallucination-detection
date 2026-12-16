"""
Baseline suite and multi-signal classifier evaluators for Phase 8.

Implements:
  1. Random Baseline
  2. Majority Class Baseline
  3. NLI-Only Baseline (direct NLI score + NLI-feature Logistic Regression)
  4. Retrieval-Only Baseline (coverage / confidence features)
  5. Internal-Signal-Only Baseline (marked unavailable when signals are missing)
  6. Phase 6 Heuristic Risk Baseline
  7. Phase 6 ML Risk Classifiers (Logistic Regression, Random Forest, Gradient Boosting)
  8. Proposed Multi-Signal System (all available compatible features + val calibration)
"""

import random
import time
from collections import Counter
from typing import Any, Optional

from evaluation.research.metrics import compute_classification_metrics
from verification.risk.calibration import (
    calibrate_risk_probability,
    fit_isotonic_calibration,
    fit_platt_scaling,
)
from verification.risk.feature_extractor import FEATURE_GROUPS, FEATURE_NAMES
from verification.risk.meta_classifier import RiskMetaClassifier
from verification.risk.normalization import SignalNormalizer

NLI_ONLY_COLS = ("nli_entailment", "nli_contradiction", "nli_neutral", "nli_scores_missing", "verifier_error_flag", "nli_fallback_flag")
RETRIEVAL_ONLY_COLS = (
    "evidence_coverage",
    "evidence_coverage_missing",
    "num_supporting_passages",
    "num_contradicting_passages",
    "retrieval_confidence_score",
    "retrieval_conflicting_flag",
    "retrieval_missing_flag",
    "evidence_source_diversity",
    "evidence_confidence",
)
INTERNAL_ONLY_COLS = FEATURE_GROUPS["internal_signals"]


def _has_real_internal_signals(records: list[dict[str, Any]]) -> bool:
    """True only when at least one record has a real measured (non-missing) internal signal."""
    for rec in records:
        if rec.get("perplexity_missing", 1.0) == 0.0 or rec.get("entropy_missing", 1.0) == 0.0 or rec.get("hidden_states_missing", 1.0) == 0.0:
            return True
    return False


def fit_and_transform_splits(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
) -> tuple[SignalNormalizer, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Fit SignalNormalizer strictly on train_records and transform train/val/test."""
    norm = SignalNormalizer().fit(train_records)

    def _safe_transform(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in recs:
            tr = norm.transform_record(r)
            # Preserve pre-normalized *_norm fixture fields when raw unscaled key was absent
            for norm_key in (
                "sequence_perplexity_norm",
                "mean_token_perplexity_norm",
                "mean_entropy_norm",
                "max_entropy_norm",
                "hidden_state_mean_abs_z_norm",
            ):
                if tr.get(norm_key) is None and r.get(norm_key) is not None:
                    tr[norm_key] = r[norm_key]
            out.append(tr)
        return out

    return norm, _safe_transform(train_records), _safe_transform(val_records), _safe_transform(test_records)


def _fit_and_eval_subset_model(
    name: str,
    model_type: str,
    feature_subset: tuple[str, ...],
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    random_state: int = 42,
    apply_calibration: bool = True,
) -> dict[str, Any]:
    """Fit SignalNormalizer + RiskMetaClassifier ONLY on train_records and evaluate on test_records."""
    y_train = [int(r["label"]) for r in train_records]
    y_test = [int(r["label"]) for r in test_records]
    if len(set(y_train)) < 2 or not y_test:
        return {
            "model_name": name,
            "model_type": model_type,
            "status": "unavailable",
            "reason": "Training set lacks both classes (0 and 1) or test set is empty.",
            "feature_count": len(feature_subset),
        }

    t0 = time.perf_counter()
    _, tr_norm, val_norm, te_norm = fit_and_transform_splits(train_records, val_records, test_records)

    clf = RiskMetaClassifier(
        model_type=model_type,
        feature_names=feature_subset,
        random_state=random_state,
    )
    clf.fit(tr_norm, y_train)
    train_s = time.perf_counter() - t0

    t_pred = time.perf_counter()
    raw_test_scores = clf.predict_raw_scores(te_norm)
    pred_ms = (time.perf_counter() - t_pred) * 1000.0

    cal_info: dict[str, Any] = {"is_calibrated": False, "method": "none"}
    cal_comparison: dict[str, Any] = {}
    eval_scores = raw_test_scores
    if apply_calibration and val_norm:
        val_scores = clf.predict_raw_scores(val_norm)
        y_val = [int(r["label"]) for r in val_records]
        cal = fit_platt_scaling(val_scores, y_val, min_samples=12)
        if cal.get("is_calibrated"):
            cal_probs, did_cal = calibrate_risk_probability(raw_test_scores, cal)
            if did_cal and cal_probs is not None:
                eval_scores = cal_probs
                cal_info = {"is_calibrated": True, "method": "platt_scaling", "val_samples": len(y_val)}
                pm = compute_classification_metrics(y_test, cal_probs, threshold=0.5)
                cal_comparison["platt_scaling"] = {
                    "status": "completed",
                    "brier_score": pm.get("brier_score"),
                    "ece": pm.get("ece"),
                    "mce": pm.get("mce"),
                }
            else:
                cal_info["reason"] = "Calibration application returned None."
        else:
            cal_info["reason"] = cal.get("reason")
            cal_comparison["platt_scaling"] = {"status": "unavailable", "reason": cal.get("reason")}

        # Compare validation-only Isotonic Regression when validation sample size supports it (>= 30)
        iso = fit_isotonic_calibration(val_scores, y_val, min_samples=30)
        if iso.get("is_calibrated"):
            iso_probs, did_iso = calibrate_risk_probability(raw_test_scores, iso)
            if did_iso and iso_probs is not None:
                im = compute_classification_metrics(y_test, iso_probs, threshold=0.5)
                cal_comparison["isotonic_regression"] = {
                    "status": "completed",
                    "brier_score": im.get("brier_score"),
                    "ece": im.get("ece"),
                    "mce": im.get("mce"),
                }
        else:
            cal_comparison["isotonic_regression"] = {"status": "unavailable", "reason": iso.get("reason")}

    metrics = compute_classification_metrics(y_test, eval_scores, threshold=0.5)
    train_metrics = compute_classification_metrics(y_train, clf.predict_raw_scores(tr_norm), threshold=0.5)

    return {
        "model_name": name,
        "model_type": model_type,
        "status": "completed",
        "feature_count": len(feature_subset),
        "features_used": list(feature_subset),
        "is_calibrated": bool(cal_info.get("is_calibrated", False)),
        "calibration_info": cal_info,
        "calibration_comparison": cal_comparison,
        "train_time_seconds": round(train_s, 4),
        "predict_latency_ms": round(pred_ms, 3),
        "train_accuracy": train_metrics.get("accuracy"),
        "test_scores": eval_scores,
        **metrics,
    }


def run_baseline_suite(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Evaluate all 7 baselines + Proposed Multi-Signal System on identical train/val/test splits.
    """
    y_train = [int(r["label"]) for r in train_records]
    y_test = [int(r["label"]) for r in test_records]
    if not y_test:
        return {"status": "unavailable", "reason": "Empty test split.", "models": {}}

    rng = random.Random(random_state)
    results: dict[str, Any] = {}

    # 1. Random baseline
    rand_scores = [round(rng.random(), 4) for _ in y_test]
    results["B1_random"] = {
        "model_name": "B1: Random Classifier",
        "status": "completed",
        "test_scores": rand_scores,
        **compute_classification_metrics(y_test, rand_scores, threshold=0.5),
    }

    # 2. Majority class baseline (fitted strictly on train)
    maj_label = Counter(y_train).most_common(1)[0][0] if y_train else 0
    maj_prob = 1.0 if maj_label == 1 else 0.0
    maj_scores = [maj_prob for _ in y_test]
    results["B2_majority_class"] = {
        "model_name": f"B2: Majority Class (train mode={maj_label})",
        "status": "completed",
        "test_scores": maj_scores,
        **compute_classification_metrics(y_test, maj_scores, threshold=0.5),
    }

    # 3. NLI-only direct & LR
    nli_direct_scores = [
        float(r["nli_contradiction"]) if r.get("nli_scores_missing", 1.0) == 0.0 and isinstance(r.get("nli_contradiction"), (int, float)) else 0.5
        for r in test_records
    ]
    results["B3_nli_direct"] = {
        "model_name": "B3: NLI-Only (Contradiction Score)",
        "status": "completed",
        "test_scores": nli_direct_scores,
        **compute_classification_metrics(y_test, nli_direct_scores, threshold=0.5),
    }
    results["B3_nli_logreg"] = _fit_and_eval_subset_model(
        "B3b: NLI-Only (Logistic Regression)",
        "logistic_regression",
        NLI_ONLY_COLS,
        train_records,
        val_records,
        test_records,
        random_state=random_state,
        apply_calibration=False,
    )

    # 4. Retrieval-only baseline
    results["B4_retrieval_only"] = _fit_and_eval_subset_model(
        "B4: Retrieval-Only (Coverage + Confidence)",
        "logistic_regression",
        RETRIEVAL_ONLY_COLS,
        train_records,
        val_records,
        test_records,
        random_state=random_state,
        apply_calibration=False,
    )

    # 5. Internal-signal-only baseline
    if _has_real_internal_signals(train_records) and _has_real_internal_signals(test_records):
        results["B5_internal_signals_only"] = _fit_and_eval_subset_model(
            "B5: Internal-Signals-Only (Logistic Regression)",
            "logistic_regression",
            INTERNAL_ONLY_COLS,
            train_records,
            val_records,
            test_records,
            random_state=random_state,
            apply_calibration=False,
        )
    else:
        results["B5_internal_signals_only"] = {
            "model_name": "B5: Internal-Signals-Only",
            "status": "unavailable",
            "reason": "Internal causal-LM signals (perplexity/entropy/hidden states) are disabled or unavailable offline.",
        }

    # 6. Heuristic risk baseline (Phase 6 rule-based)
    heur_scores = [float(r.get("heuristic_raw_score", 0.5)) for r in test_records]
    results["B6_heuristic_risk"] = {
        "model_name": "B6: Phase 6 Heuristic Aggregator",
        "status": "completed",
        "test_scores": heur_scores,
        **compute_classification_metrics(y_test, heur_scores, threshold=0.5),
    }

    # 7. ML risk classifier comparison (Logistic Regression, Random Forest, Gradient Boosting)
    results["B7_ml_logreg"] = _fit_and_eval_subset_model(
        "B7a: ML Risk (Logistic Regression)",
        "logistic_regression",
        FEATURE_NAMES,
        train_records,
        val_records,
        test_records,
        random_state=random_state,
        apply_calibration=False,
    )
    results["B7_ml_random_forest"] = _fit_and_eval_subset_model(
        "B7b: ML Risk (Random Forest)",
        "random_forest",
        FEATURE_NAMES,
        train_records,
        val_records,
        test_records,
        random_state=random_state,
        apply_calibration=False,
    )
    results["B7_ml_gradient_boosting"] = _fit_and_eval_subset_model(
        "B7c: ML Risk (Gradient Boosting)",
        "gradient_boosting",
        FEATURE_NAMES,
        train_records,
        val_records,
        test_records,
        random_state=random_state,
        apply_calibration=False,
    )

    # 8. Proposed calibrated multi-signal system
    results["Proposed_multisignal_calibrated"] = _fit_and_eval_subset_model(
        "Proposed: Multi-Signal + Val Calibration",
        "logistic_regression",
        FEATURE_NAMES,
        train_records,
        val_records,
        test_records,
        random_state=random_state,
        apply_calibration=True,
    )

    return {
        "status": "completed",
        "train_samples": len(train_records),
        "val_samples": len(val_records),
        "test_samples": len(test_records),
        "models": results,
    }
