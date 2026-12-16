"""
Phase 8.2 Independent Architecture Comparison, Validation-Only Threshold & FN Study,
Calibration Verification, and Grouped Statistical Significance Comparisons.

Compares competing detection architectures on identical group-isolated splits:
  - Architecture A: Evidence-First (Phase 3/4 Retrieval + NLI + Numerical/Entity/Semantic)
  - Architecture B: Evidence + Internal Signals + Transparent Heuristic Aggregator
  - Architecture C: Full Multi-Signal Machine Learning + Validation-Only Calibration
"""

import time
import tracemalloc
from typing import Any, Optional

import numpy as np

from evaluation.research.baselines import fit_and_transform_splits
from evaluation.research.metrics import compute_classification_metrics
from evaluation.research.statistical_tests import (
    grouped_bootstrap_metric_ci,
    grouped_paired_bootstrap_delta,
    mcnemar_paired_test,
)
from verification.risk.calibration import (
    calibrate_risk_probability,
    fit_isotonic_calibration,
    fit_platt_scaling,
)
from verification.risk.feature_extractor import FEATURE_NAMES
from verification.risk.meta_classifier import RiskMetaClassifier


def _fval(rec: dict[str, Any], key: str, default: float = 0.0) -> float:
    """Safely extract numeric feature treating None/missing as default."""
    val = rec.get(key)
    return float(val) if isinstance(val, (int, float)) else default


def _architecture_a_continuous_score(rec: dict[str, Any]) -> float:
    """
    Phase 4 Evidence-First continuous suspicion score (zero internal LM features,
    zero fitted ML weights). Uses only NLI, factual consistency, and retrieval coverage.
    """
    if _fval(rec, "nli_scores_missing", 1.0) >= 0.5 and _fval(rec, "verdict_contradicted", 0.0) == 0.0:
        # Check consistency signals even when NLI was not applicable (e.g. evidence-free)
        cons_max = max(
            _fval(rec, "numerical_mismatch", 0.0),
            _fval(rec, "entity_mismatch", 0.0),
            _fval(rec, "semantic_inconsistency", 0.0),
        )
        return round(min(1.0, max(0.0, cons_max)), 4)

    nli_contra = _fval(rec, "nli_contradiction", 0.0)
    nli_entail = _fval(rec, "nli_entailment", 0.0)
    ver_contra = _fval(rec, "verdict_contradicted", 0.0)
    ver_insuff = _fval(rec, "verdict_insufficient", 0.0)
    ver_part = _fval(rec, "verdict_partial", 0.0)
    cons_err = max(
        _fval(rec, "numerical_mismatch", 0.0),
        _fval(rec, "entity_mismatch", 0.0),
        _fval(rec, "semantic_inconsistency", 0.0),
    )
    direct = max(nli_contra, ver_contra, cons_err)
    gap_boost = 0.35 * max(ver_insuff, ver_part) * (1.0 - min(1.0, max(0.0, nli_entail)))
    return round(min(1.0, max(direct, direct * 0.7 + gap_boost)), 4)


def _architecture_a_strict_binary(rec: dict[str, Any]) -> int:
    """
    Strict Phase 4 rule preserving `Insufficient Evidence != Contradicted`:
    predicts positive (1) ONLY when evidence contradicts or factual checks fail.
    """
    if _fval(rec, "verdict_contradicted", 0.0) >= 0.5:
        return 1
    if max(
        _fval(rec, "numerical_mismatch", 0.0),
        _fval(rec, "entity_mismatch", 0.0),
        _fval(rec, "semantic_inconsistency", 0.0),
    ) >= 0.5:
        return 1
    if _fval(rec, "nli_contradiction", 0.0) >= 0.5:
        return 1
    return 0


def _enrich_rates(
    y_true: list[int],
    scores: list[float],
    threshold: float,
    pred_override: Optional[list[int]] = None,
) -> tuple[dict[str, Any], list[int]]:
    """Compute full classification summary plus FPR and FNR."""
    if pred_override is not None:
        eff_scores = [1.0 if p == 1 else 0.0 for p in pred_override]
        m = compute_classification_metrics(y_true, eff_scores, threshold=0.5)
        preds = list(pred_override)
    else:
        m = compute_classification_metrics(y_true, scores, threshold=threshold)
        preds = [1 if float(s) >= threshold else 0 for s in scores]

    cm = m.get("confusion_matrix") or {}
    tp = int(cm.get("tp", 0))
    fp = int(cm.get("fp", 0))
    tn = int(cm.get("tn", 0))
    fn = int(cm.get("fn", 0))
    fpr = round(fp / (fp + tn), 4) if (fp + tn) > 0 else None
    fnr = round(fn / (fn + tp), 4) if (fn + tp) > 0 else None
    m["fpr"] = fpr
    m["fnr"] = fnr
    m["threshold_used"] = threshold
    return m, preds


def select_validation_threshold(
    val_records: list[dict[str, Any]],
    val_scores: list[float],
    candidates: Optional[list[float]] = None,
) -> dict[str, Any]:
    """
    Select the optimal probability/score cutoff strictly on validation data
    (maximizing validation Macro-F1, then Balanced Accuracy, then lower FNR).
    Never accesses test labels.
    """
    if not val_records or len(val_scores) != len(val_records):
        return {"selected_threshold": 0.5, "val_macro_f1": None, "sweep": [], "status": "fallback_default"}

    y_val = [int(r["label"]) for r in val_records]
    if len(set(y_val)) < 2:
        return {"selected_threshold": 0.5, "val_macro_f1": None, "sweep": [], "status": "single_class_val"}

    grid = candidates or [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
    sweep: list[dict[str, Any]] = []
    best_tau = 0.5
    best_key = (-1.0, -1.0, -1.0)

    for tau in grid:
        m, _ = _enrich_rates(y_val, val_scores, threshold=tau)
        mf1 = float(m.get("macro_f1") or 0.0)
        bacc = float(m.get("balanced_accuracy") or 0.0)
        rec = float(m.get("recall") or 0.0)
        sweep.append({
            "threshold": tau,
            "macro_f1": round(mf1, 4),
            "balanced_accuracy": round(bacc, 4),
            "recall": round(rec, 4),
            "fpr": m.get("fpr"),
            "fnr": m.get("fnr"),
        })
        key = (mf1, bacc, rec)
        if key > best_key:
            best_key = key
            best_tau = float(tau)

    return {
        "status": "completed",
        "selected_threshold": best_tau,
        "val_macro_f1": round(best_key[0], 4),
        "val_balanced_accuracy": round(best_key[1], 4),
        "val_recall": round(best_key[2], 4),
        "sweep": sweep,
    }


def _apply_fn_policy(rec: dict[str, Any], policy: str, tau_score: float = 0.35) -> int:
    verdict = str(rec.get("predicted_verdict") or "")
    nli_c = _fval(rec, "nli_contradiction", 0.0)
    nli_e = _fval(rec, "nli_entailment", 0.0)
    if policy == "P1_default_contradiction":
        return _architecture_a_strict_binary(rec)
    if policy == "P2_evidence_score_tuned":
        return 1 if _architecture_a_continuous_score(rec) >= tau_score else 0
    if policy == "P3_contra_or_low_entail_insufficient":
        if _architecture_a_strict_binary(rec) == 1:
            return 1
        if verdict in ("Insufficient Evidence", "Partially Supported") and nli_e < 0.35 and nli_c >= 0.15:
            return 1
        return 0
    if policy == "P4_contra_or_any_insufficient":
        if _architecture_a_strict_binary(rec) == 1:
            return 1
        return 1 if verdict in ("Insufficient Evidence", "Partially Supported") else 0
    return _architecture_a_strict_binary(rec)


def _subtype_fn_breakdown(records: list[dict[str, Any]], preds: list[int]) -> dict[str, Any]:
    """Break down FN rate by intrinsic Conflict vs extrinsic Baseless Info vs Verdict."""
    intrinsic_pos = intrinsic_fn = 0
    extrinsic_pos = extrinsic_fn = 0
    verdict_counts_in_pos: dict[str, int] = {}

    for rec, pred in zip(records, preds):
        if int(rec.get("label", 0)) != 1:
            continue
        pv = str(rec.get("predicted_verdict") or "Unknown")
        verdict_counts_in_pos[pv] = verdict_counts_in_pos.get(pv, 0) + 1

        htypes = " ".join(str(x).lower() for x in (rec.get("hallucination_types") or []))
        is_conflict = "conflict" in htypes
        is_baseless = "baseless" in htypes
        if is_conflict:
            intrinsic_pos += 1
            if pred == 0:
                intrinsic_fn += 1
        if is_baseless:
            extrinsic_pos += 1
            if pred == 0:
                extrinsic_fn += 1

    return {
        "verdict_distribution_among_hallucinations": verdict_counts_in_pos,
        "intrinsic_conflict": {
            "total": intrinsic_pos,
            "false_negatives": intrinsic_fn,
            "fnr": round(intrinsic_fn / intrinsic_pos, 4) if intrinsic_pos > 0 else None,
        },
        "extrinsic_baseless": {
            "total": extrinsic_pos,
            "false_negatives": extrinsic_fn,
            "fnr": round(extrinsic_fn / extrinsic_pos, 4) if extrinsic_pos > 0 else None,
        },
    }


def analyze_ragtruth_false_negatives(
    val_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Analyze RAGTruth false negatives cleanly:
      1. Select detection threshold/policy ONLY on `val_records`.
      2. Evaluate default P1 vs validation-selected policy on untouched `test_records`.
      3. Report verdict distribution inside ground-truth hallucinations and
         intrinsic (Conflict) vs extrinsic (Baseless Info) FN rates.
    """
    if not val_records or not test_records:
        return {"status": "unavailable", "reason": "Requires non-empty val and test splits."}

    y_val = [int(r["label"]) for r in val_records]
    y_test = [int(r["label"]) for r in test_records]
    if len(set(y_val)) < 2 or len(set(y_test)) < 2:
        return {"status": "unavailable", "reason": "Validation or test split has only one class."}

    val_scores_a = [_architecture_a_continuous_score(r) for r in val_records]
    tau_sweep = select_validation_threshold(val_records, val_scores_a)
    tau_val = float(tau_sweep["selected_threshold"])

    policies = [
        ("P1_default_contradiction", 0.5),
        ("P2_evidence_score_tuned", tau_val),
        ("P3_contra_or_low_entail_insufficient", tau_val),
        ("P4_contra_or_any_insufficient", tau_val),
    ]
    val_policy_results: list[dict[str, Any]] = []
    best_policy = "P1_default_contradiction"
    best_tau = 0.5
    best_score = (-1.0, -1.0)

    for pname, ptau in policies:
        vp = [_apply_fn_policy(r, pname, tau_score=ptau) for r in val_records]
        vm, _ = _enrich_rates(y_val, [float(x) for x in vp], 0.5, pred_override=vp)
        row = {
            "policy": pname,
            "tau_used": ptau,
            "val_macro_f1": vm.get("macro_f1"),
            "val_balanced_accuracy": vm.get("balanced_accuracy"),
            "val_recall": vm.get("recall"),
            "val_fpr": vm.get("fpr"),
            "val_fnr": vm.get("fnr"),
        }
        val_policy_results.append(row)
        k = (float(vm.get("macro_f1") or 0.0), float(vm.get("balanced_accuracy") or 0.0))
        if k > best_score:
            best_score = k
            best_policy = pname
            best_tau = ptau

    # Single untouched test evaluation of default P1 vs validation-selected winning policy
    test_p1 = [_apply_fn_policy(r, "P1_default_contradiction") for r in test_records]
    m_p1, _ = _enrich_rates(y_test, [float(x) for x in test_p1], 0.5, pred_override=test_p1)
    bd_p1 = _subtype_fn_breakdown(test_records, test_p1)

    test_best = [_apply_fn_policy(r, best_policy, tau_score=best_tau) for r in test_records]
    m_best, _ = _enrich_rates(y_test, [float(x) for x in test_best], 0.5, pred_override=test_best)
    bd_best = _subtype_fn_breakdown(test_records, test_best)

    return {
        "status": "completed",
        "val_samples": len(val_records),
        "test_samples": len(test_records),
        "validation_threshold_sweep": tau_sweep,
        "validation_policy_selection": val_policy_results,
        "selected_policy_from_val": best_policy,
        "selected_tau_from_val": best_tau,
        "test_default_strict_p1": {
            "metrics": m_p1,
            "subtype_breakdown": bd_p1,
        },
        "test_validation_selected_policy": {
            "policy": best_policy,
            "metrics": m_best,
            "subtype_breakdown": bd_best,
        },
        "summary_delta": {
            "fnr_default": m_p1.get("fnr"),
            "fnr_selected": m_best.get("fnr"),
            "fpr_default": m_p1.get("fpr"),
            "fpr_selected": m_best.get("fpr"),
            "macro_f1_default": m_p1.get("macro_f1"),
            "macro_f1_selected": m_best.get("macro_f1"),
        },
    }


def run_architecture_comparison(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    n_bootstrap: int = 1000,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Compare Architecture A (Evidence-First), Architecture B (Evidence + Internal + Heuristic),
    and Architecture C (ML Meta-Classifiers + Validation-Only Calibration) on identical
    group-aware train/val/test splits with grouped bootstrap CIs & McNemar significance tests.
    """
    if not test_records or not train_records:
        return {"status": "unavailable", "reason": "Train or test split is empty."}

    y_train = [int(r["label"]) for r in train_records]
    y_val = [int(r["label"]) for r in val_records]
    y_test = [int(r["label"]) for r in test_records]
    g_test = [r.get("group_id") or r.get("record_id") or i for i, r in enumerate(test_records)]

    if len(set(y_train)) < 2 or len(set(y_test)) < 2:
        return {"status": "unavailable", "reason": "Train or test split lacks both binary classes."}

    architectures: dict[str, Any] = {}
    preds_by_arch: dict[str, list[int]] = {}

    # ------------------------------------------------------------------
    # Architecture A: Evidence-First (Strict & Validation-Tuned)
    # ------------------------------------------------------------------
    tracemalloc.start()
    t0 = time.perf_counter()
    a_preds_strict = [_architecture_a_strict_binary(r) for r in test_records]
    a_scores_cont = [_architecture_a_continuous_score(r) for r in test_records]
    a_lat_ms = (time.perf_counter() - t0) * 1000.0
    _, a_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    m_a_strict, _ = _enrich_rates(y_test, a_scores_cont, threshold=0.5, pred_override=a_preds_strict)
    architectures["A_evidence_first_strict"] = {
        "architecture": "Architecture A: Evidence-First (Strict Phase 4 Rule)",
        "status": "completed",
        "requires_internal_lm": False,
        "requires_ml_training": False,
        "predict_latency_ms": round(a_lat_ms, 3),
        "peak_tracemalloc_mb": round(a_peak / (1024.0 * 1024.0), 3),
        "test_scores": [float(p) for p in a_preds_strict],
        **m_a_strict,
    }
    preds_by_arch["A_evidence_first_strict"] = a_preds_strict

    a_val_scores = [_architecture_a_continuous_score(r) for r in val_records]
    a_tau_info = select_validation_threshold(val_records, a_val_scores)
    a_tau = float(a_tau_info["selected_threshold"])
    m_a_tuned, a_preds_tuned = _enrich_rates(y_test, a_scores_cont, threshold=a_tau)
    architectures["A_evidence_first_val_tuned"] = {
        "architecture": "Architecture A: Evidence-First (Val-Tuned Threshold)",
        "status": "completed",
        "requires_internal_lm": False,
        "requires_ml_training": False,
        "val_threshold_info": a_tau_info,
        "predict_latency_ms": round(a_lat_ms, 3),
        "peak_tracemalloc_mb": round(a_peak / (1024.0 * 1024.0), 3),
        "test_scores": a_scores_cont,
        **m_a_tuned,
    }
    preds_by_arch["A_evidence_first_val_tuned"] = a_preds_tuned

    # ------------------------------------------------------------------
    # Architecture B: Evidence + Internal Signals (Phase 6 Heuristic)
    # ------------------------------------------------------------------
    tracemalloc.start()
    t0 = time.perf_counter()
    b_scores_test = [_fval(r, "heuristic_raw_score", 0.5) for r in test_records]
    b_scores_val = [_fval(r, "heuristic_raw_score", 0.5) for r in val_records]
    b_lat_ms = (time.perf_counter() - t0) * 1000.0
    _, b_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    m_b_def, b_preds_def = _enrich_rates(y_test, b_scores_test, threshold=0.5)
    architectures["B_heuristic_default"] = {
        "architecture": "Architecture B: Evidence + Internal (Phase 6 Heuristic @0.50)",
        "status": "completed",
        "requires_internal_lm": True,
        "requires_ml_training": False,
        "predict_latency_ms": round(b_lat_ms, 3),
        "peak_tracemalloc_mb": round(b_peak / (1024.0 * 1024.0), 3),
        "test_scores": b_scores_test,
        **m_b_def,
    }
    preds_by_arch["B_heuristic_default"] = b_preds_def

    b_tau_info = select_validation_threshold(val_records, b_scores_val)
    b_tau = float(b_tau_info["selected_threshold"])
    m_b_tuned, b_preds_tuned = _enrich_rates(y_test, b_scores_test, threshold=b_tau)
    architectures["B_heuristic_val_tuned"] = {
        "architecture": "Architecture B: Evidence + Internal (Heuristic @Val-Tuned)",
        "status": "completed",
        "requires_internal_lm": True,
        "requires_ml_training": False,
        "val_threshold_info": b_tau_info,
        "predict_latency_ms": round(b_lat_ms, 3),
        "peak_tracemalloc_mb": round(b_peak / (1024.0 * 1024.0), 3),
        "test_scores": b_scores_test,
        **m_b_tuned,
    }
    preds_by_arch["B_heuristic_val_tuned"] = b_preds_tuned

    # ------------------------------------------------------------------
    # Architecture C: Full Multi-Signal ML + Calibration Comparison
    # ------------------------------------------------------------------
    _, tr_norm, val_norm, te_norm = fit_and_transform_splits(train_records, val_records, test_records)
    calibration_comparison: dict[str, Any] = {}

    for mtype, label in (
        ("logistic_regression", "C_ml_logreg"),
        ("random_forest", "C_ml_random_forest"),
        ("gradient_boosting", "C_ml_gradient_boosting"),
    ):
        tracemalloc.start()
        t0 = time.perf_counter()
        clf = RiskMetaClassifier(
            model_type=mtype,
            feature_names=FEATURE_NAMES,
            random_state=random_state,
        )
        clf.fit(tr_norm, y_train)
        raw_test = clf.predict_raw_scores(te_norm)
        c_lat_ms = (time.perf_counter() - t0) * 1000.0
        _, c_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        m_raw, preds_raw = _enrich_rates(y_test, raw_test, threshold=0.5)
        architectures[f"{label}_uncalibrated"] = {
            "architecture": f"Architecture C ({mtype}, Uncalibrated)",
            "status": "completed",
            "requires_internal_lm": True,
            "requires_ml_training": True,
            "is_calibrated": False,
            "predict_latency_ms": round(c_lat_ms, 3),
            "peak_tracemalloc_mb": round(c_peak / (1024.0 * 1024.0), 3),
            "test_scores": raw_test,
            **m_raw,
        }
        preds_by_arch[f"{label}_uncalibrated"] = preds_raw

        # Run formal Calibration Comparison strictly fitting on val_norm for Logistic Regression
        if mtype == "logistic_regression" and val_norm and len(set(y_val)) >= 2:
            raw_val = clf.predict_raw_scores(val_norm)
            val_uncal_m, _ = _enrich_rates(y_val, raw_val, threshold=0.5)
            calibration_comparison["uncalibrated"] = {
                "val": {
                    "brier_score": val_uncal_m.get("brier_score"),
                    "ece": val_uncal_m.get("ece"),
                    "mce": val_uncal_m.get("mce"),
                    "roc_auc": val_uncal_m.get("roc_auc"),
                },
                "test": {
                    "brier_score": m_raw.get("brier_score"),
                    "ece": m_raw.get("ece"),
                    "mce": m_raw.get("mce"),
                    "roc_auc": m_raw.get("roc_auc"),
                    "macro_f1": m_raw.get("macro_f1"),
                },
            }

            # Platt Scaling (rejects negative slope automatically)
            platt = fit_platt_scaling(raw_val, y_val, min_samples=12, require_positive_slope=True)
            if platt.get("is_calibrated"):
                p_val_cal, _ = calibrate_risk_probability(raw_val, platt)
                p_test_cal, _ = calibrate_risk_probability(raw_test, platt)
                vm_p, _ = _enrich_rates(y_val, p_val_cal or raw_val, threshold=0.5)
                tm_p, preds_platt = _enrich_rates(y_test, p_test_cal or raw_test, threshold=0.5)
                calibration_comparison["platt_scaling"] = {
                    "status": "completed",
                    "slope": round(float(platt.get("slope", 0.0)), 4),
                    "val": {
                        "brier_score": vm_p.get("brier_score"),
                        "ece": vm_p.get("ece"),
                        "mce": vm_p.get("mce"),
                        "roc_auc": vm_p.get("roc_auc"),
                    },
                    "test": {
                        "brier_score": tm_p.get("brier_score"),
                        "ece": tm_p.get("ece"),
                        "mce": tm_p.get("mce"),
                        "roc_auc": tm_p.get("roc_auc"),
                        "macro_f1": tm_p.get("macro_f1"),
                    },
                }
                architectures["C_ml_logreg_platt"] = {
                    "architecture": "Architecture C (logreg + Val Platt Calibration)",
                    "status": "completed",
                    "requires_internal_lm": True,
                    "requires_ml_training": True,
                    "is_calibrated": True,
                    "platt_slope": round(float(platt.get("slope", 0.0)), 4),
                    "predict_latency_ms": round(c_lat_ms, 3),
                    "peak_tracemalloc_mb": round(c_peak / (1024.0 * 1024.0), 3),
                    "test_scores": p_test_cal,
                    **tm_p,
                }
                preds_by_arch["C_ml_logreg_platt"] = preds_platt
            else:
                calibration_comparison["platt_scaling"] = {
                    "status": "rejected",
                    "slope": platt.get("slope"),
                    "reason": platt.get("reason"),
                }
                architectures["C_ml_logreg_platt"] = {
                    "architecture": "Architecture C (logreg + Val Platt Calibration)",
                    "status": "unavailable",
                    "is_calibrated": False,
                    "reason": platt.get("reason"),
                }

            # Isotonic Regression (only when val >= 30)
            iso = fit_isotonic_calibration(raw_val, y_val, min_samples=30)
            if iso.get("is_calibrated"):
                i_val_cal, _ = calibrate_risk_probability(raw_val, iso)
                i_test_cal, _ = calibrate_risk_probability(raw_test, iso)
                vm_i, _ = _enrich_rates(y_val, i_val_cal or raw_val, threshold=0.5)
                tm_i, preds_iso = _enrich_rates(y_test, i_test_cal or raw_test, threshold=0.5)
                calibration_comparison["isotonic_regression"] = {
                    "status": "completed",
                    "val": {
                        "brier_score": vm_i.get("brier_score"),
                        "ece": vm_i.get("ece"),
                        "mce": vm_i.get("mce"),
                        "roc_auc": vm_i.get("roc_auc"),
                    },
                    "test": {
                        "brier_score": tm_i.get("brier_score"),
                        "ece": tm_i.get("ece"),
                        "mce": tm_i.get("mce"),
                        "roc_auc": tm_i.get("roc_auc"),
                        "macro_f1": tm_i.get("macro_f1"),
                    },
                }
                architectures["C_ml_logreg_isotonic"] = {
                    "architecture": "Architecture C (logreg + Val Isotonic Calibration)",
                    "status": "completed",
                    "requires_internal_lm": True,
                    "requires_ml_training": True,
                    "is_calibrated": True,
                    "predict_latency_ms": round(c_lat_ms, 3),
                    "peak_tracemalloc_mb": round(c_peak / (1024.0 * 1024.0), 3),
                    "test_scores": i_test_cal,
                    **tm_i,
                }
                preds_by_arch["C_ml_logreg_isotonic"] = preds_iso
            else:
                calibration_comparison["isotonic_regression"] = {
                    "status": "unavailable",
                    "reason": iso.get("reason"),
                }

    # ------------------------------------------------------------------
    # Grouped Bootstrap CIs & Paired McNemar / Delta Tests (Clustered by group_id)
    # ------------------------------------------------------------------
    grouped_cis: dict[str, Any] = {}
    for arch_key, arch_preds in preds_by_arch.items():
        grouped_cis[arch_key] = {
            "accuracy_ci": grouped_bootstrap_metric_ci(
                y_test, arch_preds, g_test, metric_name="accuracy", n_bootstrap=n_bootstrap, seed=random_state
            ),
            "macro_f1_ci": grouped_bootstrap_metric_ci(
                y_test, arch_preds, g_test, metric_name="macro_f1", n_bootstrap=n_bootstrap, seed=random_state
            ),
        }

    paired_tests: list[dict[str, Any]] = []
    comparison_pairs = [
        ("A_evidence_first_strict", "B_heuristic_default", "Arch A (Strict) vs Arch B (Heuristic 0.5)"),
        ("A_evidence_first_val_tuned", "B_heuristic_val_tuned", "Arch A (Val-Tuned) vs Arch B (Heuristic Val-Tuned)"),
        ("A_evidence_first_strict", "C_ml_logreg_uncalibrated", "Arch A (Strict) vs Arch C (ML LogReg Raw)"),
        ("A_evidence_first_val_tuned", "C_ml_logreg_uncalibrated", "Arch A (Val-Tuned) vs Arch C (ML LogReg Raw)"),
        ("B_heuristic_default", "C_ml_logreg_uncalibrated", "Arch B (Heuristic) vs Arch C (ML LogReg Raw)"),
    ]
    if "C_ml_logreg_platt" in preds_by_arch:
        comparison_pairs.append(("A_evidence_first_val_tuned", "C_ml_logreg_platt", "Arch A (Val-Tuned) vs Arch C (LogReg+Platt)"))

    for ka, kb, desc in comparison_pairs:
        if ka in preds_by_arch and kb in preds_by_arch:
            paired_tests.append({
                "comparison": desc,
                "mcnemar": mcnemar_paired_test(
                    y_test, preds_by_arch[ka], preds_by_arch[kb], model_a_name=ka, model_b_name=kb
                ),
                "grouped_macro_f1_delta": grouped_paired_bootstrap_delta(
                    y_test, preds_by_arch[ka], preds_by_arch[kb], g_test, metric_name="macro_f1", n_bootstrap=n_bootstrap, seed=random_state
                ),
            })

    return {
        "status": "completed",
        "split_sizes": {
            "train": len(train_records),
            "val": len(val_records),
            "test": len(test_records),
            "unique_test_groups": len({str(g) for g in g_test}),
        },
        "architectures": architectures,
        "calibration_comparison": calibration_comparison,
        "grouped_bootstrap_cis": grouped_cis,
        "paired_comparisons": paired_tests,
    }
