"""
Systematic Phase 8 Ablation Study runner (Configurations A–G) on identical
leakage-free splits, plus grouped cross-validation classifier stability checks.

Configurations (Section 9):
  A: Evidence and retrieval features only
  B: NLI and claim-verification features only
  C: Internal model signals only (marked unavailable if offline/disabled)
  D: Heuristic risk score only
  E: Evidence + NLI features
  F: Evidence + NLI + internal signals
  G: All available compatible features (calibrated on val when valid)
"""

import time
import tracemalloc
from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedKFold

from evaluation.research.baselines import (
    INTERNAL_ONLY_COLS,
    NLI_ONLY_COLS,
    RETRIEVAL_ONLY_COLS,
    _fit_and_eval_subset_model,
    _has_real_internal_signals,
    fit_and_transform_splits,
)
from evaluation.research.metrics import compute_classification_metrics
from verification.risk.feature_extractor import FEATURE_GROUPS, FEATURE_NAMES
from verification.risk.meta_classifier import RiskMetaClassifier

EVIDENCE_RETRIEVAL_COLS = RETRIEVAL_ONLY_COLS
NLI_CLAIM_VERIF_COLS = (
    NLI_ONLY_COLS
    + FEATURE_GROUPS["consistency"]
)
EVIDENCE_PLUS_NLI_COLS = FEATURE_GROUPS["evidence_nli"]
EVIDENCE_NLI_INTERNAL_COLS = FEATURE_GROUPS["evidence_nli"] + FEATURE_GROUPS["internal_signals"]

PHASE8_ABLATION_CONFIGS: dict[str, tuple[str, tuple[str, ...], str]] = {
    "A_evidence_retrieval_only": (
        "A: Evidence & Retrieval Only",
        EVIDENCE_RETRIEVAL_COLS,
        "logistic_regression",
    ),
    "B_nli_claim_verification_only": (
        "B: NLI & Claim Verification Only",
        NLI_CLAIM_VERIF_COLS,
        "logistic_regression",
    ),
    "C_internal_signals_only": (
        "C: Internal Model Signals Only",
        INTERNAL_ONLY_COLS,
        "logistic_regression",
    ),
    "D_heuristic_risk_only": (
        "D: Heuristic Risk Aggregator Only",
        ("heuristic_raw_score",),
        "heuristic",
    ),
    "E_evidence_plus_nli": (
        "E: Evidence + NLI",
        EVIDENCE_PLUS_NLI_COLS,
        "logistic_regression",
    ),
    "F_evidence_nli_internal": (
        "F: Evidence + NLI + Internal Signals",
        EVIDENCE_NLI_INTERNAL_COLS,
        "logistic_regression",
    ),
    "G_all_available_features": (
        "G: All Available Compatible Features",
        FEATURE_NAMES,
        "logistic_regression",
    ),
}


def run_ablation_configurations(
    dataset_name: str,
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    split_strategy: str = "leakage_free_split",
    random_state: int = 42,
) -> dict[str, Any]:
    """Run all configurations A–G using identical train/val/test partitions."""
    if not test_records:
        return {"status": "unavailable", "reason": "Empty test partition."}

    y_test = [int(r["label"]) for r in test_records]
    internal_avail = _has_real_internal_signals(train_records) and _has_real_internal_signals(test_records)

    experiments: dict[str, Any] = {}
    for cfg_key, (label, cols, mtype) in PHASE8_ABLATION_CONFIGS.items():
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        t0 = time.perf_counter()

        if cfg_key == "C_internal_signals_only" and not internal_avail:
            res: dict[str, Any] = {
                "experiment": cfg_key,
                "label": label,
                "dataset": dataset_name,
                "n_train": len(train_records),
                "n_val": len(val_records),
                "n_test": len(test_records),
                "split_strategy": split_strategy,
                "features_used": list(cols),
                "status": "unavailable",
                "reason": "Internal signals unavailable offline or disabled; cannot evaluate signal contribution.",
            }
        elif mtype == "heuristic":
            heur_scores = [float(r.get("heuristic_raw_score", 0.5)) for r in test_records]
            metrics = compute_classification_metrics(y_test, heur_scores, threshold=0.5)
            res = {
                "experiment": cfg_key,
                "label": label,
                "dataset": dataset_name,
                "n_train": len(train_records),
                "n_val": len(val_records),
                "n_test": len(test_records),
                "split_strategy": split_strategy,
                "features_used": ["heuristic_raw_score"],
                "is_calibrated": False,
                "status": "completed",
                **metrics,
            }
        else:
            apply_cal = cfg_key == "G_all_available_features"
            fitted = _fit_and_eval_subset_model(
                name=label,
                model_type=mtype,
                feature_subset=cols,
                train_records=train_records,
                val_records=val_records,
                test_records=test_records,
                random_state=random_state,
                apply_calibration=apply_cal,
            )
            res = {
                "experiment": cfg_key,
                "label": label,
                "dataset": dataset_name,
                "n_train": len(train_records),
                "n_val": len(val_records),
                "n_test": len(test_records),
                "split_strategy": split_strategy,
                **fitted,
            }
            if cfg_key == "F_evidence_nli_internal" and not internal_avail and res.get("status") == "completed":
                res["note"] = "Internal signals unavailable offline; F equals E + missingness flags only."

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        res["runtime_ms"] = elapsed_ms
        res["peak_memory_mb"] = round(peak_bytes / (1024.0 * 1024.0), 4)
        experiments[cfg_key] = res

    def _delta_block(comp_key: str, base_key: str) -> dict[str, Any]:
        c_m = experiments.get(comp_key) or {}
        b_m = experiments.get(base_key) or {}
        if c_m.get("status") != "completed" or b_m.get("status") != "completed":
            return {"status": "unavailable"}
        out_d: dict[str, Any] = {"status": "completed"}
        for metric_k in ("accuracy", "macro_f1", "balanced_accuracy", "roc_auc", "brier_score", "ece"):
            vc, vb = c_m.get(metric_k), b_m.get(metric_k)
            if isinstance(vc, (int, float)) and isinstance(vb, (int, float)):
                out_d[f"delta_{metric_k}"] = round(float(vc) - float(vb), 4)
            else:
                out_d[f"delta_{metric_k}"] = None
        return out_d

    return {
        "status": "completed",
        "dataset": dataset_name,
        "split_strategy": split_strategy,
        "internal_signals_available": internal_avail,
        "incremental_gains": {
            "F_minus_E_internal_on_evidence_nli": _delta_block("F_evidence_nli_internal", "E_evidence_plus_nli"),
            "G_minus_E_all_vs_evidence_nli": _delta_block("G_all_available_features", "E_evidence_plus_nli"),
        },
        "experiments": experiments,
    }


def evaluate_cross_validation_stability(
    records: list[dict[str, Any]],
    model_types: tuple[str, ...] = ("logistic_regression", "random_forest", "gradient_boosting"),
    n_splits: int = 3,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Evaluate classifier stability via grouped (or stratified fallback) K-Fold CV
    using strictly train-fold normalization inside each fold.
    """
    labeled = [r for r in records if r.get("label") is not None]
    n = len(labeled)
    if n < max(6, n_splits * 2):
        return {
            "status": "unavailable",
            "reason": f"Dataset has {n} labeled sample(s); need >= {max(6, n_splits * 2)} for {n_splits}-fold CV.",
        }

    labels = [int(r["label"]) for r in labeled]
    if len(set(labels)) < 2:
        return {"status": "unavailable", "reason": "Only one class present in labeled records."}

    groups = [str(r.get("group_id") or r.get("record_id") or i) for i, r in enumerate(labeled)]
    unique_groups = len(set(groups))
    use_group = unique_groups >= n_splits

    if use_group:
        splitter = GroupKFold(n_splits=n_splits)
        folds = list(splitter.split(labeled, labels, groups))
        strategy = f"GroupKFold(n_splits={n_splits})"
    else:
        min_cls = min(labels.count(0), labels.count(1))
        actual_splits = max(2, min(n_splits, min_cls))
        if actual_splits < 2:
            return {"status": "unavailable", "reason": "Insufficient minority-class examples for stratified CV."}
        splitter_s = StratifiedKFold(n_splits=actual_splits, shuffle=True, random_state=random_state)
        folds = list(splitter_s.split(labeled, labels))
        strategy = f"StratifiedKFold(n_splits={actual_splits})"

    summary: dict[str, Any] = {}
    for mtype in model_types:
        fold_accs: list[float] = []
        fold_f1s: list[float] = []
        skipped_folds = 0
        for tr_idx, te_idx in folds:
            tr_recs = [labeled[i] for i in tr_idx]
            te_recs = [labeled[i] for i in te_idx]
            y_tr = [int(r["label"]) for r in tr_recs]
            y_te = [int(r["label"]) for r in te_recs]
            if len(set(y_tr)) < 2:
                skipped_folds += 1
                continue
            _, tr_norm, _, te_norm = fit_and_transform_splits(tr_recs, [], te_recs)
            clf = RiskMetaClassifier(model_type=mtype, feature_names=FEATURE_NAMES, random_state=random_state)
            clf.fit(tr_norm, y_tr)
            scores = clf.predict_raw_scores(te_norm)
            m = compute_classification_metrics(y_te, scores, threshold=0.5)
            if m.get("accuracy") is not None:
                fold_accs.append(float(m["accuracy"]))
            if m.get("macro_f1") is not None:
                fold_f1s.append(float(m["macro_f1"]))

        if fold_accs:
            summary[mtype] = {
                "folds_evaluated": len(fold_accs),
                "skipped_single_class_folds": skipped_folds,
                "accuracy_mean": round(float(np.mean(fold_accs)), 4),
                "accuracy_std": round(float(np.std(fold_accs)), 4),
                "macro_f1_mean": round(float(np.mean(fold_f1s)), 4) if fold_f1s else None,
                "macro_f1_std": round(float(np.std(fold_f1s)), 4) if fold_f1s else None,
            }
        else:
            summary[mtype] = {"status": "unavailable", "reason": "All CV folds lacked both classes."}

    return {
        "status": "completed",
        "cv_strategy": strategy,
        "total_labeled_samples": n,
        "models": summary,
    }
