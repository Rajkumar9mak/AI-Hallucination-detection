"""
Statistical evaluation suite for Phase 6 hallucination risk models.

Computes classification metrics, calibration metrics, error rates (FPR/FNR),
per-class performance, and claim-type breakdowns while distinguishing unavailable
metrics (``None``, e.g., single-class ROC-AUC) from true zero values.
"""

from typing import Any, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from verification.risk.calibration import evaluate_calibration


def evaluate_risk_predictions(
    y_true: list[int],
    pred_scores: list[float],
    threshold: float = 0.5,
    claim_types: Optional[list[list[str]]] = None,
) -> dict[str, Any]:
    """
    Evaluate binary hallucination risk predictions (1 = hallucinated/unfaithful, 0 = faithful).
    """
    if not y_true or len(y_true) != len(pred_scores):
        return {
            "status": "unavailable",
            "reason": "Empty or mismatched predictions and labels.",
            "n_samples": 0,
        }

    y = np.array([int(v) for v in y_true], dtype=np.int64)
    scores = np.array([float(s) for s in pred_scores], dtype=np.float64)
    preds = (scores >= threshold).astype(np.int64)

    classes_present = sorted(set(y.tolist()))
    has_both_classes = len(classes_present) >= 2

    acc = round(float(accuracy_score(y, preds)), 4)
    prec = round(float(precision_score(y, preds, zero_division=0)), 4)
    rec = round(float(recall_score(y, preds, zero_division=0)), 4)
    f1 = round(float(f1_score(y, preds, zero_division=0)), 4)

    roc_auc = round(float(roc_auc_score(y, scores)), 4) if has_both_classes else None
    pr_auc = round(float(average_precision_score(y, scores)), 4) if has_both_classes else None

    cm = confusion_matrix(y, preds, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    fpr = round(fp / (fp + tn), 4) if (fp + tn) > 0 else None
    fnr = round(fn / (fn + tp), 4) if (fn + tp) > 0 else None

    per_class = {
        "faithful (0)": {
            "support": tn + fp,
            "precision": round(tn / (tn + fn), 4) if (tn + fn) > 0 else 0.0,
            "recall": round(tn / (tn + fp), 4) if (tn + fp) > 0 else 0.0,
        },
        "hallucinated (1)": {
            "support": tp + fn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        },
    }

    cal_metrics = evaluate_calibration(scores.tolist(), y.tolist())

    by_claim_type: dict[str, dict[str, Any]] = {}
    if claim_types and len(claim_types) == len(y_true):
        grouped_idx: dict[str, list[int]] = {}
        for idx, ctypes in enumerate(claim_types):
            for ct in (ctypes or ["general"]):
                grouped_idx.setdefault(ct, []).append(idx)
        for ct, idxs in sorted(grouped_idx.items()):
            sub_y = y[idxs]
            sub_p = preds[idxs]
            by_claim_type[ct] = {
                "count": len(idxs),
                "accuracy": round(float(accuracy_score(sub_y, sub_p)), 4),
                "f1": round(float(f1_score(sub_y, sub_p, zero_division=0)), 4),
            }

    return {
        "status": "completed",
        "n_samples": len(y),
        "classes_present": classes_present,
        "single_class_note": None if has_both_classes else "Only one label class present; ROC-AUC and PR-AUC unavailable (None).",
        "threshold": threshold,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "fpr": fpr,
        "fnr": fnr,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "per_class": per_class,
        "calibration": cal_metrics,
        "calibration_curve": cal_metrics.get("reliability_diagram", []),
        "by_claim_type": by_claim_type,
    }

