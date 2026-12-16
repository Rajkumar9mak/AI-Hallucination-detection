"""
Comprehensive metric suite for Phase 8 research evaluations.

Extends existing claim, retrieval, and Phase 6 statistical evaluators with:
  - Balanced accuracy, Macro F1, Weighted F1, MCC
  - Brier score, ECE, MCE, reliability diagram
  - Mean Average Precision (MAP), Recall@K, Precision@K, MRR, nDCG@K
  - Claim extraction precision/recall & 5-level operational breakdown
Returns ``None`` (never fake zeros) whenever a metric is undefined on the
supplied annotations or single-class labels.
"""

from typing import Any, Optional

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
)

from config.settings import Verdict
from evaluation.claim_metrics import macro_f1 as compute_verdict_macro_f1
from evaluation.retrieval_metrics import (
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from verification.risk.evaluation import evaluate_risk_predictions


def compute_ece_and_mce(
    probs: list[float],
    y_true: list[int],
    n_bins: int = 5,
) -> tuple[Optional[float], Optional[float]]:
    """Compute Expected Calibration Error (ECE) and Maximum Calibration Error (MCE)."""
    if not probs or len(probs) != len(y_true):
        return None, None
    p = np.clip(np.array(probs, dtype=np.float64), 0.0, 1.0)
    y = np.array(y_true, dtype=np.float64)
    n = len(y)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p >= bins[i]) & (p <= bins[i + 1])
        else:
            mask = (p >= bins[i]) & (p < bins[i + 1])
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        diff = abs(float(y[mask].mean()) - float(p[mask].mean()))
        ece += (cnt / n) * diff
        if diff > mce:
            mce = diff
    return round(float(ece), 4), round(float(mce), 4)


def compute_classification_metrics(
    y_true: list[int],
    pred_scores: list[float],
    threshold: float = 0.5,
    positive_class_definition: str = "1 = Hallucinated / Contradicted, 0 = Faithful / Supported",
) -> dict[str, Any]:
    """Compute binary classification & calibration metrics, leaving undefined metrics as None."""
    base = evaluate_risk_predictions(y_true, pred_scores, threshold=threshold)
    if base.get("status") != "completed":
        base["positive_class_definition"] = positive_class_definition
        return base

    y = np.array(y_true, dtype=np.int64)
    preds = (np.array(pred_scores, dtype=np.float64) >= threshold).astype(np.int64)
    has_both = len(set(y.tolist())) >= 2

    macro = round(float(f1_score(y, preds, average="macro", zero_division=0)), 4)
    weighted = round(float(f1_score(y, preds, average="weighted", zero_division=0)), 4)
    bal_acc = round(float(balanced_accuracy_score(y, preds)), 4) if has_both else None

    if has_both and len(set(preds.tolist())) >= 2:
        mcc = round(float(matthews_corrcoef(y, preds)), 4)
    else:
        mcc = 0.0 if has_both else None

    ece, mce = compute_ece_and_mce(pred_scores, y_true)
    cal = dict(base.get("calibration") or {})
    if cal and "ece" in cal and cal["ece"] is None:
        cal["ece"] = ece
    cal["mce"] = mce

    return {
        **base,
        "positive_class_definition": positive_class_definition,
        "macro_f1": macro,
        "weighted_f1": weighted,
        "balanced_accuracy": bal_acc,
        "mcc": mcc,
        "calibration": cal,
        "brier_score": cal.get("brier_score"),
        "ece": cal.get("ece"),
        "mce": mce,
    }


def compute_average_precision_single(retrieved_ids: list[str], relevant_ids: list[str]) -> Optional[float]:
    """Compute Average Precision for one retrieval query; None if relevant_ids is empty."""
    if not relevant_ids:
        return None
    rel_set = set(relevant_ids)
    hits = 0
    prec_sum = 0.0
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in rel_set:
            hits += 1
            prec_sum += hits / rank
    return prec_sum / len(rel_set)


def compute_retrieval_suite(
    queries_retrieved: list[list[str]],
    queries_relevant: list[list[str]],
    k_values: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, Any]:
    """
    Evaluate retrieval across queries when ground-truth ``relevant_ids`` are annotated.
    Returns ``status='unavailable'`` with ``None`` metrics if no ground-truth exists.
    """
    valid_pairs = [(r, rel) for r, rel in zip(queries_retrieved, queries_relevant) if rel]
    if not valid_pairs:
        return {
            "status": "unavailable",
            "reason": "Dataset does not contain chunk/passage-level ground-truth relevant IDs.",
            "evaluated_queries": 0,
            "mrr": None,
            "map": None,
        }

    mrr_vals = [mean_reciprocal_rank(r, rel) for r, rel in valid_pairs]
    ap_vals = [ap for r, rel in valid_pairs if (ap := compute_average_precision_single(r, rel)) is not None]

    out: dict[str, Any] = {
        "status": "completed",
        "evaluated_queries": len(valid_pairs),
        "mrr": round(sum(mrr_vals) / len(mrr_vals), 4),
        "map": round(sum(ap_vals) / len(ap_vals), 4) if ap_vals else None,
    }
    for k in k_values:
        out[f"recall@{k}"] = round(sum(recall_at_k(r, rel, k) for r, rel in valid_pairs) / len(valid_pairs), 4)
        out[f"precision@{k}"] = round(sum(precision_at_k(r, rel, k) for r, rel in valid_pairs) / len(valid_pairs), 4)
        out[f"ndcg@{k}"] = round(sum(ndcg_at_k(r, rel, k) for r, rel in valid_pairs) / len(valid_pairs), 4)
    return out


def compute_claim_level_suite(
    records: list[dict[str, Any]],
    extracted_claims_key: str = "all_claim_verdicts",
) -> dict[str, Any]:
    """
    Compute operational claim verification accuracy, evidence coverage, unsupported
    rate, and contradiction rate separately from binary hallucination risk.
    Optional extraction precision/recall is computed only if ``reference_claims`` exist.
    """
    all_verdicts = []
    cov_vals = []
    pred_labels = []
    gt_labels = []

    ext_tp = ext_fp = ext_fn = 0
    has_ext_refs = False

    for rec in records:
        verdicts = rec.get(extracted_claims_key) or []
        all_verdicts.extend(verdicts)
        for v in verdicts:
            c = v.get("evidence_coverage")
            if isinstance(c, (int, float)):
                cov_vals.append(float(c))

        gt_v = rec.get("target_verdict")
        pred_v = rec.get("predicted_verdict")
        if gt_v and pred_v:
            gt_labels.append(gt_v)
            pred_labels.append(pred_v)

        if isinstance(rec.get("reference_claims"), list):
            has_ext_refs = True
            ref_set = {str(x).strip().lower() for x in rec["reference_claims"] if str(x).strip()}
            ext_set = {str(v.get("claim_text", "")).strip().lower() for v in verdicts if v.get("claim_text")}
            ext_tp += len(ref_set & ext_set)
            ext_fp += len(ext_set - ref_set)
            ext_fn += len(ref_set - ext_set)

    total_v = len(all_verdicts)
    if total_v == 0:
        return {"status": "unavailable", "total_claims": 0}

    n_sup = sum(1 for v in all_verdicts if v.get("verdict") == Verdict.SUPPORTED)
    n_con = sum(1 for v in all_verdicts if v.get("verdict") == Verdict.CONTRADICTED)
    n_ins = sum(1 for v in all_verdicts if v.get("verdict") in (Verdict.INSUFFICIENT, Verdict.NOT_VERIFIABLE))
    n_part = sum(1 for v in all_verdicts if v.get("verdict") == Verdict.PARTIALLY_SUPPORTED)

    verdict_acc = (
        round(sum(1 for g, p in zip(gt_labels, pred_labels) if g == p) / len(gt_labels), 4)
        if gt_labels
        else None
    )
    verdict_macro = compute_verdict_macro_f1(pred_labels, gt_labels) if gt_labels else None

    ext_prec = round(ext_tp / (ext_tp + ext_fp), 4) if has_ext_refs and (ext_tp + ext_fp) > 0 else None
    ext_rec = round(ext_tp / (ext_tp + ext_fn), 4) if has_ext_refs and (ext_tp + ext_fn) > 0 else None

    return {
        "status": "completed",
        "total_claims": total_v,
        "claim_verification_accuracy": verdict_acc,
        "claim_macro_f1": verdict_macro.get("macro_f1") if verdict_macro else None,
        "evidence_coverage_mean": round(sum(cov_vals) / len(cov_vals), 4) if cov_vals else None,
        "supported_rate": round(n_sup / total_v, 4),
        "contradiction_detection_rate": round(n_con / total_v, 4),
        "partially_supported_rate": round(n_part / total_v, 4),
        "unsupported_claim_rate": round(n_ins / total_v, 4),
        "claim_extraction_precision": ext_prec,
        "claim_extraction_recall": ext_rec,
    }
