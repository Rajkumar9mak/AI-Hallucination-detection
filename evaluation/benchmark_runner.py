"""
Benchmark execution runner for FEVER and RAGTruth datasets.

Provides empirical evaluation pipelines to benchmark claim verification
accuracy on FEVER and hallucination detection fidelity on RAGTruth.
"""

from datetime import datetime, timezone
import time
import logging
from pathlib import Path
from typing import Optional

from config.settings import Verdict, DATA_DIR
from evaluation.datasets import (
    FEVER_LABEL_MAP,
    get_dataset_metadata,
    load_fever_subset,
    load_ragtruth_subset,
)
from evaluation.claim_metrics import macro_f1
from verification.verdict_mapper import verify_all_claims
from verification.claim_extractor import extract_claims

logger = logging.getLogger(__name__)

DATASETS_DIR = DATA_DIR / "datasets"


def _compute_binary_detection_metrics(
    y_true: list[bool],
    y_pred: list[bool],
) -> dict:
    """Compute binary classification metrics (Positive = has_hallucination)."""
    total = len(y_true)
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt and yp)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if not yt and yp)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt and not yp)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if not yt and not yp)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / total if total > 0 else 0.0

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "confusion_counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def run_fever_benchmark(
    samples: Optional[list[dict]] = None,
    dataset_path: Optional[Path] = None,
    max_samples: Optional[int] = None,
    nli_model_name: str = "cross-encoder/nli-deberta-v3-base",
    nli_device: str = "cpu",
    entailment_threshold: float = 0.7,
    contradiction_threshold: float = 0.7,
    allow_fallback: bool = False,
) -> dict:
    """
    Run empirical claim verification benchmark on FEVER dataset.

    Explicitly records verifier identity, thresholds, dataset version, and failures.
    Distinguishes missing datasets and verifier errors from valid zero-valued metrics.
    """
    timestamp = datetime.now(timezone.utc).isoformat()
    thresholds = {
        "entailment_threshold": entailment_threshold,
        "contradiction_threshold": contradiction_threshold,
    }
    retrieval_settings = {
        "mode": "oracle_evidence_provided",
        "method": None,
        "top_k": None,
    }

    if samples is None:
        resolved_path = dataset_path or (DATASETS_DIR / "fever_subset.jsonl")
        ds_meta = get_dataset_metadata("FEVER", resolved_path, label_mapping=FEVER_LABEL_MAP)
        if not ds_meta["exists"]:
            return {
                "status": "missing_dataset",
                "error": f"FEVER dataset file not found: {ds_meta['dataset_path']}",
                "dataset": "FEVER",
                "dataset_version": None,
                "dataset_path": ds_meta["dataset_path"],
                "total_samples": 0,
                "label_mapping": FEVER_LABEL_MAP,
                "verifier_requested": nli_model_name,
                "verifier_used": None,
                "is_fallback": False,
                "thresholds": thresholds,
                "retrieval_settings": retrieval_settings,
                "timestamp": timestamp,
            }
        samples = load_fever_subset(resolved_path, max_samples=max_samples)
    else:
        ds_meta = get_dataset_metadata("FEVER", None, label_mapping=FEVER_LABEL_MAP)

    if not samples:
        return {
            "status": "empty_dataset",
            "error": "No FEVER samples available for evaluation.",
            "dataset": "FEVER",
            "dataset_version": ds_meta["dataset_version"],
            "dataset_path": ds_meta["dataset_path"],
            "total_samples": 0,
            "label_mapping": FEVER_LABEL_MAP,
            "verifier_requested": nli_model_name,
            "verifier_used": None,
            "is_fallback": False,
            "thresholds": thresholds,
            "retrieval_settings": retrieval_settings,
            "timestamp": timestamp,
        }

    start_time = time.time()
    results = []
    y_true = []
    y_pred = []
    errors: list[str] = []
    verifier_used = nli_model_name
    is_fallback = False

    labels_order = [Verdict.SUPPORTED, Verdict.CONTRADICTED, Verdict.INSUFFICIENT]
    conf_matrix = {
        actual: {pred: 0 for pred in labels_order}
        for actual in labels_order
    }

    for idx, sample in enumerate(samples):
        claim_text = sample["claim"]
        evidence_text = sample["evidence"]
        expected_label = sample["label"]

        ev_chunk = [{
            "chunk_id": f"ev_{idx}",
            "source_name": "fever_evidence",
            "page_number": 1,
            "text": evidence_text,
        }]

        verif = verify_all_claims(
            claims=[{"claim_id": f"c_{idx}", "claim_text": claim_text}],
            evidence_chunks=ev_chunk,
            nli_model_name=nli_model_name,
            nli_device=nli_device,
            entailment_threshold=entailment_threshold,
            contradiction_threshold=contradiction_threshold,
            allow_fallback=allow_fallback,
            enable_five_level=False,
        )

        verifier_used = verif.get("verifier_used", nli_model_name)
        is_fallback = is_fallback or bool(verif.get("is_fallback", False))
        if verif.get("errors"):
            for err in verif["errors"]:
                if err not in errors:
                    errors.append(err)

        if verif.get("verification_status") == "error":
            elapsed_s = time.time() - start_time
            return {
                "status": "failed",
                "error": "; ".join(errors) or "NLI verification failed.",
                "dataset": "FEVER",
                "dataset_version": ds_meta["dataset_version"],
                "dataset_path": ds_meta["dataset_path"],
                "total_samples": len(samples),
                "label_mapping": FEVER_LABEL_MAP,
                "verifier_requested": nli_model_name,
                "verifier_used": verifier_used,
                "is_fallback": is_fallback,
                "thresholds": thresholds,
                "retrieval_settings": retrieval_settings,
                "timestamp": timestamp,
                "elapsed_seconds": round(elapsed_s, 2),
            }

        pred_entry = verif["verdicts"][0]
        pred_verdict = pred_entry["verdict"]

        y_true.append(expected_label)
        y_pred.append(pred_verdict)
        if expected_label in conf_matrix and pred_verdict in conf_matrix[expected_label]:
            conf_matrix[expected_label][pred_verdict] += 1

        is_correct = (expected_label == pred_verdict)
        results.append({
            "id": sample.get("id", f"sample_{idx}"),
            "claim": claim_text,
            "evidence": evidence_text,
            "ground_truth": expected_label,
            "predicted_verdict": pred_verdict,
            "correct": is_correct,
            "verifier": pred_entry.get("verifier"),
            "is_fallback": pred_entry.get("is_fallback", False),
            "nli_label": pred_entry.get("aggregate_nli_label", ""),
        })

    elapsed_s = time.time() - start_time
    total = len(y_true)
    correct_count = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    accuracy = correct_count / total if total > 0 else 0.0

    macro_scores = macro_f1(y_pred, y_true)

    return {
        "status": "completed",
        "dataset": "FEVER",
        "dataset_version": ds_meta["dataset_version"],
        "dataset_path": ds_meta["dataset_path"],
        "total_samples": total,
        "correct_predictions": correct_count,
        "accuracy": round(accuracy, 4),
        "macro_precision": macro_scores["macro_precision"],
        "macro_recall": macro_scores["macro_recall"],
        "macro_f1": macro_scores["macro_f1"],
        "per_class_metrics": macro_scores["per_label"],
        "confusion_matrix": conf_matrix,
        "labels_order": labels_order,
        "label_mapping": FEVER_LABEL_MAP,
        "verifier_requested": nli_model_name,
        "verifier_used": verifier_used,
        "is_fallback": is_fallback,
        "thresholds": thresholds,
        "retrieval_settings": retrieval_settings,
        "timestamp": timestamp,
        "sample_results": results,
        "elapsed_seconds": round(elapsed_s, 2),
    }


_RAGTRUTH_RULE_DOCS = {
    "contradicted_only": (
        "Counts a response as hallucinated ONLY if at least one extracted claim is "
        "Contradicted by source_context. Preserves the principle that Insufficient Evidence "
        "does not mean false, though ungrounded extrinsic additions that do not directly "
        "conflict with context are not flagged under this rule."
    ),
    "contradicted_or_insufficient": (
        "Counts a response as ungrounded/hallucinated if any claim is Contradicted OR "
        "has Insufficient Evidence relative to RAGTruth's closed source_context. "
        "Justified ONLY for closed-context RAG evaluation where extrinsic claims outside "
        "source_context are annotated as hallucinations; Insufficient Evidence still does "
        "not mean factually false in general."
    ),
}


def run_ragtruth_benchmark(
    samples: Optional[list[dict]] = None,
    dataset_path: Optional[Path] = None,
    max_samples: Optional[int] = None,
    nli_model_name: str = "cross-encoder/nli-deberta-v3-base",
    nli_device: str = "cpu",
    entailment_threshold: float = 0.7,
    contradiction_threshold: float = 0.7,
    allow_fallback: bool = False,
    hallucination_rule: str = "contradicted_only",
) -> dict:
    """
    Run empirical hallucination detection benchmark on RAGTruth dataset.

    Keeps Contradicted and Insufficient Evidence strictly distinct in claim-level
    metrics, and computes response-level detection under both ``contradicted_only``
    and ``contradicted_or_insufficient`` policies with explicit justification.
    """
    if hallucination_rule not in _RAGTRUTH_RULE_DOCS:
        raise ValueError(
            f"Invalid hallucination_rule '{hallucination_rule}'. "
            f"Choose from: {', '.join(_RAGTRUTH_RULE_DOCS.keys())}"
        )

    timestamp = datetime.now(timezone.utc).isoformat()
    label_mapping = {
        "has_hallucination=true": "Response contains annotated hallucinated span(s)",
        "has_hallucination=false": "Response is faithful to source_context",
        "active_aggregation_rule": hallucination_rule,
    }
    thresholds = {
        "entailment_threshold": entailment_threshold,
        "contradiction_threshold": contradiction_threshold,
    }
    retrieval_settings = {
        "mode": "oracle_source_context_provided",
        "method": None,
        "top_k": None,
    }

    if samples is None:
        resolved_path = dataset_path or (DATASETS_DIR / "ragtruth_subset.jsonl")
        ds_meta = get_dataset_metadata("RAGTruth", resolved_path, label_mapping=label_mapping)
        if not ds_meta["exists"]:
            return {
                "status": "missing_dataset",
                "error": f"RAGTruth dataset file not found: {ds_meta['dataset_path']}",
                "dataset": "RAGTruth",
                "dataset_version": None,
                "dataset_path": ds_meta["dataset_path"],
                "total_samples": 0,
                "label_mapping": label_mapping,
                "hallucination_rule": hallucination_rule,
                "aggregation_justification": _RAGTRUTH_RULE_DOCS[hallucination_rule],
                "verifier_requested": nli_model_name,
                "verifier_used": None,
                "is_fallback": False,
                "thresholds": thresholds,
                "retrieval_settings": retrieval_settings,
                "timestamp": timestamp,
            }
        samples = load_ragtruth_subset(resolved_path, max_samples=max_samples)
    else:
        ds_meta = get_dataset_metadata("RAGTruth", None, label_mapping=label_mapping)

    if not samples:
        return {
            "status": "empty_dataset",
            "error": "No RAGTruth samples available for evaluation.",
            "dataset": "RAGTruth",
            "dataset_version": ds_meta["dataset_version"],
            "dataset_path": ds_meta["dataset_path"],
            "total_samples": 0,
            "label_mapping": label_mapping,
            "hallucination_rule": hallucination_rule,
            "aggregation_justification": _RAGTRUTH_RULE_DOCS[hallucination_rule],
            "verifier_requested": nli_model_name,
            "verifier_used": None,
            "is_fallback": False,
            "thresholds": thresholds,
            "retrieval_settings": retrieval_settings,
            "timestamp": timestamp,
        }

    start_time = time.time()
    results = []
    y_true_hallu: list[bool] = []
    y_pred_contradicted_only: list[bool] = []
    y_pred_any_ungrounded: list[bool] = []

    total_claims_all = 0
    supported_claims_all = 0
    contradicted_claims_all = 0
    insufficient_claims_all = 0
    unverified_error_all = 0
    verifier_used = nli_model_name
    is_fallback = False
    errors: list[str] = []

    for idx, item in enumerate(samples):
        source_context = item.get("source_context", "")
        model_response = item.get("model_response", "")
        ground_truth_has_hallu = bool(item.get("has_hallucination", False))
        task_name = item.get("task", "General")

        extracted = extract_claims(model_response, method="rule_based")
        claims = extracted.get("claims", [])

        ev_chunks = [{
            "chunk_id": f"ragtruth_ctx_{idx}",
            "source_name": f"ragtruth_{task_name}",
            "page_number": 1,
            "text": source_context,
        }]

        verif = verify_all_claims(
            claims=claims,
            evidence_chunks=ev_chunks,
            nli_model_name=nli_model_name,
            nli_device=nli_device,
            entailment_threshold=entailment_threshold,
            contradiction_threshold=contradiction_threshold,
            allow_fallback=allow_fallback,
            enable_five_level=False,
        )

        verifier_used = verif.get("verifier_used", nli_model_name)
        is_fallback = is_fallback or bool(verif.get("is_fallback", False))
        if verif.get("errors"):
            for err in verif["errors"]:
                if err not in errors:
                    errors.append(err)

        if verif.get("verification_status") == "error":
            elapsed_s = time.time() - start_time
            return {
                "status": "failed",
                "error": "; ".join(errors) or "NLI verification failed.",
                "dataset": "RAGTruth",
                "dataset_version": ds_meta["dataset_version"],
                "dataset_path": ds_meta["dataset_path"],
                "total_samples": len(samples),
                "label_mapping": label_mapping,
                "hallucination_rule": hallucination_rule,
                "aggregation_justification": _RAGTRUTH_RULE_DOCS[hallucination_rule],
                "verifier_requested": nli_model_name,
                "verifier_used": verifier_used,
                "is_fallback": is_fallback,
                "thresholds": thresholds,
                "retrieval_settings": retrieval_settings,
                "timestamp": timestamp,
                "elapsed_seconds": round(elapsed_s, 2),
            }

        claim_verdicts = verif.get("verdicts", [])
        verif_summary = verif.get("summary", {})
        num_claims = len(claim_verdicts)
        total_claims_all += num_claims

        n_supp = verif_summary.get("supported", 0)
        n_contra = verif_summary.get("contradicted", 0)
        n_insuf = verif_summary.get("insufficient", 0)
        n_err = verif_summary.get("unverified_error", 0)

        supported_claims_all += n_supp
        contradicted_claims_all += n_contra
        insufficient_claims_all += n_insuf
        unverified_error_all += n_err

        pred_contra_only = (n_contra > 0)
        pred_any_ungrounded = (n_contra > 0 or n_insuf > 0)
        pred_selected = pred_any_ungrounded if hallucination_rule == "contradicted_or_insufficient" else pred_contra_only

        y_true_hallu.append(ground_truth_has_hallu)
        y_pred_contradicted_only.append(pred_contra_only)
        y_pred_any_ungrounded.append(pred_any_ungrounded)

        gr = (n_supp / num_claims) if num_claims > 0 else 0.0

        results.append({
            "id": item.get("id", f"ragtruth_{idx}"),
            "task": task_name,
            "question": item.get("question", ""),
            "model_response": model_response,
            "claims_count": num_claims,
            "supported_claims": n_supp,
            "contradicted_claims": n_contra,
            "insufficient_claims": n_insuf,
            "unverified_error_claims": n_err,
            "grounding_rate": round(gr, 4),
            "ground_truth_has_hallu": ground_truth_has_hallu,
            "predicted_has_hallu": pred_selected,
            "predicted_contradicted_only": pred_contra_only,
            "predicted_contradicted_or_insufficient": pred_any_ungrounded,
            "detection_correct": (ground_truth_has_hallu == pred_selected),
            "hallucinated_spans": item.get("hallucinated_spans", []),
            "claims_detail": claim_verdicts,
        })

    elapsed_s = time.time() - start_time
    total_samples = len(samples)

    metrics_contra = _compute_binary_detection_metrics(y_true_hallu, y_pred_contradicted_only)
    metrics_ungrounded = _compute_binary_detection_metrics(y_true_hallu, y_pred_any_ungrounded)
    active_metrics = (
        metrics_ungrounded
        if hallucination_rule == "contradicted_or_insufficient"
        else metrics_contra
    )

    return {
        "status": "completed",
        "dataset": "RAGTruth",
        "dataset_version": ds_meta["dataset_version"],
        "dataset_path": ds_meta["dataset_path"],
        "total_samples": total_samples,
        "total_claims_evaluated": total_claims_all,
        "supported_claims": supported_claims_all,
        "contradicted_claims": contradicted_claims_all,
        "insufficient_claims": insufficient_claims_all,
        "unverified_error_claims": unverified_error_all,
        "hallucination_rule": hallucination_rule,
        "aggregation_justification": _RAGTRUTH_RULE_DOCS[hallucination_rule],
        "detection_accuracy": active_metrics["accuracy"],
        "detection_precision": active_metrics["precision"],
        "detection_recall": active_metrics["recall"],
        "detection_f1": active_metrics["f1"],
        "confusion_counts": active_metrics["confusion_counts"],
        "policy_comparison": {
            "contradicted_only": {
                **metrics_contra,
                "description": _RAGTRUTH_RULE_DOCS["contradicted_only"],
            },
            "contradicted_or_insufficient": {
                **metrics_ungrounded,
                "description": _RAGTRUTH_RULE_DOCS["contradicted_or_insufficient"],
            },
        },
        "aggregate_grounding_rate": round(supported_claims_all / total_claims_all, 4) if total_claims_all > 0 else 0.0,
        "aggregate_contradiction_rate": round(contradicted_claims_all / total_claims_all, 4) if total_claims_all > 0 else 0.0,
        "aggregate_insufficient_rate": round(insufficient_claims_all / total_claims_all, 4) if total_claims_all > 0 else 0.0,
        "label_mapping": label_mapping,
        "verifier_requested": nli_model_name,
        "verifier_used": verifier_used,
        "is_fallback": is_fallback,
        "thresholds": thresholds,
        "retrieval_settings": retrieval_settings,
        "timestamp": timestamp,
        "sample_results": results,
        "elapsed_seconds": round(elapsed_s, 2),
    }
