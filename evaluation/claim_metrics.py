"""
Claim-level evaluation metrics for the RAG system.

Measures claim verification performance including grounding rate,
contradiction rate, insufficient-evidence rate, and verifier P/R/F1.
"""

import logging
from typing import Optional

from config.settings import Verdict

logger = logging.getLogger(__name__)


def grounding_rate(verdicts: list[dict]) -> float:
    """Fraction of claims that are Supported."""
    if not verdicts:
        return 0.0
    supported = sum(1 for v in verdicts if v["verdict"] == Verdict.SUPPORTED)
    return round(supported / len(verdicts), 4)


def contradiction_rate(verdicts: list[dict]) -> float:
    """Fraction of claims that are Contradicted."""
    if not verdicts:
        return 0.0
    contradicted = sum(1 for v in verdicts if v["verdict"] == Verdict.CONTRADICTED)
    return round(contradicted / len(verdicts), 4)


def insufficient_rate(verdicts: list[dict]) -> float:
    """Fraction of claims with Insufficient Evidence."""
    if not verdicts:
        return 0.0
    insuf = sum(1 for v in verdicts if v["verdict"] == Verdict.INSUFFICIENT)
    return round(insuf / len(verdicts), 4)


def verdict_distribution(verdicts: list[dict]) -> dict:
    """Count of each operational verdict type (including 5-level verdicts when present)."""
    dist = {
        Verdict.SUPPORTED: 0,
        Verdict.CONTRADICTED: 0,
        Verdict.INSUFFICIENT: 0,
        Verdict.PARTIALLY_SUPPORTED: 0,
        Verdict.NOT_VERIFIABLE: 0,
    }
    for v in verdicts:
        label = v.get("verdict", Verdict.INSUFFICIENT)
        if label in dist:
            dist[label] += 1
    return dist


def verifier_precision_recall_f1(
    predicted_verdicts: list[str],
    ground_truth_labels: list[str],
    positive_label: str = Verdict.SUPPORTED,
) -> dict:
    """
    Calculate precision, recall, and F1 for the verifier.

    Uses a one-vs-rest scheme for the specified positive label.

    Args:
        predicted_verdicts: List of predicted verdict strings.
        ground_truth_labels: Corresponding ground truth labels.
        positive_label: The label to treat as "positive".

    Returns:
        Dict with precision, recall, f1 keys.
    """
    if len(predicted_verdicts) != len(ground_truth_labels):
        raise ValueError("Predicted and ground truth lists must have the same length")

    tp = fp = fn = 0
    for pred, gt in zip(predicted_verdicts, ground_truth_labels):
        if pred == positive_label and gt == positive_label:
            tp += 1
        elif pred == positive_label and gt != positive_label:
            fp += 1
        elif pred != positive_label and gt == positive_label:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def macro_f1(
    predicted_verdicts: list[str],
    ground_truth_labels: list[str],
) -> dict:
    """
    Calculate macro-averaged precision, recall, and F1 across all verdict labels.
    """
    per_label: dict = {}
    for label in Verdict.ALL:
        per_label[label] = verifier_precision_recall_f1(
            predicted_verdicts, ground_truth_labels, positive_label=label
        )

    n = len(Verdict.ALL)
    macro = {
        "macro_precision": round(sum(v["precision"] for v in per_label.values()) / n, 4),
        "macro_recall": round(sum(v["recall"] for v in per_label.values()) / n, 4),
        "macro_f1": round(sum(v["f1"] for v in per_label.values()) / n, 4),
        "per_label": per_label,
    }
    return macro


def compare_before_after(
    initial_verdicts: list[dict],
    final_verdicts: list[dict],
    initial_status: str = "verified",
    final_status: str = "verified",
    abstained: bool = False,
) -> dict:
    """
    Compare initial and final verification results honestly.

    Determines whether grounding genuinely improved, stayed the same,
    regressed, abstained, or could not be confirmed due to verifier errors.
    """
    initial_dist = verdict_distribution(initial_verdicts)
    final_dist = verdict_distribution(final_verdicts)

    init_gr = grounding_rate(initial_verdicts)
    final_gr = grounding_rate(final_verdicts)
    init_cr = contradiction_rate(initial_verdicts)
    final_cr = contradiction_rate(final_verdicts)
    init_ir = insufficient_rate(initial_verdicts)
    final_ir = insufficient_rate(final_verdicts)

    init_err = sum(1 for v in initial_verdicts if v.get("unverified") or v.get("verification_status") == "error")
    final_err = sum(1 for v in final_verdicts if v.get("unverified") or v.get("verification_status") == "error")
    verification_incomplete = (
        initial_status == "error"
        or final_status == "error"
        or init_err > 0
        or final_err > 0
    )

    if verification_incomplete:
        outcome = "verification_error"
        outcome_reason = "Final verification encountered verifier errors; cannot confirm correction outcome."
    elif abstained and len(final_verdicts) == 0:
        outcome = "abstained"
        outcome_reason = "Corrected output abstained from unverified factual claims."
    elif final_dist[Verdict.CONTRADICTED] > initial_dist[Verdict.CONTRADICTED] or (
        len(final_verdicts) > 0 and final_gr < init_gr
    ):
        outcome = "regressed"
        outcome_reason = "Final verification showed lower grounding or more contradicted claims than initial output."
    elif (
        final_dist[Verdict.CONTRADICTED] < initial_dist[Verdict.CONTRADICTED]
        or final_gr > init_gr
        or (final_dist[Verdict.INSUFFICIENT] < initial_dist[Verdict.INSUFFICIENT] and final_dist[Verdict.SUPPORTED] >= initial_dist[Verdict.SUPPORTED])
    ):
        outcome = "improved"
        outcome_reason = "Final verification confirmed higher grounding or fewer problematic claims."
    elif len(final_verdicts) == 0:
        outcome = "no_factual_claims"
        outcome_reason = "No verifiable factual claims were present in the corrected output."
    else:
        outcome = "unchanged"
        outcome_reason = "Final verification showed no improvement in claim verdicts."

    return {
        "initial": initial_dist,
        "final": final_dist,
        "initial_grounding_rate": init_gr,
        "final_grounding_rate": final_gr,
        "grounding_improvement": round(final_gr - init_gr, 4),
        "initial_contradiction_rate": init_cr,
        "final_contradiction_rate": final_cr,
        "contradiction_reduction": round(init_cr - final_cr, 4),
        "initial_insufficient_rate": init_ir,
        "final_insufficient_rate": final_ir,
        "insufficient_delta": round(final_ir - init_ir, 4),
        "initial_error_count": init_err,
        "final_error_count": final_err,
        "verification_incomplete": verification_incomplete,
        "abstained": abstained,
        "outcome": outcome,
        "outcome_reason": outcome_reason,
    }
