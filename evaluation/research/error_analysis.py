"""
Systematic error-analysis module for Phase 8.

Categorizes real or stress-test prediction errors across all 7 required failure
modes without fabricating examples:
  1. false_positive
  2. false_negative
  3. retrieval_failure
  4. verification_failure
  5. claim_extraction_failure
  6. internal_signal_failure
  7. calibration_failure
"""

from collections import Counter
from typing import Any, Optional

from config.settings import Verdict


def analyze_errors(
    records: list[dict[str, Any]],
    pred_scores: list[float],
    threshold: float = 0.5,
    max_examples_per_category: int = 5,
) -> dict[str, Any]:
    """
    Inspect predictions vs ground-truth labels & component signals and collect
    representative examples across all seven error categories.
    """
    categories = (
        "false_positive",
        "false_negative",
        "retrieval_failure",
        "verification_failure",
        "claim_extraction_failure",
        "internal_signal_failure",
        "calibration_failure",
    )
    counts: Counter[str] = Counter()
    examples: dict[str, list[dict[str, Any]]] = {c: [] for c in categories}

    for rec, score in zip(records, pred_scores):
        gt = rec.get("label")
        if gt is None:
            continue
        gt_int = int(gt)
        s = float(score)
        pred = 1 if s >= threshold else 0

        cov = rec.get("evidence_coverage", 0.0)
        verdict = rec.get("predicted_verdict", Verdict.INSUFFICIENT)
        claim_cnt = int(rec.get("claim_count", 1))
        has_ev_text = bool((rec.get("evidence_text") or "").strip())
        is_ev_free = bool(rec.get("is_evidence_free", False))

        signals_snap = {
            "nli_entailment": rec.get("nli_entailment"),
            "nli_contradiction": rec.get("nli_contradiction"),
            "evidence_coverage": cov,
            "predicted_verdict": verdict,
            "sequence_perplexity_norm": rec.get("sequence_perplexity_norm"),
            "perplexity_missing": rec.get("perplexity_missing"),
            "hidden_state_anomaly_rate": rec.get("hidden_state_anomaly_rate"),
        }

        def _record_ex(cat: str, reason: str) -> None:
            counts[cat] += 1
            if len(examples[cat]) < max_examples_per_category:
                examples[cat].append({
                    "record_id": rec.get("record_id"),
                    "dataset": rec.get("dataset"),
                    "original_claim": rec.get("claim_text", ""),
                    "ground_truth_label": gt_int,
                    "original_label": rec.get("original_label"),
                    "predicted_label": pred,
                    "evidence_passages": [(rec.get("evidence_text") or "")[:300]] if rec.get("evidence_text") else [],
                    "risk_score": round(s, 4),
                    "signals": signals_snap,
                    "error_category": cat,
                    "explanation": reason,
                })

        # 1 & 2. Binary FP / FN
        if pred == 1 and gt_int == 0:
            _record_ex(
                "false_positive",
                f"Faithful claim (label=0) received elevated risk score {s:.3f} >= {threshold}.",
            )
        elif pred == 0 and gt_int == 1:
            _record_ex(
                "false_negative",
                f"Hallucinated/refuted claim (label=1) missed with low risk score {s:.3f} < {threshold}.",
            )

        # 3. Retrieval failure (evidence missing or near-zero coverage despite oracle passage or binary claim)
        if not is_ev_free and (not has_ev_text or (isinstance(cov, (int, float)) and cov == 0.0 and rec.get("evidence_coverage_missing", 0.0) == 0.0)):
            _record_ex(
                "retrieval_failure",
                "Relevant evidence passage failed to achieve non-zero retrieval/evidence coverage.",
            )

        # 4. Verification failure (evidence supplied, yet verifier predicted opposite polarity)
        if has_ev_text and ((gt_int == 1 and verdict == Verdict.SUPPORTED) or (gt_int == 0 and verdict == Verdict.CONTRADICTED)):
            _record_ex(
                "verification_failure",
                f"Evidence passage supplied, but verifier output `{verdict}` opposite ground truth `{rec.get('original_label')}`.",
            )

        # 5. Claim extraction failure (0 claims extracted for non-empty text, or multi-sentence collapsed to 1)
        resp = str(rec.get("claim_text") or "").strip()
        if resp and claim_cnt == 0:
            _record_ex("claim_extraction_failure", "Non-empty text yielded 0 extracted claims.")

        # 6. Internal-signal failure (high normalized perplexity/entropy on faithful OR very low on hallucinated)
        ppl_norm = rec.get("sequence_perplexity_norm")
        if rec.get("perplexity_missing", 1.0) == 0.0 and isinstance(ppl_norm, (int, float)):
            if gt_int == 0 and ppl_norm >= 0.75:
                _record_ex(
                    "internal_signal_failure",
                    f"Surrogate LM showed high perplexity ({ppl_norm:.2f}) on a factually faithful claim.",
                )
            elif gt_int == 1 and ppl_norm <= 0.25:
                _record_ex(
                    "internal_signal_failure",
                    f"Surrogate LM showed low uncertainty ({ppl_norm:.2f}) on a confident hallucination.",
                )

        # 7. Calibration mismatch (extreme high confidence >=0.85 when wrong, or <=0.15 when positive)
        if (gt_int == 0 and s >= 0.85) or (gt_int == 1 and s <= 0.15):
            _record_ex(
                "calibration_failure",
                f"Extreme probability estimate ({s:.3f}) contradicts true outcome ({gt_int}).",
            )

    return {
        "status": "completed",
        "threshold": threshold,
        "total_evaluated": sum(1 for r in records if r.get("label") is not None),
        "category_counts": {c: counts[c] for c in categories},
        "examples": examples,
    }
