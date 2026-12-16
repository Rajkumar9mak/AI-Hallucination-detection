"""
Structured claim-level and answer-level Phase 6 risk reports.

Preserves strict separation among:
1. Phase 4 Evidence-based verdict
2. Heuristic risk score (uncalibrated)
3. ML meta-classifier raw score
4. Calibrated hallucination probability (None unless validation-fitted)
"""

from typing import Any, Optional

_RISK_LIMITATIONS = [
    "Operational risk categories (LOW, MODERATE, HIGH, CRITICAL, INSUFFICIENT DATA) are decision aids, not ground-truth labels.",
    "Uncalibrated heuristic or raw ML scores are NOT calibrated probabilities.",
    "Model-internal uncertainty (perplexity, entropy, hidden states) never overrides evidence-based verdicts.",
]


def _collect_source_refs(verdict_entry: dict[str, Any], features_record: dict[str, Any]) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any, Any]] = set()
    for bucket in (
        verdict_entry.get("supporting_evidence") or [],
        verdict_entry.get("contradicting_evidence") or [],
        verdict_entry.get("evidence") or [],
    ):
        for ev in bucket:
            if not isinstance(ev, dict):
                continue
            key = (ev.get("source_name"), ev.get("page_number"), ev.get("chunk_id"))
            if key in seen:
                continue
            seen.add(key)
            refs.append({
                "chunk_id": ev.get("chunk_id"),
                "source_name": ev.get("source_name"),
                "page_number": ev.get("page_number"),
                "section": ev.get("section"),
            })
    if not refs:
        for sname in features_record.get("source_names") or []:
            refs.append({"chunk_id": None, "source_name": sname, "page_number": None, "section": None})
    return refs


def build_risk_report(
    verdict_entry: dict[str, Any],
    features_record: dict[str, Any],
    risk_result: dict[str, Any],
    explanation: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Assemble the canonical Section 14 claim-level Phase 6 risk report."""
    nli_scores = verdict_entry.get("nli_scores")

    return {
        "claim_id": verdict_entry.get("claim_id", features_record.get("claim_id", "")),
        "claim_text": verdict_entry.get("claim_text", features_record.get("claim_text", "")),
        "evidence_verdict": verdict_entry.get("verdict"),
        "raw_risk_score": risk_result.get("raw_risk_score"),
        "heuristic_risk_score": risk_result.get("heuristic_risk_score"),
        "ml_raw_risk_score": risk_result.get("ml_raw_risk_score"),
        "calibrated_hallucination_probability": risk_result.get("calibrated_hallucination_probability"),
        "is_calibrated": bool(risk_result.get("is_calibrated", False)),
        "score_breakdown": {
            "evidence_verdict": verdict_entry.get("verdict"),
            "heuristic_risk_score": risk_result.get("heuristic_risk_score"),
            "ml_raw_risk_score": risk_result.get("ml_raw_risk_score"),
            "calibrated_hallucination_probability": risk_result.get("calibrated_hallucination_probability"),
            "is_calibrated": bool(risk_result.get("is_calibrated", False)),
        },
        "risk_category": risk_result.get("risk_category"),
        "score_type": risk_result.get("score_type"),
        "model_used": (explanation or {}).get("model_used") or risk_result.get("aggregation_method", "heuristic_rule_v1"),
        "calibration_method": risk_result.get("calibration_method"),
        "evidence_confidence": verdict_entry.get("evidence_confidence"),
        "model_confidence": verdict_entry.get("model_confidence"),
        "signals_summary": {
            "evidence_coverage": features_record.get("evidence_coverage"),
            "nli_scores": nli_scores,
            "supporting_passages": int(features_record.get("num_supporting_passages") or 0),
            "contradicting_passages": int(features_record.get("num_contradicting_passages") or 0),
            "internal_signal_scope": (
                "claim"
                if (
                    features_record.get("perplexity_missing", 1.0) == 0.0
                    or features_record.get("entropy_missing", 1.0) == 0.0
                    or features_record.get("hidden_states_missing", 1.0) == 0.0
                )
                else "unavailable_or_answer_only"
            ),
            "perplexity": features_record.get("sequence_perplexity"),
            "mean_entropy": features_record.get("mean_entropy"),
            "hidden_state_mean_abs_z": features_record.get("hidden_state_mean_abs_z"),
        },
        "missing_signals": list(risk_result.get("missing_signals", [])),
        "explanation": explanation or {
            "contributing_signals": list(risk_result.get("risk_increasing_signals", [])),
            "reducing_signals": list(risk_result.get("risk_reducing_signals", [])),
            "unavailable_signals": list(risk_result.get("missing_signals", [])),
            "summary_text": risk_result.get("explanation", ""),
        },
        "source_references": _collect_source_refs(verdict_entry, features_record),
        "limitations": list(_RISK_LIMITATIONS),
    }


def build_answer_risk_report(
    answer_risk: dict[str, Any],
    claim_reports: list[dict[str, Any]],
    answer_features: Optional[dict[str, Any]] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Assemble the complete answer-level Phase 6 risk assessment payload."""
    af = answer_features or {}
    return {
        "schema_version": af.get("schema_version", "phase6_v1"),
        "answer_risk": answer_risk,
        "claim_reports": claim_reports,
        "answer_signals_summary": {
            "sequence_perplexity": af.get("sequence_perplexity"),
            "mean_entropy": af.get("mean_entropy"),
            "max_entropy": af.get("max_entropy"),
            "hidden_state_max_abs_z": af.get("hidden_state_max_abs_z"),
            "retrieval_confidence": af.get("retrieval_confidence"),
        },
        "verdict_summary": {
            "total_claims": af.get("total_claims", len(claim_reports)),
            "supported_fraction": af.get("supported_fraction"),
            "contradicted_fraction": af.get("contradicted_fraction"),
            "partial_fraction": af.get("partial_fraction"),
            "insufficient_fraction": af.get("insufficient_fraction"),
        },
        "missing_signals": list(answer_risk.get("missing_signals", [])),
        "metadata": metadata or {},
        "limitations": list(_RISK_LIMITATIONS),
    }
