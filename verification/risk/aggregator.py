"""
Transparent rule-based heuristic multi-signal risk aggregator (Phase 6 baseline).

Important scientific boundaries:
  - Produces an uncalibrated operational ``raw_risk_score`` in [0, 1] and an
    operational category (LOW, MODERATE, HIGH, CRITICAL, INSUFFICIENT DATA).
  - Never claims heuristic scores are calibrated hallucination probabilities.
  - Missing/insufficient evidence maps to INSUFFICIENT DATA cleanly rather
    than treating unverified claims as false or CRITICAL.
  - Model-internal uncertainty (perplexity/entropy/hidden states) can apply a
    bounded caution nudge at most, NEVER overriding factual evidence verdicts.
"""

from typing import Any, Optional

from config.settings import Verdict


class RiskCategory:
    """Operational hallucination risk categories (NOT ground-truth labels)."""
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"
    INSUFFICIENT_DATA = "INSUFFICIENT DATA"


def calculate_heuristic_risk(features: dict[str, Any]) -> dict[str, Any]:
    """
    Compute an interpretable, rule-based heuristic risk estimate from claim features.
    """
    verdict = features.get("verdict", Verdict.INSUFFICIENT)
    verif_err = features.get("verifier_error_flag", 0.0) > 0
    num_mismatch = features.get("numerical_mismatch_flag", 0.0) > 0
    ent_mismatch = features.get("entity_mismatch_flag", 0.0) > 0
    sem_conflict = features.get("semantic_inconsistency_flag", 0.0) > 0
    ret_conflicting = features.get("retrieval_conflicting_flag", 0.0) > 0
    ret_missing = features.get("retrieval_missing_flag", 0.0) > 0

    nli_con = features.get("nli_contradiction")
    nli_ent = features.get("nli_entailment")
    ev_cov = features.get("evidence_coverage")
    ppl_norm = features.get("sequence_perplexity_norm")
    ent_norm = features.get("mean_entropy_norm")
    hs_norm = features.get("hidden_state_mean_abs_z_norm")

    increasing: list[str] = []
    reducing: list[str] = []
    missing_signals: list[str] = []

    if features.get("evidence_coverage_missing", 0.0) > 0:
        missing_signals.append("evidence_coverage")
    if features.get("nli_scores_missing", 0.0) > 0:
        missing_signals.append("nli_scores")
    if features.get("perplexity_missing", 0.0) > 0:
        missing_signals.append("perplexity")
    if features.get("entropy_missing", 0.0) > 0:
        missing_signals.append("entropy")
    if features.get("hidden_states_missing", 0.0) > 0:
        missing_signals.append("hidden_states")

    # 1. Verifier failure / Insufficient Data cases handled conservatively first
    if verif_err:
        increasing.append("verifier_error (verification incomplete)")
        return {
            "raw_risk_score": None,
            "heuristic_risk_score": None,
            "ml_raw_risk_score": None,
            "calibrated_hallucination_probability": None,
            "is_calibrated": False,
            "calibration_method": None,
            "risk_category": RiskCategory.INSUFFICIENT_DATA,
            "score_type": "heuristic_uncalibrated",
            "aggregation_method": "heuristic_rule_v1",
            "risk_increasing_signals": increasing,
            "risk_reducing_signals": reducing,
            "missing_signals": missing_signals,
            "explanation": "Verifier encountered an error; cannot assign a reliable risk score (never marks Supported).",
        }

    # 2. Core evidence-based anchor score (deterministic rule tiers)
    if verdict == Verdict.CONTRADICTED:
        score = 0.78
        increasing.append("verdict=Contradicted")
        if num_mismatch:
            score += 0.12
            increasing.append("numerical_or_date_mismatch")
        if ent_mismatch:
            score += 0.10
            increasing.append("entity_mismatch")
        if sem_conflict:
            score += 0.05
            increasing.append("semantic_inconsistency")
        if nli_con is not None and nli_con >= 0.85:
            score += 0.05
            increasing.append(f"high_nli_contradiction ({nli_con:.2f})")
    elif verdict == Verdict.PARTIALLY_SUPPORTED:
        score = 0.50
        increasing.append("verdict=Partially Supported")
        if num_mismatch or ent_mismatch:
            score += 0.15
            increasing.append("factual_component_mismatch")
        if ret_conflicting:
            score += 0.10
            increasing.append("conflicting_retrieved_sources")
        if sem_conflict:
            score += 0.08
            increasing.append("semantic_inconsistency")
        if nli_ent is not None and nli_ent >= 0.7:
            reducing.append(f"partial_nli_entailment ({nli_ent:.2f})")
    elif verdict in (Verdict.INSUFFICIENT, Verdict.NOT_VERIFIABLE):
        # Missing/insufficient evidence does NOT equal confirmed falsehood
        increasing.append(f"verdict={verdict} (unverified against evidence)")
        if sem_conflict or ret_conflicting or num_mismatch or ent_mismatch:
            score = 0.45
            if num_mismatch or ent_mismatch:
                increasing.append("factual_mismatch_detected")
            if ret_conflicting:
                increasing.append("conflicting_retrieved_sources")
            category = RiskCategory.MODERATE
        else:
            score = 0.35
            if ret_missing:
                increasing.append("retrieval_evidence_missing")
            category = RiskCategory.INSUFFICIENT_DATA
            # Apply minor bounded uncertainty note if internal uncertainty is high without shifting into HIGH/CRITICAL
            return {
                "raw_risk_score": round(score, 4),
                "heuristic_risk_score": round(score, 4),
                "ml_raw_risk_score": None,
                "calibrated_hallucination_probability": None,
                "is_calibrated": False,
                "calibration_method": None,
                "risk_category": category,
                "score_type": "heuristic_uncalibrated",
                "aggregation_method": "heuristic_rule_v1",
                "risk_increasing_signals": increasing,
                "risk_reducing_signals": reducing,
                "missing_signals": missing_signals,
                "explanation": (
                    f"{verdict}: available evidence neither confirms nor refutes the claim "
                    "(insufficient evidence does not mean false)."
                ),
            }
    else:
        # SUPPORTED baseline
        score = 0.10
        reducing.append("verdict=Supported")
        if nli_ent is not None and nli_ent >= 0.7:
            score -= 0.04
            reducing.append(f"strong_nli_entailment ({nli_ent:.2f})")
        if ev_cov is not None and ev_cov >= 0.5:
            score -= 0.03
            reducing.append(f"strong_evidence_coverage ({ev_cov:.2f})")
        if sem_conflict:
            score += 0.22
            increasing.append("intra_response_semantic_conflict")
        if ret_conflicting:
            score += 0.15
            increasing.append("conflicting_retrieved_sources")

    # 3. Bounded advisory nudge from experimental model-internal signals (max +0.10 total;
    # NEVER enough by itself to push a cleanly Supported claim into HIGH or CRITICAL)
    internal_elevations = []
    if ppl_norm is not None and ppl_norm >= 0.7:
        internal_elevations.append(f"elevated_perplexity_norm ({ppl_norm:.2f})")
    if ent_norm is not None and ent_norm >= 0.7:
        internal_elevations.append(f"elevated_entropy_norm ({ent_norm:.2f})")
    if hs_norm is not None and hs_norm >= 0.75:
        internal_elevations.append(f"hidden_state_norm_outlier ({hs_norm:.2f})")

    if internal_elevations:
        nudge = min(0.10, 0.04 * len(internal_elevations))
        score += nudge
        increasing.extend(internal_elevations)
    elif ppl_norm is not None and ent_norm is not None and ppl_norm < 0.4 and ent_norm < 0.4:
        reducing.append("low_surrogate_lm_uncertainty (does not prove truth)")

    score = round(min(1.0, max(0.0, score)), 4)

    if score >= 0.85:
        category = RiskCategory.CRITICAL
    elif score >= 0.65:
        category = RiskCategory.HIGH
    elif score >= 0.35:
        category = RiskCategory.MODERATE
    else:
        category = RiskCategory.LOW

    return {
        "raw_risk_score": score,
        "heuristic_risk_score": score,
        "ml_raw_risk_score": None,
        "calibrated_hallucination_probability": None,
        "is_calibrated": False,
        "calibration_method": None,
        "risk_category": category,
        "score_type": "heuristic_uncalibrated",
        "aggregation_method": "heuristic_rule_v1",
        "risk_increasing_signals": increasing,
        "risk_reducing_signals": reducing,
        "missing_signals": missing_signals,
        "explanation": (
            f"Uncalibrated heuristic risk={score:.2f} ({category}) derived from Phase 4 verification "
            f"({verdict}) and available internal diagnostics."
        ),
    }


def calculate_claim_risk(
    features: dict[str, Any],
    meta_classifier=None,
    calibrator: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Compute claim-level risk using trained meta-classifier when provided, or
    cleanly fall back to the transparent heuristic baseline.
    """
    heur = calculate_heuristic_risk(features)
    if meta_classifier is None or not getattr(meta_classifier, "is_fitted", False):
        return heur

    raw_prob = float(meta_classifier.predict_raw_score(features))
    if raw_prob >= 0.85:
        cat = RiskCategory.CRITICAL
    elif raw_prob >= 0.65:
        cat = RiskCategory.HIGH
    elif raw_prob >= 0.35:
        cat = RiskCategory.MODERATE
    else:
        cat = RiskCategory.LOW

    cal_prob = None
    is_cal = False
    cal_method = None
    if calibrator is not None and calibrator.get("is_calibrated"):
        from verification.risk.calibration import calibrate_risk_probability
        probs, ok = calibrate_risk_probability([raw_prob], calibrator=calibrator)
        if ok and probs is not None:
            cal_prob = round(float(probs[0]), 4)
            is_cal = True
            cal_method = calibrator.get("method")

    ml_score = round(raw_prob, 4)
    return {
        "raw_risk_score": ml_score,
        "heuristic_risk_score": heur["raw_risk_score"],
        "ml_raw_risk_score": ml_score,
        "calibrated_hallucination_probability": cal_prob,
        "is_calibrated": is_cal,
        "calibration_method": cal_method,
        "risk_category": cat,
        "score_type": "ml_calibrated_probability" if is_cal else "ml_raw_uncalibrated",
        "aggregation_method": f"meta_classifier ({meta_classifier.model_type})",
        "risk_increasing_signals": heur["risk_increasing_signals"],
        "risk_reducing_signals": heur["risk_reducing_signals"],
        "missing_signals": heur["missing_signals"],
        "explanation": heur["explanation"],
    }


def calculate_answer_risk(
    claim_risks: list[dict[str, Any]],
    answer_features: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Aggregate claim-level risk results into an answer-level risk assessment.

    Preserves conservative semantics: one CRITICAL/HIGH contradicted claim elevates
    overall answer risk rather than averaging false claims away across safe filler claims.
    """
    if not claim_risks:
        ret_class = (answer_features or {}).get("retrieval_confidence")
        return {
            "raw_risk_score": None,
            "calibrated_hallucination_probability": None,
            "is_calibrated": False,
            "risk_category": RiskCategory.INSUFFICIENT_DATA,
            "score_type": "answer_aggregate_uncalibrated",
            "aggregation_method": "no_claims_extracted",
            "missing_signals": ["extracted_claims"],
            "explanation": f"No verifiable claims extracted (retrieval={ret_class}).",
        }

    cats = [c.get("risk_category") for c in claim_risks]
    valid_scores = [float(c["raw_risk_score"]) for c in claim_risks if c.get("raw_risk_score") is not None]
    cal_scores = [
        float(c["calibrated_hallucination_probability"])
        for c in claim_risks
        if c.get("calibrated_hallucination_probability") is not None
    ]

    if not valid_scores:
        return {
            "raw_risk_score": None,
            "calibrated_hallucination_probability": None,
            "is_calibrated": False,
            "risk_category": RiskCategory.INSUFFICIENT_DATA,
            "score_type": "answer_aggregate_uncalibrated",
            "aggregation_method": "worst_case_plus_mean",
            "missing_signals": ["valid_claim_risk_scores"],
            "explanation": "All extracted claims lacked valid verification risk scores.",
        }

    # Combine worst-case claim risk (0.7) + mean claim risk (0.3) cleanly
    worst_raw = max(valid_scores)
    mean_raw = sum(valid_scores) / len(valid_scores)
    agg_raw = round(0.7 * worst_raw + 0.3 * mean_raw, 4)

    all_calibrated = len(cal_scores) == len(claim_risks)
    agg_cal = None
    if all_calibrated and cal_scores:
        # Union-bound intuition or noisy-OR style / max+mean preserved honestly
        agg_cal = round(max(cal_scores), 4)

    if all(c == RiskCategory.INSUFFICIENT_DATA for c in cats):
        cat = RiskCategory.INSUFFICIENT_DATA
    elif RiskCategory.CRITICAL in cats or agg_raw >= 0.85:
        cat = RiskCategory.CRITICAL
    elif RiskCategory.HIGH in cats or agg_raw >= 0.65:
        cat = RiskCategory.HIGH
    elif RiskCategory.MODERATE in cats or agg_raw >= 0.35:
        cat = RiskCategory.MODERATE
    else:
        cat = RiskCategory.LOW

    heur_scores = [float(c["heuristic_risk_score"]) for c in claim_risks if c.get("heuristic_risk_score") is not None]
    agg_heur = round(0.7 * max(heur_scores) + 0.3 * (sum(heur_scores) / len(heur_scores)), 4) if heur_scores else None
    ml_scores = [float(c["ml_raw_risk_score"]) for c in claim_risks if c.get("ml_raw_risk_score") is not None]
    agg_ml = round(0.7 * max(ml_scores) + 0.3 * (sum(ml_scores) / len(ml_scores)), 4) if ml_scores else None

    return {
        "raw_risk_score": agg_raw,
        "heuristic_risk_score": agg_heur,
        "ml_raw_risk_score": agg_ml,
        "calibrated_hallucination_probability": agg_cal,
        "is_calibrated": all_calibrated,
        "risk_category": cat,
        "score_type": "answer_aggregate_calibrated" if all_calibrated else "answer_aggregate_uncalibrated",
        "aggregation_method": "0.7*max_claim + 0.3*mean_claim",
        "missing_signals": sorted({sig for c in claim_risks for sig in c.get("missing_signals", [])}),
        "explanation": (
            f"Answer risk category={cat} across {len(claim_risks)} claim(s) "
            f"(max claim score={worst_raw:.2f}, mean={mean_raw:.2f})."
        ),
    }


def aggregate_risk_features(
    claim_feature_list: list[dict[str, Any]],
    answer_features: Optional[dict[str, Any]] = None,
    meta_classifier=None,
    calibrator: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Convenience wrapper producing both per-claim and answer-level risk outputs."""
    claim_risks = [
        calculate_claim_risk(f, meta_classifier=meta_classifier, calibrator=calibrator)
        for f in claim_feature_list
    ]
    answer_risk = calculate_answer_risk(claim_risks, answer_features=answer_features)
    return {
        "claim_risks": claim_risks,
        "answer_risk": answer_risk,
    }

