"""
Transparent explainability engine for Phase 6 multi-signal risk predictions.

Surfaces contributing/reducing signals, explicit missing signals, contradiction vs.
absent-evidence status, internal uncertainty advisory flags, calibration metadata,
and model-specific interpretability (exact standardized log-odds contributions for
Logistic Regression; non-causal global importances for tree ensembles).
"""

from typing import Any, Optional

import numpy as np

from verification.risk.feature_extractor import FEATURE_NAMES


def _model_feature_contributions(
    features_record: dict[str, Any],
    meta_classifier: Any,
    top_k: int = 8,
) -> dict[str, Any]:
    if meta_classifier is None or not getattr(meta_classifier, "is_fitted", False):
        return {"available": False, "method": "heuristic_rules", "contributions": []}

    pipeline = getattr(meta_classifier, "pipeline", None)
    if pipeline is None:
        return {"available": False, "method": "unavailable", "contributions": []}

    names = list(getattr(meta_classifier, "feature_names", FEATURE_NAMES))

    row = []
    for name in names:
        val = features_record.get(name)
        row.append(np.nan if val is None else float(val))
    X = np.asarray([row], dtype=np.float64)

    imputer = pipeline.named_steps.get("imputer")
    X_imp = imputer.transform(X) if imputer is not None else np.nan_to_num(X, nan=0.0)
    clf = pipeline.named_steps.get("classifier")

    if meta_classifier.model_type == "logistic_regression" and clf is not None:
        scaler = pipeline.named_steps.get("scaler")
        X_scaled = scaler.transform(X_imp) if scaler is not None else X_imp
        coefs = clf.coef_[0]
        contribs = []
        for idx, name in enumerate(names):
            c_val = float(coefs[idx] * X_scaled[0, idx])
            contribs.append({
                "feature": name,
                "contribution_log_odds": round(c_val, 5),
                "direction": "increases_risk" if c_val > 0 else ("decreases_risk" if c_val < 0 else "neutral"),
                "raw_value": features_record.get(name),
            })
        contribs.sort(key=lambda item: abs(item["contribution_log_odds"]), reverse=True)
        return {
            "available": True,
            "method": "logistic_regression_standardized_log_odds",
            "note": "Reflects linear association learned from training data, not causal proof.",
            "contributions": contribs[:top_k],
        }

    if clf is not None and hasattr(clf, "feature_importances_"):
        imps = clf.feature_importances_
        items = [
            {
                "feature": names[idx],
                "global_importance": round(float(imps[idx]), 5),
                "raw_value": features_record.get(names[idx]),
            }
            for idx in range(len(names))
        ]
        items.sort(key=lambda item: item["global_importance"], reverse=True)
        return {
            "available": True,
            "method": f"{meta_classifier.model_type}_global_feature_importance",
            "note": "Non-causal global split importance across training data (not per-instance Shapley attribution).",
            "contributions": items[:top_k],
        }

    return {"available": False, "method": meta_classifier.model_type, "contributions": []}


def explain_risk_prediction(
    features_record: dict[str, Any],
    risk_result: dict[str, Any],
    meta_classifier: Optional[Any] = None,
) -> dict[str, Any]:
    """
    Produce a complete, human-auditable explanation of a claim risk prediction.
    """
    f = features_record

    evidence_contradictory = (
        f.get("verdict_contradicted") == 1.0
        or f.get("numerical_mismatch_flag") == 1.0
        or f.get("entity_mismatch_flag") == 1.0
        or float(f.get("num_contradicting_passages") or 0.0) > 0
        or (
            f.get("nli_scores_missing", 1.0) == 0.0
            and f.get("nli_contradiction") is not None
            and float(f["nli_contradiction"]) >= 0.7
        )
    )
    total_ev = float(f.get("num_supporting_passages") or 0.0) + float(f.get("num_contradicting_passages") or 0.0)
    evidence_missing_or_insufficient = (
        f.get("verdict_insufficient") == 1.0
        or f.get("verdict_not_verifiable") == 1.0
        or f.get("verifier_error_flag") == 1.0
        or (f.get("retrieval_missing_flag") == 1.0 and total_ev == 0.0)
    )

    if evidence_contradictory:
        ev_status = "contradicted"
    elif evidence_missing_or_insufficient:
        ev_status = "missing_or_insufficient"
    elif f.get("verdict_partially_supported") == 1.0:
        ev_status = "partially_supported"
    else:
        ev_status = "supported"

    inc_signals = list(risk_result.get("risk_increasing_signals", []))
    internal_elevated = any(
        tag in s
        for s in inc_signals
        for tag in ("elevated_perplexity_norm", "elevated_entropy_norm", "hidden_state_norm_outlier")
    )

    agg_method = str(risk_result.get("aggregation_method", ""))
    model_used = (
        meta_classifier.model_type
        if meta_classifier is not None
        else ("heuristic_baseline" if "heuristic" in agg_method else agg_method)
    )
    is_calibrated = bool(risk_result.get("is_calibrated", False))
    cal_method = risk_result.get("calibration_method")
    missing = list(risk_result.get("missing_signals", []))

    model_attributions = _model_feature_contributions(features_record, meta_classifier)

    summary_bits = [
        f"Risk Category: {risk_result.get('risk_category')} (raw={risk_result.get('raw_risk_score')}).",
        f"Evidence status: {ev_status}.",
    ]
    if is_calibrated and cal_method:
        summary_bits.append(
            f"Calibrated probability ({cal_method}): {risk_result.get('calibrated_hallucination_probability')}."
        )
    else:
        summary_bits.append("Prediction is uncalibrated; raw score must NOT be read as a true probability.")
    if internal_elevated:
        summary_bits.append("Model-internal uncertainty signals are elevated (advisory only, never proof of falsehood).")
    if missing:
        summary_bits.append(f"Unavailable signals: {', '.join(missing)}.")

    return {
        "contributing_signals": inc_signals,
        "reducing_signals": list(risk_result.get("risk_reducing_signals", [])),
        "unavailable_signals": missing,
        "evidence_status": ev_status,
        "evidence_contradictory": evidence_contradictory,
        "evidence_missing_or_insufficient": evidence_missing_or_insufficient,
        "internal_uncertainty_elevated": internal_elevated,
        "is_calibrated": is_calibrated,
        "calibration_method": cal_method,
        "model_used": model_used,
        "model_attributions": model_attributions,
        "summary_text": " ".join(summary_bits),
    }
