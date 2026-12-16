"""
Structured multi-signal feature extractor for Phase 6 hallucination risk modeling.

Builds claim-level and answer-level feature dictionaries from Phase 3 retrieval,
Phase 4 claim verification, and Phase 5 experimental internal-model signals.
Preserves explicit missingness flags rather than silently treating absent signals
as zeros, and retains claim/source traceability.
"""

from typing import Any, Optional

from config.settings import Verdict
from retrieval.confidence import RetrievalConfidence
from verification.risk.normalization import (
    _is_valid_number,
    normalize_entropy,
    normalize_evidence_confidence,
    normalize_hidden_state_features,
    normalize_nli_scores,
    normalize_perplexity,
)

FEATURE_SCHEMA_VERSION = "phase6_v1"

# Stable numeric feature list passed into sklearn meta-classifiers
# Missing values stay np.nan / None so the sklearn Pipeline SimpleImputer handles them cleanly,
# paired with explicit binary *_missing flags so absence itself carries signal if learned.
FEATURE_NAMES: tuple[str, ...] = (
    # Evidence-based features
    "evidence_coverage",
    "evidence_coverage_missing",
    "nli_entailment",
    "nli_contradiction",
    "nli_neutral",
    "nli_scores_missing",
    "num_supporting_passages",
    "num_contradicting_passages",
    "retrieval_confidence_score",
    "retrieval_conflicting_flag",
    "retrieval_missing_flag",
    "evidence_source_diversity",
    # Claim-verification indicator features
    "verdict_supported",
    "verdict_contradicted",
    "verdict_partially_supported",
    "verdict_insufficient",
    "verdict_not_verifiable",
    "verifier_error_flag",
    "nli_fallback_flag",
    "numerical_mismatch_flag",
    "entity_mismatch_flag",
    "semantic_inconsistency_flag",
    "evidence_confidence",
    # Model-internal experimental features
    "sequence_perplexity_norm",
    "perplexity_missing",
    "mean_entropy_norm",
    "max_entropy_norm",
    "entropy_missing",
    "hidden_state_mean_abs_z_norm",
    "hidden_state_anomaly_rate",
    "hidden_states_missing",
)

# Feature subsets mapped directly to ablation studies (A–F)
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "evidence_nli": (
        "evidence_coverage",
        "evidence_coverage_missing",
        "nli_entailment",
        "nli_contradiction",
        "nli_neutral",
        "nli_scores_missing",
        "num_supporting_passages",
        "num_contradicting_passages",
        "retrieval_confidence_score",
        "retrieval_conflicting_flag",
        "retrieval_missing_flag",
        "evidence_source_diversity",
        "verifier_error_flag",
        "nli_fallback_flag",
        "evidence_confidence",
    ),
    "consistency": (
        "verdict_supported",
        "verdict_contradicted",
        "verdict_partially_supported",
        "verdict_insufficient",
        "verdict_not_verifiable",
        "numerical_mismatch_flag",
        "entity_mismatch_flag",
        "semantic_inconsistency_flag",
    ),
    "internal_signals": (
        "sequence_perplexity_norm",
        "perplexity_missing",
        "mean_entropy_norm",
        "max_entropy_norm",
        "entropy_missing",
        "hidden_state_mean_abs_z_norm",
        "hidden_state_anomaly_rate",
        "hidden_states_missing",
    ),
}

_RETRIEVAL_CONF_SCORE = {
    RetrievalConfidence.RELEVANT: 1.0,
    RetrievalConfidence.WEAKLY_RELEVANT: 0.5,
    RetrievalConfidence.CONFLICTING: 0.25,
    RetrievalConfidence.MISSING: 0.0,
    RetrievalConfidence.FAILED: 0.0,
}


def extract_risk_features(
    verdict_entry: dict[str, Any],
    retrieval_report: Optional[dict[str, Any]] = None,
    internal_signal_entry: Optional[dict[str, Any]] = None,
    internal_signals_report: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Extract a reproducible claim-level feature dict preserving raw values,
    normalized model inputs, explicit missingness flags, and traceability.
    """
    claim_id = verdict_entry.get("claim_id", "")
    claim_text = verdict_entry.get("claim_text", "")
    verdict = verdict_entry.get("verdict", Verdict.INSUFFICIENT)

    # --- Evidence-based signals ---
    ev_cov_norm = normalize_evidence_confidence(verdict_entry.get("evidence_coverage"))
    nli_norm = normalize_nli_scores(verdict_entry.get("nli_scores"))

    supporting = verdict_entry.get("supporting_evidence") or []
    contradicting = verdict_entry.get("contradicting_evidence") or []
    all_ev = verdict_entry.get("evidence") or []
    unique_sources = {
        ev.get("source_name")
        for ev in all_ev
        if ev.get("source_name") and ev.get("source_name") != "unknown"
    }

    ret_class = (retrieval_report or {}).get("classification")
    ret_conf_score = _RETRIEVAL_CONF_SCORE.get(ret_class) if ret_class else None
    ret_conflicting = 1.0 if ret_class == RetrievalConfidence.CONFLICTING else 0.0
    ret_missing = 1.0 if ret_class in (RetrievalConfidence.MISSING, RetrievalConfidence.FAILED) else 0.0

    # --- Claim verification & consistency signals ---
    num_checks = verdict_entry.get("numerical_checks") or []
    ent_checks = verdict_entry.get("entity_checks") or []
    sem_flags = verdict_entry.get("semantic_consistency_flags") or []

    num_mismatch = 1.0 if any(c.get("status") == "contradicted" for c in num_checks) else 0.0
    ent_mismatch = 1.0 if any(c.get("status") == "contradicted" for c in ent_checks) else 0.0
    sem_mismatch = 1.0 if len(sem_flags) > 0 else 0.0
    ev_conf_norm = normalize_evidence_confidence(verdict_entry.get("evidence_confidence"))

    # --- Model-internal signals (prefer mapped claim-level signals; do NOT silently clone if unmapped) ---
    ppl_raw = None
    mean_ppl_raw = None
    mean_ent_raw = None
    max_ent_raw = None
    hs_input = None

    resolved_int_entry = internal_signal_entry
    if resolved_int_entry is None and isinstance(internal_signals_report, dict):
        for entry in internal_signals_report.get("claim_level_signals") or []:
            if not isinstance(entry, dict):
                continue
            if claim_id and entry.get("claim_id") == claim_id:
                resolved_int_entry = entry
                break
            if claim_text and entry.get("claim_text") == claim_text:
                resolved_int_entry = entry
                break

    if isinstance(resolved_int_entry, dict) and resolved_int_entry.get("mapping_status") == "mapped":
        ppl_raw = resolved_int_entry.get("perplexity")
        mean_ppl_raw = resolved_int_entry.get("mean_token_perplexity")
        mean_ent_raw = resolved_int_entry.get("mean_entropy")
        max_ent_raw = resolved_int_entry.get("max_entropy")
        if _is_valid_number(resolved_int_entry.get("hidden_state_mean_abs_z")):
            hs_input = {
                "mean_abs_z": resolved_int_entry.get("hidden_state_mean_abs_z"),
                "anomaly_token_count": resolved_int_entry.get("hidden_state_anomaly_tokens"),
                "token_count": resolved_int_entry.get("token_count"),
            }
    elif isinstance(internal_signals_report, dict) and internal_signals_report.get("status") == "success":
        # Fallback ONLY when report contains explicit direct raw signals and caller passes no claim entry
        sig_block = internal_signals_report.get("signals") or {}
        if not verdict_entry.get("claim_id"):
            ppl_b = sig_block.get("perplexity") or {}
            ent_b = sig_block.get("entropy") or {}
            hs_b = sig_block.get("hidden_states") or {}
            if ppl_b.get("status") == "success":
                ppl_raw = ppl_b.get("sequence_perplexity")
                mean_ppl_raw = ppl_b.get("mean_token_perplexity")
            if ent_b.get("status") == "success":
                mean_ent_raw = ent_b.get("mean_entropy")
                max_ent_raw = ent_b.get("max_entropy")
            if hs_b.get("status") == "success":
                hs_input = hs_b

    ppl_norm = normalize_perplexity(ppl_raw)
    ent_norm = normalize_entropy(mean_ent_raw)
    max_ent_norm = normalize_entropy(max_ent_raw)
    hs_norm = normalize_hidden_state_features(hs_input)

    features: dict[str, Any] = {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "scope": "claim",
        "claim_id": claim_id,
        "claim_text": claim_text,
        "verdict": verdict,
        "source_names": sorted(unique_sources),
        # Numeric vector keys
        "evidence_coverage": ev_cov_norm["normalized"],
        "evidence_coverage_missing": 1.0 if ev_cov_norm["is_missing"] else 0.0,
        "nli_entailment": nli_norm["entailment"],
        "nli_contradiction": nli_norm["contradiction"],
        "nli_neutral": nli_norm["neutral"],
        "nli_scores_missing": 1.0 if nli_norm["is_missing"] else 0.0,
        "num_supporting_passages": float(len(supporting)),
        "num_contradicting_passages": float(len(contradicting)),
        "retrieval_confidence_score": ret_conf_score,
        "retrieval_conflicting_flag": ret_conflicting,
        "retrieval_missing_flag": ret_missing,
        "evidence_source_diversity": float(len(unique_sources)),
        "verdict_supported": 1.0 if verdict == Verdict.SUPPORTED else 0.0,
        "verdict_contradicted": 1.0 if verdict == Verdict.CONTRADICTED else 0.0,
        "verdict_partially_supported": 1.0 if verdict == Verdict.PARTIALLY_SUPPORTED else 0.0,
        "verdict_insufficient": 1.0 if verdict == Verdict.INSUFFICIENT else 0.0,
        "verdict_not_verifiable": 1.0 if verdict == Verdict.NOT_VERIFIABLE else 0.0,
        "verifier_error_flag": 1.0 if (verdict_entry.get("unverified") or verdict_entry.get("verification_status") == "error") else 0.0,
        "nli_fallback_flag": 1.0 if verdict_entry.get("is_fallback") else 0.0,
        "numerical_mismatch_flag": num_mismatch,
        "entity_mismatch_flag": ent_mismatch,
        "semantic_inconsistency_flag": sem_mismatch,
        "evidence_confidence": ev_conf_norm["normalized"],
        # Raw & normalized internal signals
        "sequence_perplexity": ppl_norm["raw"],
        "mean_token_perplexity": mean_ppl_raw,
        "sequence_perplexity_norm": ppl_norm["normalized"],
        "perplexity_missing": 1.0 if ppl_norm["is_missing"] else 0.0,
        "mean_entropy": ent_norm["raw"],
        "max_entropy": max_ent_norm["raw"],
        "mean_entropy_norm": ent_norm["normalized"],
        "max_entropy_norm": max_ent_norm["normalized"],
        "entropy_missing": 1.0 if ent_norm["is_missing"] else 0.0,
        "hidden_state_mean_abs_z": hs_norm.get("raw_mean_abs_z"),
        "hidden_state_mean_abs_z_norm": hs_norm["mean_abs_z_norm"],
        "hidden_state_anomaly_rate": hs_norm["anomaly_rate"],
        "hidden_states_missing": 1.0 if hs_norm["is_missing"] else 0.0,
    }
    return features


def extract_answer_risk_features(
    claim_feature_list: list[dict[str, Any]],
    retrieval_report: Optional[dict[str, Any]] = None,
    internal_signals_report: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Aggregate answer-level risk features cleanly separated from claim-level dicts.
    Uses answer-level internal signals directly without mixing missing claim spans.
    """
    n = len(claim_feature_list)
    sig_block = (internal_signals_report or {}).get("signals") or {}
    ppl_b = sig_block.get("perplexity") or {}
    ent_b = sig_block.get("entropy") or {}
    hs_b = sig_block.get("hidden_states") or {}

    ans_ppl = ppl_b.get("sequence_perplexity") if ppl_b.get("status") == "success" else None
    ans_ent = ent_b.get("mean_entropy") if ent_b.get("status") == "success" else None
    ans_max_ent = ent_b.get("max_entropy") if ent_b.get("status") == "success" else None
    ans_hs_z = hs_b.get("max_abs_z_score") if hs_b.get("status") == "success" else None

    ppl_n = normalize_perplexity(ans_ppl)
    ent_n = normalize_entropy(ans_ent, vocab_size=ent_b.get("vocab_size"))
    max_ent_n = normalize_entropy(ans_max_ent, vocab_size=ent_b.get("vocab_size"))
    hs_n = normalize_hidden_state_features(hs_b if hs_b.get("status") == "success" else None)

    ret_class = (retrieval_report or {}).get("classification")
    ret_conf = _RETRIEVAL_CONF_SCORE.get(ret_class) if ret_class else None

    return {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "scope": "answer",
        "total_claims": n,
        "contradicted_fraction": round(sum(f["verdict_contradicted"] for f in claim_feature_list) / n, 4) if n else 0.0,
        "partial_fraction": round(sum(f["verdict_partially_supported"] for f in claim_feature_list) / n, 4) if n else 0.0,
        "insufficient_fraction": round(sum(f["verdict_insufficient"] + f["verdict_not_verifiable"] for f in claim_feature_list) / n, 4) if n else 0.0,
        "supported_fraction": round(sum(f["verdict_supported"] for f in claim_feature_list) / n, 4) if n else 0.0,
        "any_verifier_error": any(f["verifier_error_flag"] > 0 for f in claim_feature_list),
        "any_factual_mismatch": any((f["numerical_mismatch_flag"] > 0 or f["entity_mismatch_flag"] > 0) for f in claim_feature_list),
        "any_semantic_conflict": any(f["semantic_inconsistency_flag"] > 0 for f in claim_feature_list),
        "retrieval_confidence": ret_class,
        "retrieval_confidence_score": ret_conf,
        "sequence_perplexity": ppl_n["raw"],
        "sequence_perplexity_norm": ppl_n["normalized"],
        "mean_entropy": ent_n["raw"],
        "mean_entropy_norm": ent_n["normalized"],
        "max_entropy": max_ent_n["raw"],
        "max_entropy_norm": max_ent_n["normalized"],
        "hidden_state_max_abs_z": hs_n.get("raw_mean_abs_z"),
        "hidden_state_norm": hs_n["mean_abs_z_norm"],
        "perplexity_missing": 1.0 if ppl_n["is_missing"] else 0.0,
        "entropy_missing": 1.0 if ent_n["is_missing"] else 0.0,
        "hidden_states_missing": 1.0 if hs_n["is_missing"] else 0.0,
    }

