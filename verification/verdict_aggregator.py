"""
Dedicated Phase 4 claim-level verdict aggregation engine.

Combines transparent, rule-based checks across:
    - Evidence matching & relevance coverage
    - Batched NLI scores (entailment, contradiction, neutral)
    - Numerical, unit, date/year, and entity factual checks
    - Intra-response semantic consistency flags
    - Optional Gemini secondary opinion

Strictly distinguishes:
    - ``evidence_confidence`` (evidence coverage & factual consistency basis)
    - ``model_confidence`` (NLI model probability when genuinely available)
    - ``verdict`` (SUPPORTED, CONTRADICTED, INSUFFICIENT EVIDENCE,
                   PARTIALLY SUPPORTED, or NOT VERIFIABLE)

Never fabricates missing probabilities or marks failed verification Supported.
"""

import re
from typing import Optional

from config.settings import Verdict

_SUBJECTIVE_MARKERS = re.compile(
    r"\b(?:best|worst|most\s+beautiful|favorite|favourite|probably|perhaps|maybe|should\s+be|ought\s+to|i\s+think|in\s+my\s+opinion)\b",
    re.IGNORECASE,
)


def _is_non_verifiable_claim(claim_text: str) -> bool:
    """Detect inherently subjective/opinionated/predictive statements unsuitable for factual verification."""
    return bool(_SUBJECTIVE_MARKERS.search(claim_text or ""))


def map_verdict_taxonomy(
    verdict: str,
    is_error: bool = False,
    unsupported_includes_insufficient: bool = True,
) -> dict:
    """
    Map 5-level operational verdicts into clean 4-state internal taxonomy
    (SUPPORTED, CONTRADICTED, NOT_ESTABLISHED, NEUTRAL, plus ERROR) and
    3-label external classification (SUPPORTED, UNSUPPORTED, NEUTRAL, plus ERROR).
    """
    if is_error:
        return {
            "internal_status": "ERROR",
            "external_status": "ERROR",
            "unsupported_reason": None,
        }
    if verdict == Verdict.SUPPORTED:
        return {
            "internal_status": "SUPPORTED",
            "external_status": "SUPPORTED",
            "unsupported_reason": None,
        }
    if verdict == Verdict.CONTRADICTED:
        return {
            "internal_status": "CONTRADICTED",
            "external_status": "UNSUPPORTED",
            "unsupported_reason": "contradicted",
        }
    if verdict == Verdict.PARTIALLY_SUPPORTED:
        return {
            "internal_status": "NOT_ESTABLISHED",
            "external_status": "UNSUPPORTED" if unsupported_includes_insufficient else "NEUTRAL",
            "unsupported_reason": "partially_supported",
        }
    if verdict == Verdict.INSUFFICIENT:
        return {
            "internal_status": "NOT_ESTABLISHED",
            "external_status": "UNSUPPORTED" if unsupported_includes_insufficient else "NEUTRAL",
            "unsupported_reason": "not_established",
        }
    # Verdict.NOT_VERIFIABLE or non-factual neutral statement
    return {
        "internal_status": "NEUTRAL",
        "external_status": "NEUTRAL",
        "unsupported_reason": None,
    }


def _compute_evidence_confidence(
    evidence_coverage: Optional[float],
    numerical_checks: list[dict],
    entity_checks: list[dict],
    supporting_evidence: list[dict],
    contradicting_evidence: list[dict],
    is_error: bool,
) -> Optional[float]:
    """
    Compute non-fabricated evidence grounding strength [0.0, 1.0] from deterministic
    overlap and consistency ratios (returns None when verification errored or no evidence existed).
    """
    if is_error:
        return None
    all_checks = numerical_checks + entity_checks
    has_any_signal = (
        evidence_coverage is not None
        or len(all_checks) > 0
        or len(supporting_evidence) > 0
        or len(contradicting_evidence) > 0
    )
    if not has_any_signal:
        return None

    base = float(evidence_coverage) if evidence_coverage is not None else (
        1.0 if (supporting_evidence or contradicting_evidence) else 0.0
    )
    if all_checks:
        consistent = sum(1 for c in all_checks if c["status"] == "consistent")
        contradicted = sum(1 for c in all_checks if c["status"] == "contradicted")
        check_ratio = max(0.0, (consistent - contradicted) / len(all_checks))
        return round(min(1.0, max(0.0, 0.5 * base + 0.5 * check_ratio)), 4)
    return round(min(1.0, max(0.0, base)), 4)


def aggregate_claim_verdict(
    claim_data: dict,
    nli_result: dict,
    entailment_threshold: float = 0.7,
    contradiction_threshold: float = 0.7,
    verifier_model: str = "cross-encoder/nli-deberta-v3-base",
    factual_analysis: Optional[dict] = None,
    semantic_flags: Optional[list[dict]] = None,
    gemini_result: Optional[dict] = None,
    evidence_coverage: Optional[float] = None,
    has_conflicting_sources: bool = False,
    enable_five_level: bool = True,
    unsupported_includes_insufficient: bool = True,
) -> dict:
    """
    Aggregate all verification signals for a single claim into a structured verdict record.
    """
    claim_id = claim_data.get("claim_id", "")
    claim_text = claim_data.get("claim_text", "")

    verif_status_raw = nli_result.get("verification_status", "verified")
    agg_label = nli_result.get("aggregate_label", "neutral")
    is_error = verif_status_raw == "error" or agg_label in ("error", "unverified")
    is_fallback = bool(nli_result.get("is_fallback", False))
    actual_verifier = nli_result.get("verifier_used") or verifier_model
    requested_verifier = nli_result.get("verifier_requested") or verifier_model
    error_msg = nli_result.get("error")

    per_ev = nli_result.get("per_evidence_results", [])
    supporting_evidence: list[dict] = []
    contradicting_evidence: list[dict] = []
    all_evidence_list: list[dict] = []

    best_nli_scores: Optional[dict] = None
    best_ent = nli_result.get("entailment_score")
    best_con = nli_result.get("contradiction_score")
    best_neu = nli_result.get("neutral_score")

    for ev in per_ev:
        scores = ev.get("scores", {})
        entry = {
            "chunk_id": ev.get("evidence_chunk_id", ""),
            "source_name": ev.get("source_name", "unknown"),
            "page_number": ev.get("page_number"),
            "section": ev.get("section"),
            "retrieved_via": ev.get("retrieved_via", "initial"),
            "text": ev.get("evidence_text", ""),
            "nli_label": ev.get("label", ""),
            "nli_scores": scores,
        }
        all_evidence_list.append(entry)

        ent_val = float(scores.get("entailment", 0.0)) if scores else 0.0
        con_val = float(scores.get("contradiction", 0.0)) if scores else 0.0
        if ent_val >= entailment_threshold and ent_val >= con_val:
            supporting_evidence.append(entry)
        elif con_val >= contradiction_threshold and con_val > ent_val:
            contradicting_evidence.append(entry)

    # Best NLI scores strictly from real model (never fabricated on error or heuristic fallback)
    if not is_error and not is_fallback and per_ev:
        best_nli_scores = {
            "entailment": round(float(best_ent), 4) if best_ent is not None else None,
            "contradiction": round(float(best_con), 4) if best_con is not None else None,
            "neutral": round(float(best_neu), 4) if best_neu is not None else None,
        }

    factual = factual_analysis or {"numerical_checks": [], "entity_checks": [], "status": "not_applicable"}
    numerical_checks = factual.get("numerical_checks", [])
    entity_checks = factual.get("entity_checks", [])
    sem_flags = list(semantic_flags or [])

    num_contra = [c for c in numerical_checks if c["status"] == "contradicted"]
    num_unver = [c for c in numerical_checks if c["status"] == "unverified"]
    num_ok = [c for c in numerical_checks if c["status"] == "consistent"]
    ent_contra = [c for c in entity_checks if c["status"] == "contradicted"]
    ent_unver = [c for c in entity_checks if c["status"] == "unverified"]
    ent_ok = [c for c in entity_checks if c["status"] == "consistent"]

    reasons: list[str] = []

    if is_error:
        verdict = Verdict.INSUFFICIENT
        model_confidence = None
        reasons.append(f"NLI verification failed ({error_msg or 'unknown error'}); marked unverified.")
    else:
        nli_supports = (
            agg_label == "entailment"
            and best_ent is not None
            and float(best_ent) >= entailment_threshold
        )
        nli_contradicts = (
            agg_label == "contradiction"
            and best_con is not None
            and float(best_con) >= contradiction_threshold
        )

        # Deterministic factual conflicts (numbers, dates, units, entities)
        factual_contradicted = len(num_contra) > 0 or len(ent_contra) > 0
        factual_partial = (len(num_ok) + len(ent_ok)) > 0 and (len(num_unver) + len(ent_unver)) > 0

        # Gemini secondary signal (if valid)
        gemini_verdict = None
        if gemini_result and not gemini_result.get("unverified"):
            gemini_verdict = gemini_result.get("verdict")

        if enable_five_level:
            # Priority 1: Subjectivity / opinionated / un-evaluable claim without direct entailment or conflict -> NOT VERIFIABLE
            if _is_non_verifiable_claim(claim_text) and not nli_supports and not nli_contradicts and not factual_contradicted:
                verdict = Verdict.NOT_VERIFIABLE
                reasons.append("Claim is subjective/opinionated and cannot be factually verified.")
            # Priority 2: Complete absence of relevant matched evidence (unless NLI already evaluated)
            elif not per_ev and not factual_contradicted:
                if evidence_coverage == 0.0 and claim_data.get("claim_types") == ["general"]:
                    verdict = Verdict.NOT_VERIFIABLE
                    reasons.append("No relevant evidence passages matched this claim.")
                else:
                    verdict = Verdict.INSUFFICIENT
                    reasons.append("No matching evidence was retrieved; Insufficient Evidence does not mean false.")
            # Priority 3: Conflicting signals (both supporting evidence AND contradicting/missing factual checks or source conflict)
            elif (
                (supporting_evidence and contradicting_evidence)
                or (nli_supports and factual_contradicted)
                or (has_conflicting_sources and supporting_evidence)
                or (nli_supports and factual_partial)
                or (
                    not nli_contradicts
                    and not factual_contradicted
                    and gemini_verdict == Verdict.PARTIALLY_SUPPORTED
                    and (supporting_evidence or num_ok or ent_ok)
                )
            ):
                verdict = Verdict.PARTIALLY_SUPPORTED
                reasons.append(
                    "Evidence supports part of the claim while other factual components or sources conflict or remain unverified."
                )
            # Priority 4: Clear contradiction (NLI contradiction or numerical/date/entity contradiction)
            elif nli_contradicts or (factual_contradicted and not supporting_evidence):
                verdict = Verdict.CONTRADICTED
                if factual_contradicted:
                    reasons.append("Factual consistency check detected a numerical, date, or entity contradiction against evidence.")
                else:
                    reasons.append("NLI verifier detected direct contradiction with retrieved evidence.")
            # Priority 5: Full support across NLI and consistency checks
            elif nli_supports and not contradicting_evidence and not factual_contradicted:
                verdict = Verdict.SUPPORTED
                reasons.append("Retrieved evidence entails the claim cleanly with no factual contradictions.")
            else:
                verdict = Verdict.INSUFFICIENT
                reasons.append("Retrieved evidence neither confirms nor refutes the claim sufficiently.")
        else:
            # Strict 3-level compatibility mode (e.g., FEVER / RAGTruth 3-class evaluation)
            if nli_supports and not factual_contradicted:
                verdict = Verdict.SUPPORTED
                reasons.append("Retrieved evidence entails the claim.")
            elif nli_contradicts or (factual_contradicted and not supporting_evidence):
                verdict = Verdict.CONTRADICTED
                reasons.append("Evidence contradicts the claim.")
            else:
                verdict = Verdict.INSUFFICIENT
                reasons.append("Insufficient evidence to confirm or refute.")

        # Model confidence reported strictly for real non-fallback NLI predictions
        if is_fallback:
            model_confidence = None
        elif verdict == Verdict.SUPPORTED:
            model_confidence = round(float(best_ent), 4) if best_ent is not None else None
        elif verdict == Verdict.CONTRADICTED:
            model_confidence = round(float(best_con), 4) if best_con is not None else None
        elif verdict == Verdict.PARTIALLY_SUPPORTED:
            vals = [v for v in (best_ent, best_con) if v is not None]
            model_confidence = round(float(max(vals)), 4) if vals else None
        else:
            model_confidence = None

    if sem_flags:
        reasons.append(f"Intra-response semantic consistency note: {sem_flags[0]['explanation']}")
    if gemini_result and not gemini_result.get("unverified"):
        reasons.append(f"Secondary Gemini check: {gemini_result.get('verdict')} — {gemini_result.get('explanation', '')[:120]}")

    evidence_confidence = _compute_evidence_confidence(
        evidence_coverage=evidence_coverage,
        numerical_checks=numerical_checks,
        entity_checks=entity_checks,
        supporting_evidence=supporting_evidence,
        contradicting_evidence=contradicting_evidence,
        is_error=is_error,
    )

    verification_status = "error" if is_error else ("fallback" if is_fallback else "completed")
    taxonomy = map_verdict_taxonomy(
        verdict=verdict,
        is_error=is_error,
        unsupported_includes_insufficient=unsupported_includes_insufficient,
    )

    sup_ids = {id(x) for x in supporting_evidence}
    con_ids = {id(x) for x in contradicting_evidence}
    evidence_citations = [
        {
            "chunk_id": ev.get("chunk_id", ""),
            "source_name": ev.get("source_name", "unknown"),
            "page_number": ev.get("page_number"),
            "section": ev.get("section"),
            "retrieved_via": ev.get("retrieved_via", "initial"),
            "support_role": (
                "supporting" if id(ev) in sup_ids
                else ("contradicting" if id(ev) in con_ids else "context")
            ),
            "text_excerpt": (ev.get("text") or "")[:280],
            "nli_label": ev.get("nli_label", ""),
            "nli_scores": ev.get("nli_scores", {}),
        }
        for ev in all_evidence_list
    ]

    return {
        "claim_id": claim_id,
        "claim_text": claim_text,
        "span_start": claim_data.get("span_start"),
        "span_end": claim_data.get("span_end"),
        "matched_text": claim_data.get("matched_text"),
        "claim_types": claim_data.get("claim_types", ["general"]),
        "verdict": verdict,
        "internal_status": taxonomy["internal_status"],
        "external_status": taxonomy["external_status"],
        "unsupported_reason": taxonomy["unsupported_reason"],
        "evidence_citations": evidence_citations,
        "evidence_confidence": evidence_confidence,
        "model_confidence": model_confidence,
        # Backward-compatible scalar alias (only populated from genuine NLI scores)
        "confidence": model_confidence,
        "nli_scores": best_nli_scores,
        "supporting_evidence": supporting_evidence,
        "contradicting_evidence": contradicting_evidence,
        "evidence": all_evidence_list,
        "evidence_coverage": evidence_coverage,
        "numerical_checks": numerical_checks,
        "entity_checks": entity_checks,
        "semantic_consistency_flags": sem_flags,
        "gemini_verification": gemini_result,
        "explanation": " ".join(reasons).strip(),
        "verifier": actual_verifier,
        "verifier_requested": requested_verifier,
        "is_fallback": is_fallback,
        "verification_status": verification_status,
        "unverified": is_error,
        "error": error_msg,
        "aggregate_nli_label": agg_label,
    }
