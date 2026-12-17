"""
Verdict mapper and Phase 4 claim-verification orchestrator.

Coordinates evidence-to-claim matching, batched NLI inference, numerical/date/entity
factual consistency checks, intra-response semantic consistency analysis, optional
Gemini secondary verification, and transparent 5-level verdict aggregation.
"""

import logging
import time
from typing import Optional

from config.settings import Verdict

logger = logging.getLogger(__name__)


def map_nli_to_verdict(
    nli_label: str,
    entailment_score: Optional[float] = None,
    contradiction_score: Optional[float] = None,
    entailment_threshold: float = 0.7,
    contradiction_threshold: float = 0.7,
) -> str:
    """
    Map a raw NLI label cleanly to an operational verdict (backward-compatible helper).
    """
    nli_label = (nli_label or "").lower().strip()

    if nli_label in ("error", "unverified"):
        return Verdict.INSUFFICIENT

    if nli_label == "entailment":
        if entailment_score is not None and entailment_score < entailment_threshold:
            return Verdict.INSUFFICIENT
        return Verdict.SUPPORTED

    if nli_label == "contradiction":
        if contradiction_score is not None and contradiction_score < contradiction_threshold:
            return Verdict.INSUFFICIENT
        return Verdict.CONTRADICTED

    return Verdict.INSUFFICIENT


def create_claim_verdict(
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
    enable_five_level: bool = False,
) -> dict:
    """
    Create a structured claim verification record (backward-compatible entrypoint).
    """
    from verification.verdict_aggregator import aggregate_claim_verdict

    return aggregate_claim_verdict(
        claim_data=claim_data,
        nli_result=nli_result,
        entailment_threshold=entailment_threshold,
        contradiction_threshold=contradiction_threshold,
        verifier_model=verifier_model,
        factual_analysis=factual_analysis,
        semantic_flags=semantic_flags,
        gemini_result=gemini_result,
        evidence_coverage=evidence_coverage,
        has_conflicting_sources=has_conflicting_sources,
        enable_five_level=enable_five_level,
    )


def compute_overall_verification_status(
    verdicts: list[dict],
    verification_status: str = "verified",
    errors: Optional[list[str]] = None,
    abstained: bool = False,
) -> dict:
    """
    Explicit, documented response-level aggregation over 5-level claim verdicts.

    Aggregation rule (evaluated in priority order):
        1. Error / Unverified -> Verification Incomplete (Error)
        2. 0 claims -> Abstained (No Verified Claims) / No Verifiable Claims
        3. Contradicted > 0 -> Contains Contradicted Claims
        4. Partially Supported > 0 or (Supported > 0 and Insufficient/NotVerifiable > 0)
           -> Partially Supported (Mixed)
        5. All Not Verifiable -> Claims Not Verifiable
        6. All Insufficient -> Insufficient Evidence (does NOT mean false)
        7. All Supported -> All Claims Supported (or Heuristic Fallback — Not NLI)
    """
    total = len(verdicts)
    supported = sum(1 for v in verdicts if v.get("verdict") == Verdict.SUPPORTED and not v.get("unverified"))
    contradicted = sum(1 for v in verdicts if v.get("verdict") == Verdict.CONTRADICTED and not v.get("unverified"))
    insufficient = sum(1 for v in verdicts if v.get("verdict") == Verdict.INSUFFICIENT and not v.get("unverified"))
    partially_supported = sum(1 for v in verdicts if v.get("verdict") == Verdict.PARTIALLY_SUPPORTED and not v.get("unverified"))
    not_verifiable = sum(1 for v in verdicts if v.get("verdict") == Verdict.NOT_VERIFIABLE and not v.get("unverified"))
    unverified_err = sum(1 for v in verdicts if v.get("unverified") or v.get("verification_status") == "error")
    used_fallback = any(v.get("is_fallback") for v in verdicts)

    rule_doc = (
        "Priority aggregation: (1) any verifier error -> Verification Incomplete; "
        "(2) 0 claims -> Abstained / No Verifiable Claims; "
        "(3) Contradicted > 0 -> Contains Contradicted Claims (distinguishing minority "
        "contradictions alongside supported claims from majority/complete contradiction); "
        "(4) Partially Supported or mixed Supported + Insufficient/NotVerifiable -> Partially Supported (Mixed); "
        "(5) all Not Verifiable -> Claims Not Verifiable; "
        "(6) all Insufficient -> Insufficient Evidence (does not mean false); "
        "(7) all Supported -> All Claims Supported (or Heuristic Fallback if NLI was not used)."
    )

    if verification_status == "error" or unverified_err > 0:
        label = "Verification Incomplete (Error)"
        category_code = "VERIFICATION_ERROR"
        severity = "error"
        detail = errors[0] if errors else "Verifier failed; unverified claims are NOT marked Supported."
    elif total == 0:
        if abstained:
            label = "Abstained (No Verified Claims)"
            category_code = "ABSTAINED_NO_CLAIMS"
            severity = "warning"
            detail = "The system abstained because adequate supporting evidence was not available."
        else:
            label = "No Verifiable Claims"
            category_code = "NO_VERIFIABLE_CLAIMS"
            severity = "neutral"
            detail = "No atomic factual claims were extracted for verification."
    elif contradicted > 0:
        label = "Contains Contradicted Claims"
        if supported > contradicted:
            category_code = "MINORITY_CONTRADICTION_MIXED"
            severity = "warning"
            detail = (
                f"Minority contradiction: {contradicted} of {total} claim(s) conflict with evidence, "
                f"while {supported} remain supported (isolated contradiction does not invalidate supported claims)."
            )
        else:
            category_code = "CONTRADICTED"
            severity = "error"
            detail = (
                f"{contradicted} of {total} claim(s) conflict with retrieved evidence "
                f"({supported} supported, {partially_supported} partial, {insufficient} insufficient)."
            )
    elif partially_supported > 0 or (supported > 0 and (insufficient > 0 or not_verifiable > 0)):
        label = "Partially Supported (Mixed)"
        category_code = "PARTIALLY_SUPPORTED_MIXED"
        severity = "warning"
        detail = (
            f"{supported} fully supported, {partially_supported} partially supported, "
            f"{insufficient + not_verifiable} insufficient/not verifiable (does not mean false)."
        )
    elif not_verifiable > 0 and insufficient == 0:
        label = "Claims Not Verifiable"
        category_code = "NOT_VERIFIABLE"
        severity = "neutral"
        detail = f"{not_verifiable} claim(s) could not be reasonably evaluated using available evidence or methods."
    elif insufficient > 0 or (insufficient + not_verifiable) > 0:
        label = "Insufficient Evidence"
        category_code = "INSUFFICIENT_EVIDENCE"
        severity = "warning"
        detail = (
            f"Retrieved evidence neither confirms nor refutes {insufficient + not_verifiable} claim(s). "
            "Insufficient Evidence does not mean false."
        )
    elif used_fallback:
        label = "Supported (Heuristic Fallback — Not NLI)"
        category_code = "SUPPORTED_FALLBACK"
        severity = "warning"
        detail = f"{supported}/{total} claims matched lexical heuristic fallback; NLI Cross-Encoder was not used."
    else:
        label = "All Claims Supported"
        category_code = "ALL_SUPPORTED"
        severity = "success"
        detail = f"All {supported}/{total} extracted claim(s) are supported by the retrieved evidence."

    fractions = {
        "supported": round(supported / total, 4) if total else 0.0,
        "contradicted": round(contradicted / total, 4) if total else 0.0,
        "partially_supported": round(partially_supported / total, 4) if total else 0.0,
        "insufficient": round(insufficient / total, 4) if total else 0.0,
        "not_verifiable": round(not_verifiable / total, 4) if total else 0.0,
        "unverified_error": round(unverified_err / total, 4) if total else 0.0,
    }

    ext_sup = sum(1 for v in verdicts if not v.get("unverified") and v.get("external_status", "SUPPORTED" if v.get("verdict") == Verdict.SUPPORTED else "UNSUPPORTED") == "SUPPORTED")
    ext_unsup = sum(1 for v in verdicts if not v.get("unverified") and v.get("external_status", "UNSUPPORTED" if v.get("verdict") in (Verdict.CONTRADICTED, Verdict.INSUFFICIENT, Verdict.PARTIALLY_SUPPORTED) else "NEUTRAL") == "UNSUPPORTED")
    ext_neu = sum(1 for v in verdicts if not v.get("unverified") and v.get("external_status", "NEUTRAL" if v.get("verdict") == Verdict.NOT_VERIFIABLE else "") == "NEUTRAL")

    if unverified_err > 0 or verification_status == "error":
        overall_ext_label = "ERROR"
    elif total == 0:
        overall_ext_label = "NEUTRAL" if abstained else "NO_CLAIMS"
    elif ext_unsup > 0:
        overall_ext_label = "UNSUPPORTED"
    elif ext_sup > 0:
        overall_ext_label = "SUPPORTED"
    else:
        overall_ext_label = "NEUTRAL"

    return {
        "label": label,
        "category_code": category_code,
        "severity": severity,
        "detail": detail,
        "aggregation_rule": rule_doc,
        "fractions": fractions,
        "counts": {
            "total": total,
            "supported": supported,
            "contradicted": contradicted,
            "insufficient": insufficient,
            "partially_supported": partially_supported,
            "not_verifiable": not_verifiable,
            "unverified_error": unverified_err,
        },
        "external_3label_summary": {
            "overall_label": overall_ext_label,
            "supported": ext_sup,
            "unsupported": ext_unsup,
            "neutral": ext_neu,
            "error": unverified_err,
            "unsupported_breakdown": {
                "contradicted": contradicted,
                "not_established": insufficient + partially_supported,
            },
        },
    }


def verify_all_claims(
    claims: list[dict],
    evidence_chunks: list[dict],
    nli_model_name: str = "cross-encoder/nli-deberta-v3-base",
    nli_device: str = "cpu",
    entailment_threshold: float = 0.7,
    contradiction_threshold: float = 0.7,
    allow_fallback: bool = False,
    abstained: bool = False,
    batch_size: int = 16,
    retriever_manager=None,
    retrieval_method: str = "hybrid",
    alpha: float = 0.5,
    match_evidence: bool = False,
    enable_factual_checks: bool = True,
    enable_semantic_consistency: bool = True,
    use_llm_verifier: bool = False,
    llm_model_name: str = "gemini-3.8-flash",
    api_key: Optional[str] = None,
    enable_five_level: bool = True,
    unsupported_includes_insufficient: bool = True,
) -> dict:
    """
    Verify all extracted claims against evidence using batched NLI + Phase 4 analyzers.
    """
    from verification.nli_verifier import verify_claims_batch, get_nli_status
    from verification.evidence_matcher import match_evidence_to_claims
    from verification.factual_consistency import analyze_factual_consistency
    from verification.semantic_consistency import analyze_semantic_consistency
    from verification.llm_verifier import verify_claim_with_llm
    from verification.verdict_aggregator import aggregate_claim_verdict

    start = time.time()

    # 1. Intra-response semantic consistency across all extracted claims
    semantic_report = (
        analyze_semantic_consistency(claims)
        if enable_semantic_consistency and claims
        else {"is_consistent": True, "conflicts": [], "per_claim_flags": {}}
    )

    # 2. Evidence-to-claim matching (filtering unrelated chunks when enabled)
    if match_evidence and claims:
        matched_items = match_evidence_to_claims(
            claims=claims,
            evidence_chunks=evidence_chunks,
            retriever_manager=retriever_manager,
            retrieval_method=retrieval_method,
            alpha=alpha,
        )
        claim_ev_pairs = [(m["claim"], m["matched_evidence"]) for m in matched_items]
    else:
        from retrieval.confidence import detect_conflicting_passages
        matched_items = []
        for c in claims:
            evs = list(evidence_chunks or [])
            matched_items.append({
                "claim": c,
                "matched_evidence": evs,
                "evidence_coverage": None,
                "conflicting_sources": detect_conflicting_passages(evs) if len(evs) >= 2 else [],
                "has_conflicting_evidence": len(evs) >= 2 and bool(detect_conflicting_passages(evs)),
            })
        claim_ev_pairs = [(c, list(evidence_chunks or [])) for c in claims]

    # 3. True batched NLI inference across ALL claim x matched_evidence pairs
    nli_results = verify_claims_batch(
        claim_evidence_list=claim_ev_pairs,
        model_name=nli_model_name,
        device=nli_device,
        allow_fallback=allow_fallback,
        batch_size=batch_size,
    ) if claims else []

    # 4. Run factual checks, optional Gemini secondary check, and aggregate per claim
    verdicts: list[dict] = []
    errors: list[str] = []

    for claim, matched_info, nli_res in zip(claims, matched_items, nli_results):
        claim_ev = matched_info["matched_evidence"]
        factual_res = (
            analyze_factual_consistency(claim.get("claim_text", ""), claim_ev)
            if enable_factual_checks
            else {"numerical_checks": [], "entity_checks": [], "status": "not_applicable"}
        )

        gemini_res = None
        if use_llm_verifier and claim_ev and nli_res.get("verification_status") != "error":
            gemini_res = verify_claim_with_llm(
                claim=claim.get("claim_text", ""),
                evidence_chunks=claim_ev,
                model_name=llm_model_name,
                api_key=api_key,
            )

        sem_flags = semantic_report.get("per_claim_flags", {}).get(claim.get("claim_id", ""), [])

        verdict = aggregate_claim_verdict(
            claim_data=claim,
            nli_result=nli_res,
            entailment_threshold=entailment_threshold,
            contradiction_threshold=contradiction_threshold,
            verifier_model=nli_model_name,
            factual_analysis=factual_res,
            semantic_flags=sem_flags,
            gemini_result=gemini_res,
            evidence_coverage=matched_info.get("evidence_coverage"),
            has_conflicting_sources=matched_info.get("has_conflicting_evidence", False),
            enable_five_level=enable_five_level,
            unsupported_includes_insufficient=unsupported_includes_insufficient,
        )
        verdicts.append(verdict)
        if verdict.get("error") and verdict["error"] not in errors:
            errors.append(verdict["error"])

    latency_ms = round((time.time() - start) * 1000, 1)

    if verdicts:
        verifier_used = verdicts[0]["verifier"]
        is_fallback = any(v.get("is_fallback") for v in verdicts)
        has_error = any(v.get("verification_status") == "error" for v in verdicts)
        verif_status = "error" if has_error else ("fallback" if is_fallback else "verified")
    else:
        nli_status = get_nli_status(nli_model_name, nli_device, allow_fallback=allow_fallback)
        verifier_used = nli_status["verifier_used"]
        is_fallback = nli_status["is_fallback"]
        if nli_status["load_error"] and not is_fallback:
            errors.append(nli_status["load_error"])
            verif_status = "error"
        else:
            verif_status = "no_claims"

    unverified_err_count = sum(1 for v in verdicts if v.get("unverified"))
    fallback_count = sum(1 for v in verdicts if v.get("is_fallback"))

    summary = {
        "total_claims": len(verdicts),
        "supported": sum(1 for v in verdicts if v["verdict"] == Verdict.SUPPORTED and not v.get("unverified")),
        "contradicted": sum(1 for v in verdicts if v["verdict"] == Verdict.CONTRADICTED and not v.get("unverified")),
        "insufficient": sum(1 for v in verdicts if v["verdict"] == Verdict.INSUFFICIENT and not v.get("unverified")),
        "partially_supported": sum(1 for v in verdicts if v["verdict"] == Verdict.PARTIALLY_SUPPORTED and not v.get("unverified")),
        "not_verifiable": sum(1 for v in verdicts if v["verdict"] == Verdict.NOT_VERIFIABLE and not v.get("unverified")),
        "unverified_error": unverified_err_count,
        "fallback_count": fallback_count,
    }
    if summary["total_claims"] > 0:
        total_c = summary["total_claims"]
        summary["grounding_rate"] = round(summary["supported"] / total_c, 4)
        summary["contradiction_rate"] = round(summary["contradicted"] / total_c, 4)
        summary["insufficient_rate"] = round(summary["insufficient"] / total_c, 4)
        summary["partially_supported_rate"] = round(summary["partially_supported"] / total_c, 4)
        summary["not_verifiable_rate"] = round(summary["not_verifiable"] / total_c, 4)
        summary["error_rate"] = round(summary["unverified_error"] / total_c, 4)
    else:
        summary["grounding_rate"] = 0.0
        summary["contradiction_rate"] = 0.0
        summary["insufficient_rate"] = 0.0
        summary["partially_supported_rate"] = 0.0
        summary["not_verifiable_rate"] = 0.0
        summary["error_rate"] = 0.0

    overall_assessment = compute_overall_verification_status(
        verdicts=verdicts,
        verification_status=verif_status,
        errors=errors,
        abstained=abstained,
    )

    logger.info(
        "Verification complete (%s, verifier=%s): %d claims — %d supported, %d contradicted, "
        "%d partial, %d insufficient, %d not_verifiable, %d error (%.1fms)",
        verif_status, verifier_used,
        summary["total_claims"], summary["supported"],
        summary["contradicted"], summary["partially_supported"],
        summary["insufficient"], summary["not_verifiable"],
        summary["unverified_error"], latency_ms,
    )

    return {
        "verdicts": verdicts,
        "summary": summary,
        "semantic_consistency": semantic_report,
        "verification_status": verif_status,
        "verifier_requested": nli_model_name,
        "verifier_used": verifier_used,
        "is_fallback": is_fallback,
        "errors": errors,
        "overall_assessment": overall_assessment,
        "latency_ms": latency_ms,
    }
