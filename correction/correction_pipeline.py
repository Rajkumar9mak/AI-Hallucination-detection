"""
Hallucination correction pipeline for the RAG system.

Orchestrates correction strategies for claims that are Contradicted
or have Insufficient Evidence.
"""

import logging
import re
import time
from typing import Optional

from config.settings import Verdict
from correction.re_retrieval import re_retrieve_for_claim
from correction.regeneration import regenerate_claim

logger = logging.getLogger(__name__)


def merge_evidence_chunks(
    initial_chunks: list[dict],
    additional_chunks: list[dict],
) -> list[dict]:
    """
    Merge initial and re-retrieved evidence chunks, deduplicating by chunk_id
    (or source+page+text fallback) while preserving provenance.
    """
    merged: list[dict] = []
    seen_keys: set = set()

    def _chunk_key(c: dict):
        cid = c.get("chunk_id")
        if cid:
            return ("id", cid)
        return ("txt", c.get("source_name", ""), c.get("page_number"), c.get("text", ""))

    for chunk in initial_chunks or []:
        key = _chunk_key(chunk)
        if key not in seen_keys:
            seen_keys.add(key)
            entry = dict(chunk)
            entry.setdefault("retrieved_via", "initial")
            merged.append(entry)

    for chunk in additional_chunks or []:
        key = _chunk_key(chunk)
        if key not in seen_keys:
            seen_keys.add(key)
            entry = dict(chunk)
            entry["retrieved_via"] = chunk.get("retrieved_via", "re_retrieval")
            merged.append(entry)

    return merged


def _replace_claim_in_answer(
    answer: str,
    claim: dict,
    replacement: str = "",
) -> tuple[str, bool]:
    """
    Perform a targeted span/substring edit on a single claim inside ``answer``.

    Prefers exact verified span alignment when available, falling back to exact
    claim text or stripped-period matching so unrelated claims remain intact.
    """
    span_start = claim.get("span_start")
    span_end = claim.get("span_end")
    matched_text = claim.get("matched_text")
    claim_text = claim.get("claim_text", "")

    if (
        isinstance(span_start, int)
        and isinstance(span_end, int)
        and 0 <= span_start < span_end <= len(answer)
    ):
        slice_txt = answer[span_start:span_end]
        if matched_text is None or slice_txt == matched_text:
            updated = answer[:span_start] + replacement + answer[span_end:]
            return updated, True

    for candidate in (claim_text, claim_text.rstrip(".!?").strip()):
        if candidate and candidate in answer:
            return answer.replace(candidate, replacement, 1), True

    return answer, False


def _cleanup_answer_whitespace(text: str) -> str:
    """Normalize whitespace and punctuation artifacts after targeted edits."""
    cleaned = re.sub(r"\n{3,}", "\n\n", text)
    cleaned = re.sub(r"  +", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;!?])", r"\1", cleaned)
    return cleaned.strip()


def identify_problematic_claims(verdicts: list[dict]) -> list[dict]:
    """
    Identify claims that need correction.

    Args:
        verdicts: List of claim verdict dicts.

    Returns:
        List of verdict dicts where verdict is Contradicted or Insufficient.
    """
    problematic = [
        v for v in verdicts
        if v["verdict"] != Verdict.SUPPORTED
    ]
    logger.info(
        "Identified %d problematic claim(s) out of %d",
        len(problematic), len(verdicts),
    )
    return problematic


def correct_claims(
    original_answer: str,
    verdicts: list[dict],
    evidence_chunks: list[dict],
    retriever_manager=None,
    llm_config: Optional[dict] = None,
    strategy: str = "hybrid",
) -> dict:
    """
    Apply correction strategies to problematic claims while preserving evidence lineage.

    Strategies:
        - "re_retrieval": Fetch additional claim-targeted evidence and perform targeted edits.
        - "regeneration": Prefer targeted claim replacement; regenerate constrained to evidence only when needed.
        - "removal": Remove problematic claims using targeted span edits.
        - "abstention": Preserve factual body and add explicit verification notes.
        - "hybrid": Re-retrieve for problematic claims, apply targeted edits for contradicted claims,
                    and add abstention notes for claims that remain insufficient.

    Returns:
        Dict with corrected_answer, original_answer, correction_actions, strategy,
        evidence_used (initial + re-retrieved), additional_evidence, abstained,
        latency_ms, claims_corrected.
    """
    start = time.time()
    base_evidence = merge_evidence_chunks(evidence_chunks, [])

    problematic = identify_problematic_claims(verdicts)

    if not problematic:
        return {
            "corrected_answer": original_answer,
            "correction_actions": [],
            "strategy": strategy,
            "original_answer": original_answer,
            "evidence_used": base_evidence,
            "additional_evidence": [],
            "abstained": False,
            "latency_ms": round((time.time() - start) * 1000, 1),
            "claims_corrected": 0,
        }

    if llm_config is None:
        llm_config = {}

    actions: list[dict] = []
    additional_evidence: list[dict] = []
    abstained = False

    if strategy == "removal":
        corrected, acts = _apply_removal(original_answer, problematic)
        actions.extend(acts)
        if "no verified content remains" in corrected.lower():
            abstained = True
    elif strategy == "abstention":
        corrected, acts = _apply_abstention(original_answer, problematic)
        actions.extend(acts)
        abstained = True
    elif strategy == "regeneration":
        corrected, acts, abstained = _apply_regeneration(
            original_answer, verdicts, base_evidence, llm_config
        )
        actions.extend(acts)
    elif strategy == "re_retrieval":
        corrected, acts, additional_evidence, abstained = _apply_re_retrieval(
            original_answer, verdicts, problematic, base_evidence,
            retriever_manager, llm_config,
        )
        actions.extend(acts)
    elif strategy == "hybrid":
        corrected, acts, additional_evidence, abstained = _apply_hybrid(
            original_answer, verdicts, base_evidence,
            retriever_manager, llm_config,
        )
        actions.extend(acts)
    else:
        raise ValueError(f"Unknown correction strategy: {strategy}")

    evidence_used = merge_evidence_chunks(base_evidence, additional_evidence)
    latency_ms = round((time.time() - start) * 1000, 1)

    result = {
        "corrected_answer": corrected,
        "correction_actions": actions,
        "strategy": strategy,
        "original_answer": original_answer,
        "evidence_used": evidence_used,
        "additional_evidence": additional_evidence,
        "abstained": abstained,
        "latency_ms": latency_ms,
        "claims_corrected": len(actions),
    }

    logger.info(
        "Correction complete: %d action(s) using '%s' strategy, %d total evidence chunks (%.1fms)",
        len(actions), strategy, len(evidence_used), latency_ms,
    )
    return result


# ------------------------------------------------------------------
# Correction strategies
# ------------------------------------------------------------------

def _apply_removal(
    answer: str, problematic: list[dict]
) -> tuple[str, list[dict]]:
    """Remove unsupported/contradicted claims using targeted span replacement."""
    actions: list[dict] = []
    corrected = answer

    # Apply span removals from end to start when spans exist so indices stay valid
    with_spans = [
        c for c in problematic
        if isinstance(c.get("span_start"), int) and isinstance(c.get("span_end"), int)
    ]
    without_spans = [c for c in problematic if c not in with_spans]
    ordered = sorted(with_spans, key=lambda c: c["span_start"], reverse=True) + without_spans

    for claim in ordered:
        claim_text = claim["claim_text"]
        updated, replaced = _replace_claim_in_answer(corrected, claim, "")
        if replaced:
            corrected = updated
            actions.append({
                "claim_id": claim["claim_id"],
                "claim_text": claim_text,
                "action": "removed",
                "verdict": claim["verdict"],
                "reason": f"Claim {claim['verdict'].lower()} — removed from answer.",
            })
        else:
            actions.append({
                "claim_id": claim["claim_id"],
                "claim_text": claim_text,
                "action": "flagged",
                "verdict": claim["verdict"],
                "reason": "Could not locate exact claim span/text in answer for removal.",
            })

    corrected = _cleanup_answer_whitespace(corrected)

    if not corrected or corrected in (".", ",", ";"):
        corrected = (
            "After removing claims without adequate evidence support, "
            "no verified content remains for this query."
        )

    return corrected, actions


def _apply_abstention(
    answer: str, problematic: list[dict]
) -> tuple[str, list[dict]]:
    """Add disclaimers for claims that cannot be verified."""
    actions: list[dict] = []
    disclaimers: list[str] = []

    for claim in problematic:
        if claim["verdict"] == Verdict.CONTRADICTED:
            disclaimers.append(
                f"⚠️ The following claim conflicts with retrieved evidence: \"{claim['claim_text']}\""
            )
            actions.append({
                "claim_id": claim["claim_id"],
                "claim_text": claim["claim_text"],
                "action": "disclaimer_added",
                "verdict": claim["verdict"],
                "reason": "Evidence contradicts this claim.",
            })
        else:
            disclaimers.append(
                f"ℹ️ Insufficient evidence to verify (does not imply false): \"{claim['claim_text']}\""
            )
            actions.append({
                "claim_id": claim["claim_id"],
                "claim_text": claim["claim_text"],
                "action": "disclaimer_added",
                "verdict": claim["verdict"],
                "reason": "Not enough evidence to verify this claim.",
            })

    corrected = answer + "\n\n---\n**Verification Notes:**\n" + "\n".join(disclaimers)
    return corrected, actions


def _apply_targeted_claim_edits(
    answer: str,
    problematic: list[dict],
    evidence_chunks: list[dict],
    llm_config: dict,
    remove_unfixed_contradicted: bool = True,
) -> tuple[str, list[dict], list[dict]]:
    """
    Prefer targeted per-claim edits over rewriting the entire answer.

    Returns:
        (updated_answer, actions, remaining_insufficient_claims)
    """
    corrected = answer
    actions: list[dict] = []
    remaining_insufficient: list[dict] = []

    # Process from end to start when spans exist so character indices remain stable
    with_spans = [
        c for c in problematic
        if isinstance(c.get("span_start"), int) and isinstance(c.get("span_end"), int)
    ]
    without_spans = [c for c in problematic if c not in with_spans]
    ordered = sorted(with_spans, key=lambda c: c["span_start"], reverse=True) + without_spans

    for claim in ordered:
        claim_text = claim["claim_text"]
        verdict = claim["verdict"]
        regen = regenerate_claim(
            claim_text=claim_text,
            verdict=verdict,
            evidence_chunks=evidence_chunks,
            model_name=llm_config.get("model_name", "gemini-3.8-flash"),
            api_key=llm_config.get("api_key"),
        )
        new_text = regen.get("corrected_text")

        if regen.get("action") == "regenerated" and new_text:
            updated, replaced = _replace_claim_in_answer(corrected, claim, new_text)
            if replaced:
                corrected = updated
                actions.append({
                    "claim_id": claim["claim_id"],
                    "claim_text": claim_text,
                    "corrected_text": new_text,
                    "action": "targeted_edit",
                    "verdict": verdict,
                    "reason": f"Replaced {verdict.lower()} claim using retrieved evidence.",
                })
                continue

        # Fallback when LLM claim rewrite was not available or span could not be spliced
        if verdict == Verdict.CONTRADICTED and remove_unfixed_contradicted:
            updated, removed = _replace_claim_in_answer(corrected, claim, "")
            if removed:
                corrected = updated
                actions.append({
                    "claim_id": claim["claim_id"],
                    "claim_text": claim_text,
                    "action": "removed",
                    "verdict": verdict,
                    "reason": "Removed contradicted claim because targeted evidence rewrite was unavailable.",
                })
                continue

        if verdict in (Verdict.INSUFFICIENT, Verdict.PARTIALLY_SUPPORTED, Verdict.NOT_VERIFIABLE):
            remaining_insufficient.append(claim)
        else:
            actions.append({
                "claim_id": claim["claim_id"],
                "claim_text": claim_text,
                "action": "flagged",
                "verdict": verdict,
                "reason": "Could not safely apply targeted replacement.",
            })

    corrected = _cleanup_answer_whitespace(corrected)
    return corrected, actions, remaining_insufficient


def _apply_regeneration(
    answer: str,
    verdicts: list[dict],
    evidence_chunks: list[dict],
    llm_config: dict,
) -> tuple[str, list[dict], bool]:
    """
    Prefer targeted claim edits when supported claims exist; otherwise run
    evidence-constrained regeneration strictly grounded in verified facts and evidence.
    """
    from generation.answer_generator import generate_answer

    supported_claims = [
        v["claim_text"] for v in verdicts if v["verdict"] == Verdict.SUPPORTED
    ]
    problematic = identify_problematic_claims(verdicts)

    if not supported_claims and not llm_config.get("api_key"):
        corrected = (
            "The available evidence was not sufficient to generate a "
            "fully verified answer for this query."
        )
        return corrected, [{
            "claim_id": "all",
            "claim_text": "All claims",
            "action": "abstained",
            "verdict": "mixed",
            "reason": "No claims were supported by evidence and no LLM is configured for re-synthesis.",
        }], True

    # Try targeted claim-level replacement first if we already have supported claims
    if supported_claims and llm_config.get("api_key"):
        targeted_ans, targeted_acts, remaining_insuf = _apply_targeted_claim_edits(
            answer, problematic, evidence_chunks, llm_config, remove_unfixed_contradicted=True
        )
        if targeted_acts and not remaining_insuf and targeted_ans:
            return targeted_ans, targeted_acts, False

    if not supported_claims:
        corrected = (
            "The available evidence was not sufficient to generate a "
            "fully verified answer for this query."
        )
        return corrected, [{
            "claim_id": "all",
            "claim_text": "All claims",
            "action": "abstained",
            "verdict": "mixed",
            "reason": "No claims were supported by evidence.",
        }], True

    # Evidence-constrained regeneration restricted to supported claims + evidence
    regen_query = (
        "Using ONLY the retrieved evidence and the verified facts below, "
        "write a concise, accurate answer. Do NOT include any unsupported or contradicted details.\n\n"
        "Verified facts:\n" + "\n".join(f"- {c}" for c in supported_claims)
    )

    result = generate_answer(
        query=regen_query,
        evidence_chunks=evidence_chunks,
        model_name=llm_config.get("model_name", "gemini-3.8-flash"),
        api_key=llm_config.get("api_key"),
        temperature=min(float(llm_config.get("temperature", 0.1)), 0.2),
        max_tokens=llm_config.get("max_tokens", 1024),
    )

    actions = [{
        "claim_id": "all",
        "claim_text": "Full answer",
        "action": "regenerated",
        "verdict": "mixed",
        "reason": f"Answer regenerated constrained to {len(supported_claims)} supported claim(s) and evidence.",
    }]

    return result["answer"], actions, False


def _apply_re_retrieval(
    answer: str,
    verdicts: list[dict],
    problematic: list[dict],
    evidence_chunks: list[dict],
    retriever_manager,
    llm_config: dict,
) -> tuple[str, list[dict], list[dict], bool]:
    """Re-retrieve evidence for problematic claims and apply targeted edits."""
    actions: list[dict] = []
    additional_evidence: list[dict] = []

    if retriever_manager is None:
        logger.warning("No retriever_manager provided for re-retrieval; falling back to abstention.")
        corrected, acts = _apply_abstention(answer, problematic)
        return corrected, acts, [], True

    method = llm_config.get("retrieval_method", "hybrid")
    top_k = llm_config.get("re_retrieval_top_k", 10)
    alpha = llm_config.get("alpha", 0.5)

    for claim in problematic:
        try:
            new_evidence = re_retrieve_for_claim(
                claim_text=claim["claim_text"],
                retriever_manager=retriever_manager,
                method=method,
                top_k=top_k,
                alpha=alpha,
            )
            for c in new_evidence:
                c["retrieved_via"] = "re_retrieval"
            additional_evidence.extend(new_evidence)
            actions.append({
                "claim_id": claim["claim_id"],
                "claim_text": claim["claim_text"],
                "action": "re_retrieved",
                "verdict": claim["verdict"],
                "reason": f"Retrieved {len(new_evidence)} additional evidence chunk(s) via {method}.",
            })
        except Exception as e:
            logger.warning("Re-retrieval failed for claim %s: %s", claim["claim_id"], e)
            actions.append({
                "claim_id": claim["claim_id"],
                "claim_text": claim["claim_text"],
                "action": "re_retrieval_failed",
                "verdict": claim["verdict"],
                "reason": str(e),
            })

    all_evidence = merge_evidence_chunks(evidence_chunks, additional_evidence)
    if not additional_evidence:
        corrected, abs_acts = _apply_abstention(answer, problematic)
        actions.extend(abs_acts)
        return corrected, actions, [], True

    # Prefer targeted per-claim edits over rewriting the entire answer
    corrected, edit_acts, remaining_insuf = _apply_targeted_claim_edits(
        answer, problematic, all_evidence, llm_config, remove_unfixed_contradicted=True
    )
    actions.extend(edit_acts)

    abstained = False
    if remaining_insuf and corrected:
        corrected, abs_acts = _apply_abstention(corrected, remaining_insuf)
        actions.extend(abs_acts)
        abstained = True
    elif not corrected:
        corrected = (
            "After removing contradicted claims, insufficient verified content remains for this query."
        )
        abstained = True

    return corrected, actions, additional_evidence, abstained


def _apply_hybrid(
    answer: str,
    verdicts: list[dict],
    evidence_chunks: list[dict],
    retriever_manager,
    llm_config: dict,
) -> tuple[str, list[dict], list[dict], bool]:
    """
    Hybrid targeted correction:
        1. Perform targeted re-retrieval for problematic claims when a retriever is available.
        2. Apply targeted edits to Contradicted claims (or remove them if rewrite unavailable).
        3. For Insufficient Evidence claims, attempt targeted evidence edit if LLM is configured;
           otherwise annotate with Verification Notes abstention disclaimers.
    """
    problematic = identify_problematic_claims(verdicts)
    all_actions: list[dict] = []
    additional_evidence: list[dict] = []

    # Step 1: Targeted re-retrieval for all problematic claims
    if retriever_manager is not None:
        method = llm_config.get("retrieval_method", "hybrid")
        top_k = llm_config.get("re_retrieval_top_k", 10)
        alpha = llm_config.get("alpha", 0.5)
        for claim in problematic:
            new_ev = re_retrieve_for_claim(
                claim_text=claim["claim_text"],
                retriever_manager=retriever_manager,
                method=method,
                top_k=top_k,
                alpha=alpha,
            )
            for c in new_ev:
                c["retrieved_via"] = "re_retrieval"
            additional_evidence.extend(new_ev)
            all_actions.append({
                "claim_id": claim["claim_id"],
                "claim_text": claim["claim_text"],
                "action": "re_retrieved",
                "verdict": claim["verdict"],
                "strategy_phase": "re_retrieval",
                "reason": f"Retrieved {len(new_ev)} chunk(s) for claim-level re-check.",
            })

    all_evidence = merge_evidence_chunks(evidence_chunks, additional_evidence)

    # Step 2: Targeted edits / removals
    corrected, edit_acts, remaining_insuf = _apply_targeted_claim_edits(
        answer, problematic, all_evidence, llm_config, remove_unfixed_contradicted=True
    )
    for act in edit_acts:
        act["strategy_phase"] = "targeted_edit"
    all_actions.extend(edit_acts)

    abstained = False
    if not corrected:
        corrected = (
            "After removing contradicted claims, no verified content remains for this query."
        )
        abstained = True
    elif remaining_insuf:
        corrected, abs_acts = _apply_abstention(corrected, remaining_insuf)
        for act in abs_acts:
            act["strategy_phase"] = "abstention"
        all_actions.extend(abs_acts)
        abstained = True

    return corrected, all_actions, additional_evidence, abstained
