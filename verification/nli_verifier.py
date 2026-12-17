"""
NLI-based claim verification module for the RAG system.

Uses a cross-encoder NLI model to estimate entailment, contradiction,
or neutrality between a claim and its evidence.
Includes a heuristic lexical overlap fallback when sentence-transformers
or transformers models are not locally installed.
"""

import logging
import time
from typing import Any, Optional, Protocol

import numpy as np

logger = logging.getLogger(__name__)


class _NLIPredictor(Protocol):
    """Structural interface for NLI models (CrossEncoder or heuristic fallback)."""

    def predict(self, pairs: list[tuple[str, str]], /, **kwargs: Any) -> Any: ...


# Module-level model cache keyed by (model_name, device, allow_fallback)
_nli_model: Optional[_NLIPredictor] = None
_nli_model_name: Optional[str] = None
_use_nli_fallback = False
_nli_load_error: Optional[str] = None
_nli_cache: dict[tuple[str, str, bool], tuple[Optional[_NLIPredictor], str, bool, Optional[str]]] = {}


class _FallbackNLIModel:
    """Heuristic NLI model when cross-encoder is not installed or offline."""

    def predict(self, pairs: list[tuple[str, str]], /, **kwargs: Any) -> list[list[float]]:
        results = []
        for premise, hypothesis in pairs:
            import re
            premise_words = set(re.findall(r"\w+", premise.lower()))
            hypo_words = [w for w in re.findall(r"\w+", hypothesis.lower()) if len(w) > 1]

            if not hypo_words:
                results.append([0.1, 0.1, 0.8])  # mostly neutral
                continue

            matches = sum(1 for w in hypo_words if w in premise_words)
            overlap = matches / len(hypo_words)

            # Check negation or contradiction indicators (avoid treating 'no.' abbreviation as negation)
            negations = {"not", "never", "cannot", "neither", "none", "incorrect", "false"}
            premise_has_neg = bool(premise_words & negations)
            hypo_has_neg = bool(set(hypo_words) & negations)

            if premise_has_neg != hypo_has_neg and overlap > 0.5:
                # Contradiction signal
                results.append([0.85, 0.05, 0.10])
            elif overlap >= 0.7:
                # Strong entailment
                results.append([0.05, 0.90, 0.05])
            elif overlap >= 0.4:
                # Moderate entailment
                results.append([0.10, 0.70, 0.20])
            else:
                # Neutral / insufficient evidence
                results.append([0.10, 0.20, 0.70])

        return results


def _get_nli_model(
    model_name: str = "cross-encoder/nli-deberta-v3-base",
    device: str = "cpu",
    allow_fallback: bool = False,
) -> tuple[Optional[_NLIPredictor], str, bool, Optional[str]]:
    """
    Load and cache the NLI cross-encoder model (or explicit heuristic fallback).

    Returns:
        Tuple of (model_instance_or_None, actual_verifier_id, is_fallback, load_error).
        When ``allow_fallback`` is False and model loading fails, returns
        ``(None, "nli_load_error", False, error_message)`` rather than silently
        substituting heuristic fallback results.
    """
    global _nli_model, _nli_model_name, _use_nli_fallback, _nli_load_error

    cache_key = (model_name, device, allow_fallback)
    if cache_key in _nli_cache:
        model, verifier_used, is_fb, load_err = _nli_cache[cache_key]
        _nli_model = model
        _nli_model_name = verifier_used
        _use_nli_fallback = is_fb
        _nli_load_error = load_err
        return model, verifier_used, is_fb, load_err

    if model_name in ("heuristic", "heuristic-nli-fallback"):
        model = _FallbackNLIModel()
        verifier_used = "heuristic-nli-fallback"
        _nli_cache[cache_key] = (model, verifier_used, True, None)
        _nli_model, _nli_model_name, _use_nli_fallback, _nli_load_error = (
            model, verifier_used, True, None
        )
        return model, verifier_used, True, None

    try:
        from sentence_transformers import CrossEncoder
        logger.info("Loading NLI model: %s (device=%s)", model_name, device)
        try:
            # Prefer local Hugging Face cache first to avoid unnecessary Hub requests
            model = CrossEncoder(model_name, device=device, local_files_only=True)
        except Exception:
            model = CrossEncoder(model_name, device=device)
        verifier_used = model_name
        _nli_cache[cache_key] = (model, verifier_used, False, None)
        _nli_model, _nli_model_name, _use_nli_fallback, _nli_load_error = (
            model, verifier_used, False, None
        )
        logger.info("NLI model loaded: %s", model_name)
        return model, verifier_used, False, None
    except Exception as e:
        load_err = f"{type(e).__name__}: {e}"
        logger.error("Failed to load NLI model '%s': %s", model_name, load_err)
        if allow_fallback:
            logger.warning(
                "Using heuristic lexical fallback because allow_fallback=True (NOT NLI)."
            )
            model = _FallbackNLIModel()
            verifier_used = "heuristic-nli-fallback"
            _nli_cache[cache_key] = (model, verifier_used, True, load_err)
            _nli_model, _nli_model_name, _use_nli_fallback, _nli_load_error = (
                model, verifier_used, True, load_err
            )
            return model, verifier_used, True, load_err

        _nli_cache[cache_key] = (None, "nli_load_error", False, load_err)
        _nli_model, _nli_model_name, _use_nli_fallback, _nli_load_error = (
            None, "nli_load_error", False, load_err
        )
        return None, "nli_load_error", False, load_err


def reset_nli_cache() -> None:
    """Clear the cached NLI model state (useful for testing or reconfiguration)."""
    global _nli_model, _nli_model_name, _use_nli_fallback, _nli_load_error
    _nli_cache.clear()
    _nli_model = None
    _nli_model_name = None
    _use_nli_fallback = False
    _nli_load_error = None


def get_nli_status(
    model_name: str = "cross-encoder/nli-deberta-v3-base",
    device: str = "cpu",
    allow_fallback: bool = False,
) -> dict:
    """Inspect NLI model availability without silently masking errors."""
    model, verifier_used, is_fb, load_err = _get_nli_model(
        model_name=model_name, device=device, allow_fallback=allow_fallback
    )
    return {
        "available": model is not None and not is_fb,
        "requested_model": model_name,
        "verifier_used": verifier_used,
        "is_fallback": is_fb,
        "load_error": load_err,
    }


# Standard NLI label ordering for cross-encoder/nli-deberta-v3-base:
# [contradiction, entailment, neutral]
_NLI_LABELS = ["contradiction", "entailment", "neutral"]


def _resolve_nli_labels(model: Any) -> list[str]:
    """Read label order from a Transformers CrossEncoder config when available."""
    cfg = getattr(getattr(model, "model", None), "config", None)
    id2label = getattr(cfg, "id2label", None)
    if isinstance(id2label, dict) and len(id2label) == 3:
        ordered = [str(id2label.get(i) or id2label.get(str(i), "")).lower().strip() for i in range(3)]
        if set(ordered) == {"contradiction", "entailment", "neutral"}:
            return ordered
    return list(_NLI_LABELS)


def _normalize_nli_scores(raw_scores: Any, labels: list[str]) -> dict[str, float]:
    """
    Convert NLI outputs (raw logits or pre-normalized probabilities) into a valid
    probability dict over {contradiction, entailment, neutral} summing to 1.0.
    """
    arr = np.asarray([float(x) for x in raw_scores], dtype=np.float64)
    if arr.size != len(labels):
        return {lbl: 0.0 for lbl in labels}
    total = float(arr.sum())
    if np.any(arr < 0.0) or np.any(arr > 1.0) or abs(total - 1.0) > 1e-3:
        shifted = arr - np.max(arr)
        exp_vals = np.exp(shifted)
        denom = float(exp_vals.sum())
        probs = exp_vals / (denom if denom > 0.0 else 1.0)
    else:
        probs = arr
    return {label: float(p) for label, p in zip(labels, probs)}


def verify_claim_against_evidence(
    claim: str,
    evidence_text: str,
    model_name: str = "cross-encoder/nli-deberta-v3-base",
    device: str = "cpu",
    allow_fallback: bool = False,
) -> dict:
    """
    Verify a single claim against a single evidence passage using NLI.

    Args:
        claim: The atomic factual claim to verify.
        evidence_text: The evidence passage to check against.
        model_name: NLI model identifier.
        device: Device for inference.
        allow_fallback: Allow heuristic fallback if NLI fails to load.

    Returns:
        Dict with label, scores, claim, evidence, verifier_requested, verifier_used,
        is_fallback, verification_status, error.
    """
    model, verifier_used, is_fb, load_err = _get_nli_model(
        model_name, device, allow_fallback=allow_fallback
    )
    if model is None:
        return {
            "label": "error",
            "scores": {},
            "claim": claim,
            "evidence": evidence_text,
            "verifier_requested": model_name,
            "verifier_used": verifier_used,
            "is_fallback": False,
            "verification_status": "error",
            "error": load_err or f"NLI model '{model_name}' unavailable.",
        }

    try:
        # NLI format: (premise, hypothesis) = (evidence, claim)
        try:
            scores = model.predict([(evidence_text, claim)], apply_softmax=True)[0]
        except TypeError:
            scores = model.predict([(evidence_text, claim)])[0]
    except Exception as e:
        err_msg = f"NLI inference error ({type(e).__name__}: {e})"
        logger.error(err_msg)
        return {
            "label": "error",
            "scores": {},
            "claim": claim,
            "evidence": evidence_text,
            "verifier_requested": model_name,
            "verifier_used": verifier_used,
            "is_fallback": is_fb,
            "verification_status": "error",
            "error": err_msg,
        }

    labels = _resolve_nli_labels(model)
    score_dict = _normalize_nli_scores(scores, labels)
    predicted_label = max(score_dict, key=lambda lbl: score_dict[lbl])

    return {
        "label": predicted_label,
        "scores": score_dict,
        "claim": claim,
        "evidence": evidence_text,
        "verifier_requested": model_name,
        "verifier_used": verifier_used,
        "is_fallback": is_fb,
        "verification_status": "fallback" if is_fb else "verified",
        "error": load_err if is_fb else None,
    }


def _build_error_nli_result(
    claim: str,
    model_name: str,
    verifier_used: str,
    is_fallback: bool,
    error_msg: str,
    inference_time_ms: float = 0.0,
) -> dict:
    return {
        "aggregate_label": "error",
        "per_evidence_results": [],
        "claim": claim,
        "best_supporting_evidence": None,
        "best_contradicting_evidence": None,
        "entailment_score": None,
        "contradiction_score": None,
        "neutral_score": None,
        "verifier_requested": model_name,
        "verifier_used": verifier_used,
        "is_fallback": is_fallback,
        "verification_status": "error",
        "error": error_msg,
        "inference_time_ms": inference_time_ms,
    }


def verify_claims_batch(
    claim_evidence_list: list[tuple[dict, list[dict]]],
    model_name: str = "cross-encoder/nli-deberta-v3-base",
    device: str = "cpu",
    allow_fallback: bool = False,
    batch_size: int = 16,
) -> list[dict]:
    """
    Verify multiple (claim, matched_evidence_chunks) pairs in a single batched NLI pass.

    Loads the NLI model once and executes ``model.predict`` across all pairs together
    to minimize CPU inference overhead, while surfacing explicit errors on failure.
    """
    start = time.time()
    if not claim_evidence_list:
        return []

    model, verifier_used, is_fb, load_err = _get_nli_model(
        model_name, device, allow_fallback=allow_fallback
    )

    if model is None:
        err_msg = load_err or f"NLI model '{model_name}' unavailable."
        return [
            _build_error_nli_result(
                claim=c.get("claim_text", ""),
                model_name=model_name,
                verifier_used=verifier_used,
                is_fallback=False,
                error_msg=err_msg,
                inference_time_ms=round((time.time() - start) * 1000, 1),
            )
            for c, _ in claim_evidence_list
        ]

    # Flatten all (premise, hypothesis) pairs while tracking per-claim slices
    all_pairs: list[tuple[str, str]] = []
    pair_owners: list[tuple[int, int, dict]] = []
    for claim_idx, (claim_dict, chunks) in enumerate(claim_evidence_list):
        claim_text = claim_dict.get("claim_text", "")
        for ev_idx, chunk in enumerate(chunks or []):
            all_pairs.append((chunk.get("text", ""), claim_text))
            pair_owners.append((claim_idx, ev_idx, chunk))

    all_scores: list[Any] = []
    if all_pairs:
        try:
            try:
                all_scores = list(model.predict(all_pairs, batch_size=batch_size, apply_softmax=True))
            except TypeError:
                try:
                    all_scores = list(model.predict(all_pairs, batch_size=batch_size))
                except TypeError:
                    all_scores = list(model.predict(all_pairs))
        except Exception as e:
            err_msg = f"NLI batch inference error ({type(e).__name__}: {e})"
            logger.error(err_msg)
            elapsed_ms = round((time.time() - start) * 1000, 1)
            return [
                _build_error_nli_result(
                    claim=c.get("claim_text", ""),
                    model_name=model_name,
                    verifier_used=verifier_used,
                    is_fallback=is_fb,
                    error_msg=err_msg,
                    inference_time_ms=elapsed_ms,
                )
                for c, _ in claim_evidence_list
            ]

    # Group scored evidence back per claim with normalized probability distributions
    labels = _resolve_nli_labels(model)
    grouped_entries: dict[int, list[dict]] = {i: [] for i in range(len(claim_evidence_list))}
    for (claim_idx, ev_idx, chunk), raw_scores in zip(pair_owners, all_scores):
        score_dict = _normalize_nli_scores(raw_scores, labels)
        predicted = max(score_dict, key=lambda lbl: score_dict[lbl])
        grouped_entries[claim_idx].append({
            "evidence_chunk_id": chunk.get("chunk_id", f"unk_{ev_idx}"),
            "source_name": chunk.get("source_name", "unknown"),
            "page_number": chunk.get("page_number"),
            "section": chunk.get("section") or (chunk.get("metadata") or {}).get("section"),
            "retrieved_via": chunk.get("retrieved_via", "initial"),
            "evidence_text": chunk.get("text", ""),
            "label": predicted,
            "scores": score_dict,
        })

    elapsed_ms = round((time.time() - start) * 1000, 1)
    results: list[dict] = []

    for claim_idx, (claim_dict, chunks) in enumerate(claim_evidence_list):
        claim_text = claim_dict.get("claim_text", "")
        per_evidence = grouped_entries.get(claim_idx, [])
        if not per_evidence:
            results.append({
                "aggregate_label": "neutral",
                "per_evidence_results": [],
                "claim": claim_text,
                "best_supporting_evidence": None,
                "best_contradicting_evidence": None,
                "entailment_score": None,
                "contradiction_score": None,
                "neutral_score": None,
                "verifier_requested": model_name,
                "verifier_used": verifier_used,
                "is_fallback": is_fb,
                "verification_status": "fallback" if is_fb else "verified",
                "error": load_err if is_fb else None,
                "inference_time_ms": elapsed_ms,
                "batch_size": batch_size,
            })
            continue

        best_entailment = -1.0
        best_contradiction = -1.0
        best_neutral = -1.0
        best_supporting = None
        best_contradicting = None

        for entry in per_evidence:
            sc = entry["scores"]
            if sc["entailment"] > best_entailment:
                best_entailment = sc["entailment"]
                best_supporting = entry
            if sc["contradiction"] > best_contradiction:
                best_contradiction = sc["contradiction"]
                best_contradicting = entry
            if sc["neutral"] > best_neutral:
                best_neutral = sc["neutral"]

        if best_entailment > best_contradiction:
            aggregate = "entailment" if best_entailment > 0.5 else "neutral"
        elif best_contradiction > best_entailment:
            aggregate = "contradiction" if best_contradiction > 0.5 else "neutral"
        else:
            aggregate = "neutral"

        results.append({
            "aggregate_label": aggregate,
            "per_evidence_results": per_evidence,
            "claim": claim_text,
            "best_supporting_evidence": best_supporting,
            "best_contradicting_evidence": best_contradicting,
            "entailment_score": best_entailment,
            "contradiction_score": best_contradiction,
            "neutral_score": best_neutral,
            "verifier_requested": model_name,
            "verifier_used": verifier_used,
            "is_fallback": is_fb,
            "verification_status": "fallback" if is_fb else "verified",
            "error": load_err if is_fb else None,
            "inference_time_ms": elapsed_ms,
            "batch_size": batch_size,
        })

    logger.info(
        "Batch NLI verified %d claim(s) across %d pair(s) (batch_size=%d, verifier=%s) in %.1fms",
        len(claim_evidence_list), len(all_pairs), batch_size, verifier_used, elapsed_ms,
    )
    return results


def verify_claim_against_multiple_evidence(
    claim: str,
    evidence_chunks: list[dict],
    model_name: str = "cross-encoder/nli-deberta-v3-base",
    device: str = "cpu",
    allow_fallback: bool = False,
    batch_size: int = 16,
) -> dict:
    """Verify a single claim against multiple evidence chunks via the batch NLI verifier."""
    return verify_claims_batch(
        claim_evidence_list=[({"claim_text": claim}, evidence_chunks)],
        model_name=model_name,
        device=device,
        allow_fallback=allow_fallback,
        batch_size=batch_size,
    )[0]
