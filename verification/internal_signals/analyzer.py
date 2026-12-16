"""
Unified model-internal signal analyzer for Phase 5.

Runs enabled signals (perplexity, token entropy, hidden states, optional
attention) in a single shared CPU-safe forward pass over a lightweight local
causal LM, isolates signal-level failures cleanly, maps token metrics onto
Phase 4 claim spans when reliable, and keeps internal uncertainty strictly
separate from evidence-based factual verdicts.
"""

import logging
import time
from typing import Any, Optional

from config.settings import get_config
from verification.internal_signals.attention_analysis import analyze_attention_statistics
from verification.internal_signals.entropy import (
    compute_entropy_from_logits,
    map_entropy_to_claims,
)
from verification.internal_signals.hidden_states import (
    analyze_hidden_state_anomalies,
    calculate_hidden_state_statistics,
)
from verification.internal_signals.model_manager import get_model_manager
from verification.internal_signals.perplexity import (
    _tokenize_texts,
    compute_perplexity_from_logits,
    map_token_metrics_to_claims,
)

logger = logging.getLogger(__name__)

_STANDARD_LIMITATIONS = [
    "Internal uncertainty signals reflect surrogate causal-LM behavior (not Gemini API internals) and do NOT establish factual truth or falsehood.",
    "High perplexity or token entropy indicates model surprise or phrasing variety, not proof of hallucination.",
    "Low perplexity or entropy reflects confident token prediction and can still occur on confident hallucinations.",
    "Hidden-state anomalies and exploratory attention statistics do not constitute causal explanations or factual verification.",
]


def _disabled_block() -> dict[str, Any]:
    return {"status": "disabled", "statistics": None}


def analyze_internal_signals(
    text: str,
    claims: Optional[list[dict]] = None,
    enabled: Optional[bool] = None,
    enable_perplexity: Optional[bool] = None,
    enable_entropy: Optional[bool] = None,
    enable_hidden_states: Optional[bool] = None,
    enable_attention: Optional[bool] = None,
    model_name: Optional[str] = None,
    device: Optional[str] = None,
    max_length: Optional[int] = None,
    batch_size: Optional[int] = None,
    layers: Optional[tuple[int, ...]] = None,
    allow_download: bool = False,
    unload_after: bool = False,
) -> dict[str, Any]:
    """
    Coordinate model-internal signal analysis over ``text`` (and optionally align
    token metrics cleanly onto extracted Phase 4 ``claims``).
    """
    start = time.time()
    cfg = get_config().internal_signals

    is_enabled = cfg.enabled if enabled is None else bool(enabled)
    use_ppl = cfg.enable_perplexity if enable_perplexity is None else bool(enable_perplexity)
    use_ent = cfg.enable_token_entropy if enable_entropy is None else bool(enable_entropy)
    use_hs = cfg.enable_hidden_states if enable_hidden_states is None else bool(enable_hidden_states)
    use_attn = cfg.enable_attention_analysis if enable_attention is None else bool(enable_attention)

    active_model = model_name or cfg.model_name
    active_device = device or cfg.device
    active_max_len = int(max_length if max_length is not None else cfg.max_length)
    active_batch = int(batch_size if batch_size is not None else cfg.batch_size)
    active_layers = tuple(layers) if layers is not None else cfg.layers

    if not is_enabled or not any((use_ppl, use_ent, use_hs, use_attn)):
        return {
            "status": "disabled",
            "model": active_model,
            "device": active_device,
            "signals": {
                "perplexity": _disabled_block(),
                "entropy": _disabled_block(),
                "hidden_states": _disabled_block(),
                "attention": _disabled_block(),
            },
            "claim_level_signals": [],
            "answer_level_fallback": True,
            "limitations": list(_STANDARD_LIMITATIONS),
            "latency_ms": 0.0,
        }

    if not isinstance(text, str) or not text.strip():
        return {
            "status": "unavailable",
            "reason": "Input text is empty.",
            "model": active_model,
            "device": active_device,
            "signals": {
                "perplexity": {"status": "unavailable", "sequence_perplexity": None, "mean_token_perplexity": None} if use_ppl else _disabled_block(),
                "entropy": {"status": "unavailable", "mean_entropy": None, "median_entropy": None, "max_entropy": None} if use_ent else _disabled_block(),
                "hidden_states": {"status": "unavailable", "statistics": None} if use_hs else _disabled_block(),
                "attention": {"status": "unavailable", "statistics": None} if use_attn else _disabled_block(),
            },
            "claim_level_signals": [],
            "answer_level_fallback": True,
            "limitations": list(_STANDARD_LIMITATIONS),
            "latency_ms": 0.0,
        }

    mgr = get_model_manager()
    model, tokenizer, meta = mgr.get_model_and_tokenizer(
        model_name=active_model,
        device=active_device,
        max_length=active_max_len,
        batch_size=active_batch,
        require_attentions=use_attn,
        allow_download=allow_download,
    )

    if model is None or tokenizer is None:
        m_status = meta.get("status", "unavailable")
        err_msg = meta.get("error")
        return {
            "status": m_status,
            "error": err_msg,
            "model": active_model,
            "device": meta.get("device", active_device),
            "signals": {
                "perplexity": {"status": m_status, "error": err_msg, "sequence_perplexity": None, "mean_token_perplexity": None} if use_ppl else _disabled_block(),
                "entropy": {"status": m_status, "error": err_msg, "mean_entropy": None, "median_entropy": None, "max_entropy": None} if use_ent else _disabled_block(),
                "hidden_states": {"status": m_status, "error": err_msg, "statistics": None} if use_hs else _disabled_block(),
                "attention": {"status": m_status, "error": err_msg, "statistics": None} if use_attn else _disabled_block(),
            },
            "claim_level_signals": [
                {
                    "claim_id": c.get("claim_id", ""),
                    "span_start": c.get("span_start"),
                    "span_end": c.get("span_end"),
                    "mapping_status": "answer_analysis_unavailable",
                }
                for c in (claims or [])
            ],
            "answer_level_fallback": True,
            "limitations": list(_STANDARD_LIMITATIONS),
            "latency_ms": round((time.time() - start) * 1000, 1),
        }

    try:
        import torch

        enc, offset_map, tok_texts = _tokenize_texts(tokenizer, [text], active_max_len)
        enc_inputs = {k: v.to(meta["device"]) for k, v in enc.items()}
        raw_token_len = len(tokenizer.encode(text, add_special_tokens=False)) if hasattr(tokenizer, "encode") else None
        was_truncated = bool(raw_token_len is not None and raw_token_len > active_max_len)

        with torch.inference_mode():
            fwd_kwargs: dict[str, Any] = {}
            if use_hs:
                fwd_kwargs["output_hidden_states"] = True
            if use_attn:
                fwd_kwargs["output_attentions"] = True
            outputs = model(**enc_inputs, **fwd_kwargs)

        signals: dict[str, Any] = {}

        # 1. Perplexity (independent failure isolation)
        if use_ppl:
            try:
                signals["perplexity"] = compute_perplexity_from_logits(
                    logits=outputs.logits,
                    input_ids=enc_inputs["input_ids"],
                    attention_mask=enc_inputs.get("attention_mask"),
                    tokens_text=tok_texts,
                    offset_mapping=offset_map,
                )
            except Exception as e:
                signals["perplexity"] = {
                    "status": "error",
                    "error": f"{type(e).__name__}: {e}",
                    "sequence_perplexity": None,
                    "mean_token_perplexity": None,
                }
        else:
            signals["perplexity"] = _disabled_block()

        # 2. Token Entropy (independent failure isolation)
        if use_ent:
            try:
                signals["entropy"] = compute_entropy_from_logits(
                    logits=outputs.logits,
                    attention_mask=enc_inputs.get("attention_mask"),
                    tokens_text=tok_texts,
                    offset_mapping=offset_map,
                )
            except Exception as e:
                signals["entropy"] = {
                    "status": "error",
                    "error": f"{type(e).__name__}: {e}",
                    "mean_entropy": None,
                    "median_entropy": None,
                    "max_entropy": None,
                }
        else:
            signals["entropy"] = _disabled_block()

        # 3. Hidden States (independent failure isolation)
        hs_anomaly_res: Optional[dict[str, Any]] = None
        if use_hs:
            try:
                hs_stats = calculate_hidden_state_statistics(
                    hidden_states=getattr(outputs, "hidden_states", None),
                    attention_mask=enc_inputs.get("attention_mask"),
                    layers=active_layers,
                )
                hs_anomaly_res = analyze_hidden_state_anomalies(
                    stats_result=hs_stats,
                    offset_mapping=offset_map,
                    tokens_text=tok_texts,
                    claims=claims,
                )
                signals["hidden_states"] = hs_anomaly_res
            except Exception as e:
                signals["hidden_states"] = {
                    "status": "error",
                    "error": f"{type(e).__name__}: {e}",
                    "experimental": True,
                    "statistics": None,
                }
        else:
            signals["hidden_states"] = _disabled_block()

        # 4. Attention (independent failure isolation + unsupported guard)
        if use_attn:
            try:
                signals["attention"] = analyze_attention_statistics(
                    attentions=getattr(outputs, "attentions", None),
                    attention_mask=enc_inputs.get("attention_mask"),
                )
            except Exception as e:
                signals["attention"] = {
                    "status": "unsupported" if "attention" in str(e).lower() else "error",
                    "error": f"{type(e).__name__}: {e}",
                    "experimental": True,
                    "statistics": None,
                }
        else:
            signals["attention"] = _disabled_block()

        del outputs

        # Map available token-level signals onto Phase 4 claims reliably
        claim_signals: list[dict[str, Any]] = []
        if claims:
            ppl_claims = (
                map_token_metrics_to_claims(claims, signals["perplexity"].get("per_token", []))
                if signals["perplexity"].get("status") == "success"
                else []
            )
            ent_claims = (
                map_entropy_to_claims(claims, signals["entropy"].get("per_token", []))
                if signals["entropy"].get("status") == "success"
                else []
            )
            hs_claims = (hs_anomaly_res or {}).get("claim_signals", [])

            ppl_by_id = {c["claim_id"]: c for c in ppl_claims}
            ent_by_id = {c["claim_id"]: c for c in ent_claims}
            hs_by_id = {c["claim_id"]: c for c in hs_claims}

            for c in claims:
                cid = c.get("claim_id", "")
                pc = ppl_by_id.get(cid, {})
                ec = ent_by_id.get(cid, {})
                hc = hs_by_id.get(cid, {})

                mapped_ok = any(
                    entry.get("mapping_status") == "mapped"
                    for entry in (pc, ec, hc)
                )
                claim_signals.append({
                    "claim_id": cid,
                    "claim_text": c.get("claim_text", ""),
                    "span_start": c.get("span_start"),
                    "span_end": c.get("span_end"),
                    "mapping_status": "mapped" if mapped_ok else "unmapped_answer_level_only",
                    "scope": "claim" if mapped_ok else "answer_level_fallback",
                    "perplexity": pc.get("claim_perplexity"),
                    "mean_token_perplexity": pc.get("mean_token_perplexity"),
                    "mean_entropy": ec.get("mean_entropy"),
                    "max_entropy": ec.get("max_entropy"),
                    "hidden_state_mean_abs_z": hc.get("mean_abs_z"),
                    "hidden_state_anomaly_tokens": hc.get("anomaly_token_count"),
                })

        if unload_after:
            mgr.unload()

        active_statuses = [
            v.get("status")
            for v in signals.values()
            if v.get("status") != "disabled"
        ]
        if any(s == "success" for s in active_statuses):
            overall_status = "success"
        elif active_statuses and all(s == "unsupported" for s in active_statuses):
            overall_status = "unsupported"
        elif any(s == "error" for s in active_statuses):
            overall_status = "error"
        else:
            overall_status = "unavailable"

        return {
            "status": overall_status,
            "model": active_model,
            "device": meta["device"],
            "max_length": active_max_len,
            "truncated": was_truncated,
            "offset_mapping_available": offset_map is not None,
            "signals": signals,
            "claim_level_signals": claim_signals,
            "answer_level_fallback": any(cs.get("mapping_status") != "mapped" for cs in claim_signals) if claim_signals else True,
            "limitations": list(_STANDARD_LIMITATIONS),
            "latency_ms": round((time.time() - start) * 1000, 1),
        }
    except Exception as e:
        err = f"Internal signal forward pass failed ({type(e).__name__}: {e})"
        logger.error(err)
        return {
            "status": "error",
            "error": err,
            "model": active_model,
            "device": meta.get("device", active_device),
            "signals": {
                "perplexity": {"status": "error", "error": err, "sequence_perplexity": None, "mean_token_perplexity": None} if use_ppl else _disabled_block(),
                "entropy": {"status": "error", "error": err, "mean_entropy": None, "median_entropy": None, "max_entropy": None} if use_ent else _disabled_block(),
                "hidden_states": {"status": "error", "error": err, "statistics": None} if use_hs else _disabled_block(),
                "attention": {"status": "error", "error": err, "statistics": None} if use_attn else _disabled_block(),
            },
            "claim_level_signals": [],
            "answer_level_fallback": True,
            "limitations": list(_STANDARD_LIMITATIONS),
            "latency_ms": round((time.time() - start) * 1000, 1),
        }

