"""
Optional experimental attention statistics analyzer (Phase 5).

Disabled by default. Safely checks whether the active model architecture and
attention implementation actually return attention tensors (for example,
Transformers 5.x ``sdpa`` returns empty ``attentions`` unless loaded with
``attn_implementation='eager'``) and returns ``status='unsupported'`` cleanly
instead of failing or fabricating summaries.
"""

import logging
import time
from typing import Any, Optional

from verification.internal_signals.model_manager import get_model_manager
from verification.internal_signals.perplexity import _tokenize_texts

logger = logging.getLogger(__name__)


def analyze_attention_statistics(
    attentions: Optional[tuple[Any, ...] | list[Any]],
    attention_mask: Optional[Any] = None,
) -> dict[str, Any]:
    """
    Summarize per-layer attention entropy and concentration across valid tokens.
    """
    import torch

    if attentions is None or len(attentions) == 0:
        return {
            "status": "unsupported",
            "reason": (
                "Selected model or attention implementation (e.g., SDPA) did not emit attention tensors. "
                "Reload with attn_implementation='eager' if supported, or leave attention disabled."
            ),
            "experimental": True,
            "statistics": None,
        }

    first = attentions[0]
    if first is None or first.ndim != 4:
        return {
            "status": "unsupported",
            "reason": "Attention tensor format is incompatible (expected 4D batch, heads, q, k).",
            "experimental": True,
            "statistics": None,
        }

    seq_len = first.shape[-1]
    if attention_mask is not None:
        valid_mask = attention_mask[0].bool().cpu()
        valid_idx = torch.nonzero(valid_mask, as_tuple=True)[0]
    else:
        valid_idx = torch.arange(seq_len, dtype=torch.long)

    if len(valid_idx) == 0:
        return {
            "status": "unavailable",
            "reason": "No non-padded tokens present for attention summary.",
            "experimental": True,
            "statistics": None,
        }

    layer_summaries: list[dict[str, Any]] = []
    for layer_i, layer_attn in enumerate(attentions):
        # Slice (heads, valid_q, valid_k)
        sub = layer_attn[0][:, valid_idx, :][:, :, valid_idx].detach().float().cpu()
        # Re-normalize defensively in case masked padding removed tail mass
        row_sums = sub.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        probs = sub / row_sums
        log_p = torch.log(probs.clamp(min=1e-12))
        attn_entropy = -(probs * log_p).sum(dim=-1)  # (heads, valid_q)
        max_weights = probs.max(dim=-1).values

        # Self-attention (diagonal) average
        diag_mean = None
        if sub.shape[-1] >= 1:
            diag = torch.diagonal(probs, dim1=-2, dim2=-1)
            diag_mean = round(float(diag.mean().item()), 6)

        layer_summaries.append({
            "layer_index": layer_i,
            "num_heads": int(sub.shape[0]),
            "mean_attention_entropy": round(float(attn_entropy.mean().item()), 6),
            "mean_max_weight": round(float(max_weights.mean().item()), 6),
            "mean_self_attention": diag_mean,
        })

    return {
        "status": "success",
        "experimental": True,
        "num_layers": len(layer_summaries),
        "token_count": len(valid_idx),
        "statistics": {
            "per_layer": layer_summaries,
            "overall_mean_entropy": round(
                sum(x["mean_attention_entropy"] for x in layer_summaries) / len(layer_summaries), 6
            ),
            "overall_mean_max_weight": round(
                sum(x["mean_max_weight"] for x in layer_summaries) / len(layer_summaries), 6
            ),
        },
        "interpretation": (
            "Exploratory attention distribution statistics ONLY; attention weights are NOT "
            "causal explanations of model reasoning and do NOT establish factual truth."
        ),
    }


def extract_attention_patterns(
    text: str,
    model_name: str = "distilgpt2",
    device: str = "cpu",
    max_length: int = 512,
    allow_download: bool = False,
) -> dict[str, Any]:
    """
    Optionally extract attention weight summaries on CPU when supported.
    """
    start = time.time()
    if not isinstance(text, str) or not text.strip():
        return {
            "status": "unavailable",
            "reason": "Input text is empty.",
            "experimental": True,
            "statistics": None,
            "latency_ms": 0.0,
        }

    mgr = get_model_manager()
    model, tokenizer, meta = mgr.get_model_and_tokenizer(
        model_name=model_name,
        device=device,
        max_length=max_length,
        batch_size=1,
        require_attentions=True,
        allow_download=allow_download,
    )
    if model is None or tokenizer is None:
        return {
            "status": meta.get("status", "unavailable"),
            "error": meta.get("error"),
            "model": model_name,
            "device": meta.get("device", device),
            "experimental": True,
            "statistics": None,
            "latency_ms": round((time.time() - start) * 1000, 1),
        }

    try:
        import torch

        enc, _, _ = _tokenize_texts(tokenizer, [text], max_length)
        enc_inputs = {k: v.to(meta["device"]) for k, v in enc.items()}

        with torch.inference_mode():
            outputs = model(**enc_inputs, output_attentions=True)

        res = analyze_attention_statistics(
            attentions=getattr(outputs, "attentions", None),
            attention_mask=enc_inputs.get("attention_mask"),
        )
        del outputs
        res["model"] = model_name
        res["device"] = meta["device"]
        res["attn_implementation"] = meta.get("attn_implementation")
        res["latency_ms"] = round((time.time() - start) * 1000, 1)
        return res
    except Exception as e:
        err = f"Attention extraction failed ({type(e).__name__}: {e})"
        logger.warning(err)
        return {
            "status": "unsupported" if "attention" in str(e).lower() else "error",
            "error": err,
            "model": model_name,
            "device": meta.get("device", device),
            "experimental": True,
            "statistics": None,
            "latency_ms": round((time.time() - start) * 1000, 1),
        }

