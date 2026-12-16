"""
Token-level Shannon entropy analysis using causal-LM next-token logits (Phase 5).

Computation:
    For each non-padded token position t:
        p(v) = softmax(logits_t)_v
        H_t  = - sum_v p(v) * log(p(v))   [in nats]
        H_norm_t = H_t / log(V)           [in [0, 1], relative to vocab size V]

High predictive entropy reflects model uncertainty across vocabulary choices,
NOT factual falsehood. Low entropy reflects peaked confidence, which can still
occur on confident hallucinations.
"""

import logging
import math
import time
from typing import Any, Optional

from verification.internal_signals.model_manager import get_model_manager
from verification.internal_signals.perplexity import _tokenize_texts

logger = logging.getLogger(__name__)


def compute_entropy_from_logits(
    logits: Any,
    attention_mask: Optional[Any] = None,
    tokens_text: Optional[list[str]] = None,
    offset_mapping: Optional[list[tuple[int, int]]] = None,
    top_k_uncertain: int = 5,
    autoregressive_shift: bool = True,
) -> dict[str, Any]:
    """
    Compute numerically stable Shannon entropy (nats) and distribution stats
    from actual logits while excluding padded positions.
    """
    import torch
    import torch.nn.functional as F

    if logits is None:
        return {"status": "error", "error": "Missing logits tensor."}
    if logits.ndim != 3:
        return {"status": "error", "error": "Expected 3D logits tensor (batch, seq_len, vocab)."}

    _, seq_len, vocab_size = logits.shape
    if autoregressive_shift:
        if seq_len < 2:
            return {
                "status": "unavailable",
                "reason": "Input has fewer than 2 tokens for next-token entropy.",
                "mean_entropy": None,
                "median_entropy": None,
                "max_entropy": None,
                "std_entropy": None,
                "normalized_mean_entropy": None,
                "per_token": [],
                "high_uncertainty_tokens": [],
            }
        eval_logits = logits[:, :-1, :].float()
        if attention_mask is not None:
            eval_mask = (attention_mask[:, 1:] * attention_mask[:, :-1]).float()
        else:
            eval_mask = torch.ones_like(eval_logits[:, :, 0], dtype=torch.float32)
        target_offset = 1
    else:
        eval_logits = logits.float()
        if attention_mask is not None:
            eval_mask = attention_mask.float()
        else:
            eval_mask = torch.ones_like(eval_logits[:, :, 0], dtype=torch.float32)
        target_offset = 0

    if float(eval_mask.sum().item()) <= 0.0:
        return {
            "status": "unavailable",
            "reason": "All token positions are masked as padding.",
            "mean_entropy": None,
            "median_entropy": None,
            "max_entropy": None,
            "std_entropy": None,
            "normalized_mean_entropy": None,
            "per_token": [],
            "high_uncertainty_tokens": [],
        }

    log_probs = F.log_softmax(eval_logits, dim=-1)
    probs = torch.exp(log_probs)
    # Safe 0 * log(0) -> 0 using nan_to_num on masked -inf entries
    entropy_grid = -torch.sum(probs * log_probs.nan_to_num(0.0), dim=-1)

    valid_vals = entropy_grid[eval_mask > 0].detach().cpu().tolist()
    sorted_vals = sorted(float(v) for v in valid_vals)
    n_vals = len(sorted_vals)
    mean_ent = sum(sorted_vals) / n_vals
    mid = n_vals // 2
    median_ent = (
        sorted_vals[mid]
        if n_vals % 2 == 1
        else 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])
    )
    max_ent = sorted_vals[-1]
    min_ent = sorted_vals[0]
    var = sum((x - mean_ent) ** 2 for x in sorted_vals) / n_vals
    std_ent = math.sqrt(var)
    p90_idx = min(n_vals - 1, int(0.9 * (n_vals - 1)))
    p90_ent = sorted_vals[p90_idx]

    max_possible = math.log(max(vocab_size, 2))
    norm_mean = mean_ent / max_possible

    per_token: list[dict[str, Any]] = []
    ent0 = entropy_grid[0]
    mask0 = eval_mask[0]
    for idx in range(eval_logits.shape[1]):
        if float(mask0[idx].item()) <= 0.0:
            continue
        pos = idx + target_offset
        ent_val = float(ent0[idx].item())
        tok_str = tokens_text[pos] if tokens_text and pos < len(tokens_text) else None
        cspan = (
            list(offset_mapping[pos])
            if offset_mapping and pos < len(offset_mapping)
            else None
        )
        per_token.append({
            "token_index": pos,
            "token": tok_str,
            "char_span": cspan,
            "entropy": round(ent_val, 6),
            "normalized_entropy": round(ent_val / max_possible, 6),
        })

    top_uncertain = sorted(per_token, key=lambda t: t["entropy"], reverse=True)[:top_k_uncertain]

    return {
        "status": "success",
        "unit": "nats",
        "vocab_size": int(vocab_size),
        "token_count": n_vals,
        "mean_entropy": round(mean_ent, 6),
        "median_entropy": round(median_ent, 6),
        "max_entropy": round(max_ent, 6),
        "min_entropy": round(min_ent, 6),
        "std_entropy": round(std_ent, 6),
        "p90_entropy": round(p90_ent, 6),
        "normalized_mean_entropy": round(norm_mean, 6),
        "per_token": per_token,
        "high_uncertainty_tokens": top_uncertain,
        "interpretation": (
            "Shannon entropy measures next-token predictive spread in nats; "
            "neither high nor low entropy establishes factual truth."
        ),
    }


def calculate_sequence_entropy(
    text: str,
    model_name: str = "distilgpt2",
    device: str = "cpu",
    max_length: int = 512,
    allow_download: bool = False,
) -> dict[str, Any]:
    """Calculate sequence-level and token-level Shannon entropy on CPU."""
    start = time.time()
    if not isinstance(text, str) or not text.strip():
        return {
            "status": "unavailable",
            "reason": "Input text is empty.",
            "mean_entropy": None,
            "median_entropy": None,
            "max_entropy": None,
            "per_token": [],
            "latency_ms": 0.0,
        }

    mgr = get_model_manager()
    model, tokenizer, meta = mgr.get_model_and_tokenizer(
        model_name=model_name,
        device=device,
        max_length=max_length,
        batch_size=1,
        allow_download=allow_download,
    )
    if model is None or tokenizer is None:
        return {
            "status": meta.get("status", "unavailable"),
            "error": meta.get("error"),
            "model": model_name,
            "device": meta.get("device", device),
            "mean_entropy": None,
            "median_entropy": None,
            "max_entropy": None,
            "per_token": [],
            "latency_ms": round((time.time() - start) * 1000, 1),
        }

    try:
        import torch

        enc, offset_map, tok_texts = _tokenize_texts(tokenizer, [text], max_length)
        enc_inputs = {k: v.to(meta["device"]) for k, v in enc.items()}

        with torch.inference_mode():
            outputs = model(**enc_inputs)

        res = compute_entropy_from_logits(
            logits=outputs.logits,
            attention_mask=enc_inputs.get("attention_mask"),
            tokens_text=tok_texts,
            offset_mapping=offset_map,
        )
        res["model"] = model_name
        res["device"] = meta["device"]
        res["max_length"] = max_length
        res["latency_ms"] = round((time.time() - start) * 1000, 1)
        return res
    except Exception as e:
        err = f"Entropy calculation failed ({type(e).__name__}: {e})"
        logger.error(err)
        return {
            "status": "error",
            "error": err,
            "model": model_name,
            "device": meta.get("device", device),
            "mean_entropy": None,
            "median_entropy": None,
            "max_entropy": None,
            "per_token": [],
            "latency_ms": round((time.time() - start) * 1000, 1),
        }


def calculate_token_entropy(
    text: str,
    model_name: str = "distilgpt2",
    device: str = "cpu",
    max_length: int = 512,
    allow_download: bool = False,
) -> list[dict[str, Any]]:
    """Return token-level entropy records for non-padded tokens in ``text``."""
    return calculate_sequence_entropy(
        text=text,
        model_name=model_name,
        device=device,
        max_length=max_length,
        allow_download=allow_download,
    ).get("per_token", [])


def map_entropy_to_claims(
    claims: list[dict],
    per_token_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Map token-level Shannon entropy to extracted claims via character spans."""
    mapped: list[dict[str, Any]] = []
    for claim in claims or []:
        cid = claim.get("claim_id", "")
        s = claim.get("span_start")
        e = claim.get("span_end")

        if not isinstance(s, int) or not isinstance(e, int) or s >= e:
            mapped.append({
                "claim_id": cid,
                "span_start": s,
                "span_end": e,
                "mapping_status": "unmapped_answer_level_only",
                "token_count": 0,
                "mean_entropy": None,
                "max_entropy": None,
            })
            continue

        matched = [
            tok for tok in per_token_items
            if tok.get("char_span") and len(tok["char_span"]) == 2
            and tok["char_span"][1] > s and tok["char_span"][0] < e
        ]
        if not matched:
            mapped.append({
                "claim_id": cid,
                "span_start": s,
                "span_end": e,
                "mapping_status": "unmapped_answer_level_only",
                "token_count": 0,
                "mean_entropy": None,
                "max_entropy": None,
            })
            continue

        ents = [t["entropy"] for t in matched]
        mapped.append({
            "claim_id": cid,
            "span_start": s,
            "span_end": e,
            "mapping_status": "mapped",
            "token_count": len(ents),
            "mean_entropy": round(sum(ents) / len(ents), 6),
            "max_entropy": round(max(ents), 6),
        })
    return mapped


def analyze_claim_entropy(
    answer: str,
    claims: list[dict],
    model_name: str = "distilgpt2",
    device: str = "cpu",
    max_length: int = 512,
    allow_download: bool = False,
) -> dict[str, Any]:
    """Compute sequence entropy and attach claim-aligned entropy where spans map reliably."""
    ans_res = calculate_sequence_entropy(
        text=answer,
        model_name=model_name,
        device=device,
        max_length=max_length,
        allow_download=allow_download,
    )
    if ans_res.get("status") != "success":
        return {
            **ans_res,
            "claim_signals": [
                {
                    "claim_id": c.get("claim_id", ""),
                    "mapping_status": "answer_analysis_unavailable",
                    "mean_entropy": None,
                    "max_entropy": None,
                }
                for c in (claims or [])
            ],
        }
    return {
        **ans_res,
        "claim_signals": map_entropy_to_claims(claims, ans_res.get("per_token", [])),
    }

