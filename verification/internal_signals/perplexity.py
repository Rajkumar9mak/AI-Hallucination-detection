"""
Perplexity analysis using actual local causal-LM logits (Phase 5).

Computes sequence-level and token-level negative log-likelihood and perplexity
over non-padded autoregressive transitions. Never invents logits or runs on
black-box Gemini API strings without an actual causal LM.
"""

import logging
import math
import time
from typing import Any, Optional

from verification.internal_signals.model_manager import get_model_manager

logger = logging.getLogger(__name__)


def compute_perplexity_from_logits(
    logits: Any,
    input_ids: Any,
    attention_mask: Optional[Any] = None,
    tokens_text: Optional[list[str]] = None,
    offset_mapping: Optional[list[tuple[int, int]]] = None,
) -> dict[str, Any]:
    """
    Calculate numerically stable sequence and token-level perplexity from logits.

    Args:
        logits: Tensor of shape ``(batch, seq_len, vocab_size)``.
        input_ids: Tensor of shape ``(batch, seq_len)``.
        attention_mask: Optional mask of shape ``(batch, seq_len)`` where ``1`` = valid token,
                        ``0`` = padding.
        tokens_text: Optional token strings for item 0.
        offset_mapping: Optional ``(char_start, char_end)`` list for item 0.
    """
    import torch
    import torch.nn.functional as F

    if logits is None or input_ids is None:
        return {"status": "error", "error": "Missing logits or input_ids."}

    if logits.ndim != 3 or input_ids.ndim != 2:
        return {"status": "error", "error": "Expected 3D logits and 2D input_ids."}

    batch_size, seq_len, _ = logits.shape
    if seq_len < 2:
        return {
            "status": "unavailable",
            "reason": "Input has fewer than 2 tokens; next-token perplexity requires at least 2 tokens.",
            "sequence_perplexity": None,
            "mean_token_perplexity": None,
            "mean_nll": None,
            "token_count": int(seq_len),
            "per_token": [],
        }

    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)

    # Shift so logits[t] predicts input_ids[t + 1]
    shift_logits = logits[:, :-1, :].float()
    shift_labels = input_ids[:, 1:].long()
    valid_mask = (attention_mask[:, 1:] * attention_mask[:, :-1]).float()

    total_valid = float(valid_mask.sum().item())
    if total_valid <= 0.0:
        return {
            "status": "unavailable",
            "reason": "No non-padded token transitions available for perplexity.",
            "sequence_perplexity": None,
            "mean_token_perplexity": None,
            "mean_nll": None,
            "token_count": 0,
            "per_token": [],
        }

    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_nll = -torch.gather(log_probs, dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
    masked_nll = token_nll * valid_mask

    per_sequence: list[dict[str, Any]] = []
    for b in range(batch_size):
        b_valid = valid_mask[b]
        b_cnt = float(b_valid.sum().item())
        if b_cnt <= 0:
            per_sequence.append({
                "sequence_index": b,
                "token_count": 0,
                "mean_nll": None,
                "sequence_perplexity": None,
            })
            continue
        b_mean_nll = float((masked_nll[b].sum() / b_cnt).item())
        per_sequence.append({
            "sequence_index": b,
            "token_count": int(b_cnt),
            "mean_nll": round(b_mean_nll, 6),
            "sequence_perplexity": round(math.exp(min(b_mean_nll, 50.0)), 4),
        })

    overall_mean_nll = float((masked_nll.sum() / total_valid).item())
    sequence_ppl = round(math.exp(min(overall_mean_nll, 50.0)), 4)

    # Detailed token-level records for the primary sequence (batch index 0)
    per_token: list[dict[str, Any]] = []
    valid_token_ppls: list[float] = []
    nll0 = token_nll[0]
    mask0 = valid_mask[0]
    for t in range(seq_len - 1):
        if float(mask0[t].item()) <= 0.0:
            continue
        target_pos = t + 1
        nll_val = float(nll0[t].item())
        t_ppl = math.exp(min(nll_val, 50.0))
        valid_token_ppls.append(t_ppl)
        char_span = (
            list(offset_mapping[target_pos])
            if offset_mapping and target_pos < len(offset_mapping)
            else None
        )
        tok_str = (
            tokens_text[target_pos]
            if tokens_text and target_pos < len(tokens_text)
            else None
        )
        per_token.append({
            "token_index": target_pos,
            "token": tok_str,
            "char_span": char_span,
            "nll": round(nll_val, 6),
            "perplexity": round(t_ppl, 4),
        })

    mean_tok_ppl = (
        round(sum(valid_token_ppls) / len(valid_token_ppls), 4)
        if valid_token_ppls
        else None
    )

    return {
        "status": "success",
        "sequence_perplexity": sequence_ppl,
        "mean_token_perplexity": mean_tok_ppl,
        "mean_nll": round(overall_mean_nll, 6),
        "token_count": int(total_valid),
        "per_sequence": per_sequence,
        "per_token": per_token,
        "interpretation": (
            "Perplexity measures surrogate causal-LM surprise on tokens; "
            "high perplexity does NOT prove factual incorrectness."
        ),
    }


def _tokenize_texts(tokenizer: Any, texts: list[str], max_length: int) -> tuple[dict[str, Any], Optional[list[tuple[int, int]]], Optional[list[str]]]:
    """Tokenize text cleanly with padding and optional fast offset mappings."""
    try:
        enc = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=(len(texts) == 1),
        )
    except Exception:
        enc = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )

    offset_map = None
    if "offset_mapping" in enc:
        raw_offsets = enc.pop("offset_mapping")[0].tolist()
        offset_map = [(int(s), int(e)) for s, e in raw_offsets]

    tokens_text = None
    try:
        ids0 = enc["input_ids"][0].tolist()
        tokens_text = [tokenizer.decode([tid]) for tid in ids0]
    except Exception:
        tokens_text = None

    return enc, offset_map, tokens_text


def calculate_perplexity(
    text: str | list[str],
    model_name: str = "distilgpt2",
    device: str = "cpu",
    max_length: int = 512,
    batch_size: int = 4,
    allow_download: bool = False,
) -> dict[str, Any]:
    """
    Calculate sequence-level and token-level perplexity using a local causal LM.
    """
    start = time.time()
    texts = [text] if isinstance(text, str) else list(text)
    cleaned = [t for t in texts if isinstance(t, str) and t.strip()]
    if not cleaned:
        return {
            "status": "unavailable",
            "reason": "Input text is empty.",
            "sequence_perplexity": None,
            "mean_token_perplexity": None,
            "mean_nll": None,
            "per_token": [],
            "latency_ms": 0.0,
        }

    mgr = get_model_manager()
    model, tokenizer, meta = mgr.get_model_and_tokenizer(
        model_name=model_name,
        device=device,
        max_length=max_length,
        batch_size=batch_size,
        allow_download=allow_download,
    )
    if model is None or tokenizer is None:
        return {
            "status": meta.get("status", "unavailable"),
            "error": meta.get("error"),
            "model": model_name,
            "device": meta.get("device", device),
            "sequence_perplexity": None,
            "mean_token_perplexity": None,
            "mean_nll": None,
            "per_token": [],
            "latency_ms": round((time.time() - start) * 1000, 1),
        }

    try:
        import torch

        all_seq_results: list[dict[str, Any]] = []
        primary_result: Optional[dict[str, Any]] = None

        for idx in range(0, len(cleaned), max(1, batch_size)):
            batch_texts = cleaned[idx:idx + max(1, batch_size)]
            enc, offset_map, tok_texts = _tokenize_texts(tokenizer, batch_texts, max_length)
            enc_inputs = {k: v.to(meta["device"]) for k, v in enc.items()}

            with torch.inference_mode():
                outputs = model(**enc_inputs)

            res = compute_perplexity_from_logits(
                logits=outputs.logits,
                input_ids=enc_inputs["input_ids"],
                attention_mask=enc_inputs.get("attention_mask"),
                tokens_text=tok_texts if idx == 0 else None,
                offset_mapping=offset_map if idx == 0 else None,
            )
            if primary_result is None:
                primary_result = res
            all_seq_results.extend(res.get("per_sequence", []))

        assert primary_result is not None
        primary_result["model"] = model_name
        primary_result["device"] = meta["device"]
        primary_result["max_length"] = max_length
        primary_result["batch_size"] = batch_size
        primary_result["per_sequence"] = all_seq_results
        primary_result["latency_ms"] = round((time.time() - start) * 1000, 1)
        return primary_result
    except Exception as e:
        err = f"Perplexity computation failed ({type(e).__name__}: {e})"
        logger.error(err)
        return {
            "status": "error",
            "error": err,
            "model": model_name,
            "device": meta.get("device", device),
            "sequence_perplexity": None,
            "mean_token_perplexity": None,
            "mean_nll": None,
            "per_token": [],
            "latency_ms": round((time.time() - start) * 1000, 1),
        }


def calculate_token_perplexity(
    text: str,
    model_name: str = "distilgpt2",
    device: str = "cpu",
    max_length: int = 512,
    allow_download: bool = False,
) -> list[dict[str, Any]]:
    """Return token-level perplexity items for non-padded tokens in ``text``."""
    res = calculate_perplexity(
        text=text,
        model_name=model_name,
        device=device,
        max_length=max_length,
        batch_size=1,
        allow_download=allow_download,
    )
    return res.get("per_token", [])


def map_token_metrics_to_claims(
    claims: list[dict],
    per_token_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Map token-level NLL/perplexity onto Phase 4 claims using reliable character spans.
    Never invents claim perplexity if span mapping is absent or overlaps zero tokens.
    """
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
                "claim_perplexity": None,
                "mean_token_perplexity": None,
            })
            continue

        matched_tokens = []
        for tok in per_token_items:
            cspan = tok.get("char_span")
            if not cspan or len(cspan) != 2:
                continue
            ts, te = cspan
            if te > s and ts < e:
                matched_tokens.append(tok)

        if not matched_tokens:
            mapped.append({
                "claim_id": cid,
                "span_start": s,
                "span_end": e,
                "mapping_status": "unmapped_answer_level_only",
                "token_count": 0,
                "claim_perplexity": None,
                "mean_token_perplexity": None,
            })
            continue

        mean_nll = sum(t["nll"] for t in matched_tokens) / len(matched_tokens)
        mean_ppl = sum(t["perplexity"] for t in matched_tokens) / len(matched_tokens)
        mapped.append({
            "claim_id": cid,
            "span_start": s,
            "span_end": e,
            "mapping_status": "mapped",
            "token_count": len(matched_tokens),
            "claim_perplexity": round(math.exp(min(mean_nll, 50.0)), 4),
            "mean_token_perplexity": round(mean_ppl, 4),
        })

    return mapped


def analyze_claim_perplexity(
    answer: str,
    claims: list[dict],
    model_name: str = "distilgpt2",
    device: str = "cpu",
    max_length: int = 512,
    allow_download: bool = False,
) -> dict[str, Any]:
    """Run answer-level perplexity and align token metrics cleanly to extracted claims."""
    ans_res = calculate_perplexity(
        text=answer,
        model_name=model_name,
        device=device,
        max_length=max_length,
        batch_size=1,
        allow_download=allow_download,
    )
    if ans_res.get("status") != "success":
        return {
            **ans_res,
            "claim_signals": [
                {
                    "claim_id": c.get("claim_id", ""),
                    "mapping_status": "answer_analysis_unavailable",
                    "claim_perplexity": None,
                    "mean_token_perplexity": None,
                }
                for c in (claims or [])
            ],
        }

    claim_signals = map_token_metrics_to_claims(claims, ans_res.get("per_token", []))
    return {
        **ans_res,
        "claim_signals": claim_signals,
    }

