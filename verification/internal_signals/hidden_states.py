"""
Experimental hidden-state representation analysis for causal LMs (Phase 5).

Extracts hidden activations from selected transformer layers on CPU, computes
norm/stability statistics, and detects z-score activation outliers relative to
the sequence itself cleanly labeled as experimental internal diagnostics.
"""

import logging
import math
import time
from typing import Any, Optional

from verification.internal_signals.model_manager import get_model_manager
from verification.internal_signals.perplexity import _tokenize_texts

logger = logging.getLogger(__name__)


def calculate_hidden_state_statistics(
    hidden_states: tuple[Any, ...] | list[Any],
    attention_mask: Optional[Any] = None,
    layers: tuple[int, ...] = (-1,),
) -> dict[str, Any]:
    """
    Compute per-layer L2 norm stats and adjacent-token cosine stability
    without retaining intermediate activation tensors.
    """
    import torch
    import torch.nn.functional as F

    if not hidden_states:
        return {"status": "unavailable", "reason": "Model returned no hidden states."}

    num_layers = len(hidden_states)
    first_tensor = hidden_states[0]
    seq_len = first_tensor.shape[1]
    hidden_dim = first_tensor.shape[2]

    if attention_mask is None:
        mask0 = torch.ones(seq_len, dtype=torch.bool)
    else:
        mask0 = attention_mask[0].bool().cpu()

    valid_indices = torch.nonzero(mask0, as_tuple=True)[0]
    if len(valid_indices) == 0:
        return {"status": "unavailable", "reason": "No non-padded tokens in hidden states."}

    layer_stats: dict[str, dict[str, Any]] = {}
    selected_vectors_by_layer: dict[int, Any] = {}

    for raw_idx in layers:
        resolved = raw_idx if raw_idx >= 0 else num_layers + raw_idx
        if resolved < 0 or resolved >= num_layers:
            continue
        vec = hidden_states[resolved][0, valid_indices, :].detach().float().cpu()
        norms = torch.linalg.vector_norm(vec, ord=2, dim=-1)
        mean_norm = float(norms.mean().item())
        std_norm = float(norms.std(unbiased=False).item())
        max_norm = float(norms.max().item())
        min_norm = float(norms.min().item())

        adj_cos_mean = None
        if vec.shape[0] >= 2:
            cos_sims = F.cosine_similarity(vec[:-1], vec[1:], dim=-1)
            adj_cos_mean = round(float(cos_sims.mean().item()), 6)

        layer_stats[f"layer_{resolved}"] = {
            "layer_index": resolved,
            "requested_index": raw_idx,
            "valid_tokens": int(vec.shape[0]),
            "hidden_dim": int(hidden_dim),
            "mean_l2_norm": round(mean_norm, 4),
            "std_l2_norm": round(std_norm, 4),
            "min_l2_norm": round(min_norm, 4),
            "max_l2_norm": round(max_norm, 4),
            "adjacent_token_cosine_mean": adj_cos_mean,
        }
        selected_vectors_by_layer[resolved] = (vec, norms)

    if not layer_stats:
        return {"status": "error", "error": f"Requested layer indices {layers} out of range for {num_layers} layers."}

    # Cross-layer drift between last two transformer blocks if >= 3 entries (emb + >=2 blocks)
    inter_layer_cosine = None
    if num_layers >= 3:
        last_v = hidden_states[-1][0, valid_indices, :].detach().float().cpu()
        prev_v = hidden_states[-2][0, valid_indices, :].detach().float().cpu()
        inter_layer_cosine = round(float(F.cosine_similarity(last_v, prev_v, dim=-1).mean().item()), 6)

    return {
        "status": "success",
        "experimental": True,
        "total_hidden_state_entries": int(num_layers),
        "hidden_dim": int(hidden_dim),
        "layer_statistics": layer_stats,
        "final_two_layers_cosine_mean": inter_layer_cosine,
        "_valid_positions": valid_indices.tolist(),
        "_selected_norms": {
            k: v[1].tolist() for k, v in selected_vectors_by_layer.items()
        },
        "interpretation": (
            "Experimental hidden-state representation statistics; activation norm variations "
            "or cosine shifts do NOT establish factual hallucination."
        ),
    }


def analyze_hidden_state_anomalies(
    stats_result: dict[str, Any],
    offset_mapping: Optional[list[tuple[int, int]]] = None,
    tokens_text: Optional[list[str]] = None,
    claims: Optional[list[dict]] = None,
    z_threshold: float = 2.0,
) -> dict[str, Any]:
    """
    Detect statistically unusual token activation norms (z-score magnitude) and
    optionally align anomalous token counts with claim spans.
    """
    if stats_result.get("status") != "success":
        return {
            "status": stats_result.get("status", "unavailable"),
            "error": stats_result.get("error") or stats_result.get("reason"),
            "experimental": True,
            "anomalous_tokens": [],
            "claim_signals": [],
        }

    valid_positions = stats_result.pop("_valid_positions", [])
    norms_map = stats_result.pop("_selected_norms", {})
    if not norms_map or not valid_positions:
        return {
            **stats_result,
            "anomalous_tokens": [],
            "max_abs_z_score": None,
            "claim_signals": [],
        }

    # Inspect the highest resolved layer requested
    primary_layer_idx = max(norms_map.keys())
    norms = norms_map[primary_layer_idx]
    n = len(norms)
    mean_n = sum(norms) / n
    var_n = sum((x - mean_n) ** 2 for x in norms) / n
    std_n = math.sqrt(var_n)

    anomalous: list[dict[str, Any]] = []
    token_z_records: list[dict[str, Any]] = []
    max_abs_z = 0.0

    for tok_pos, norm_val in zip(valid_positions, norms):
        z = (norm_val - mean_n) / std_n if std_n > 1e-8 else 0.0
        abs_z = abs(z)
        if abs_z > max_abs_z:
            max_abs_z = abs_z

        cspan = (
            list(offset_mapping[tok_pos])
            if offset_mapping and tok_pos < len(offset_mapping)
            else None
        )
        rec = {
            "token_index": int(tok_pos),
            "token": tokens_text[tok_pos] if tokens_text and tok_pos < len(tokens_text) else None,
            "char_span": cspan,
            "l2_norm": round(norm_val, 4),
            "z_score": round(z, 4),
        }
        token_z_records.append(rec)
        if abs_z >= z_threshold:
            anomalous.append(rec)

    claim_signals: list[dict[str, Any]] = []
    for claim in claims or []:
        cid = claim.get("claim_id", "")
        s = claim.get("span_start")
        e = claim.get("span_end")
        if not isinstance(s, int) or not isinstance(e, int) or s >= e:
            claim_signals.append({
                "claim_id": cid,
                "mapping_status": "unmapped_answer_level_only",
                "mean_abs_z": None,
                "anomaly_token_count": 0,
            })
            continue

        matched = [
            rec for rec in token_z_records
            if rec.get("char_span") and rec["char_span"][1] > s and rec["char_span"][0] < e
        ]
        if not matched:
            claim_signals.append({
                "claim_id": cid,
                "mapping_status": "unmapped_answer_level_only",
                "mean_abs_z": None,
                "anomaly_token_count": 0,
            })
            continue

        abs_zs = [abs(r["z_score"]) for r in matched]
        anom_cnt = sum(1 for az in abs_zs if az >= z_threshold)
        claim_signals.append({
            "claim_id": cid,
            "mapping_status": "mapped",
            "token_count": len(matched),
            "mean_abs_z": round(sum(abs_zs) / len(abs_zs), 4),
            "max_abs_z": round(max(abs_zs), 4),
            "anomaly_token_count": anom_cnt,
        })

    return {
        **stats_result,
        "experimental": True,
        "z_threshold": z_threshold,
        "anomaly_layer_index": primary_layer_idx,
        "max_abs_z_score": round(max_abs_z, 4),
        "anomaly_count": len(anomalous),
        "anomalous_tokens": anomalous[:10],
        "claim_signals": claim_signals,
    }


def extract_hidden_states(
    text: str,
    model_name: str = "distilgpt2",
    device: str = "cpu",
    max_length: int = 512,
    layers: tuple[int, ...] = (-1,),
    claims: Optional[list[dict]] = None,
    allow_download: bool = False,
) -> dict[str, Any]:
    """Run CPU-safe inference to extract hidden-state statistics and anomalies."""
    start = time.time()
    if not isinstance(text, str) or not text.strip():
        return {
            "status": "unavailable",
            "reason": "Input text is empty.",
            "experimental": True,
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
            "experimental": True,
            "latency_ms": round((time.time() - start) * 1000, 1),
        }

    try:
        import torch

        enc, offset_map, tok_texts = _tokenize_texts(tokenizer, [text], max_length)
        enc_inputs = {k: v.to(meta["device"]) for k, v in enc.items()}

        with torch.inference_mode():
            outputs = model(**enc_inputs, output_hidden_states=True)

        stats = calculate_hidden_state_statistics(
            hidden_states=getattr(outputs, "hidden_states", None),
            attention_mask=enc_inputs.get("attention_mask"),
            layers=layers,
        )
        res = analyze_hidden_state_anomalies(
            stats_result=stats,
            offset_mapping=offset_map,
            tokens_text=tok_texts,
            claims=claims,
        )
        # Explicitly drop reference to heavy GPU/CPU outputs immediately
        del outputs
        res["model"] = model_name
        res["device"] = meta["device"]
        res["latency_ms"] = round((time.time() - start) * 1000, 1)
        return res
    except Exception as e:
        err = f"Hidden-state extraction failed ({type(e).__name__}: {e})"
        logger.error(err)
        return {
            "status": "error",
            "error": err,
            "model": model_name,
            "device": meta.get("device", device),
            "experimental": True,
            "latency_ms": round((time.time() - start) * 1000, 1),
        }

