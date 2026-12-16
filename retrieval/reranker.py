"""
Optional CPU-compatible cross-encoder reranking module for retrieved chunks.

Designed for low-RAM CPU systems (disabled by default; lazily loaded and
cached when enabled, with graceful fallback if unavailable).
"""

import logging
import os
import time
from typing import Any, Optional, Protocol

logger = logging.getLogger(__name__)


class _RerankPredictor(Protocol):
    """Structural interface for cross-encoder reranking models."""

    def predict(self, pairs: list[tuple[str, str]], /, **kwargs: Any) -> Any: ...


_reranker_cache: dict[tuple[str, str], tuple[Optional[_RerankPredictor], str, Optional[str]]] = {}


def reset_reranker_cache() -> None:
    """Clear cached reranker instances (primarily for testing)."""
    _reranker_cache.clear()


def _get_reranker(
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    device: str = "cpu",
) -> tuple[Optional[_RerankPredictor], str, Optional[str]]:
    """Lazily load and cache a CrossEncoder reranker without crashing if unavailable."""
    cache_key = (model_name, device)
    if cache_key in _reranker_cache:
        return _reranker_cache[cache_key]

    try:
        from sentence_transformers import CrossEncoder
        logger.info("Loading cross-encoder reranker: %s (device=%s)", model_name, device)
        try:
            model = CrossEncoder(model_name, device=device, local_files_only=True)
        except Exception:
            if (
                os.getenv("HF_HUB_OFFLINE", "").strip() == "1"
                or os.getenv("TRANSFORMERS_OFFLINE", "").strip() == "1"
            ):
                raise
            model = CrossEncoder(model_name, device=device)
        entry = (model, model_name, None)
        _reranker_cache[cache_key] = entry
        return entry
    except Exception as e:
        err_msg = f"{type(e).__name__}: {e}"
        logger.warning("Reranker '%s' unavailable (%s); keeping base retrieval order.", model_name, err_msg)
        entry = (None, "unavailable", err_msg)
        _reranker_cache[cache_key] = entry
        return entry


def rerank_chunks(
    query: str,
    chunks: list[dict],
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    device: str = "cpu",
    batch_size: int = 16,
    score_threshold: Optional[float] = None,
    top_k: Optional[int] = None,
) -> dict:
    """
    Rerank retrieved candidate chunks using a cross-encoder.

    Gracefully returns the original candidate order with ``applied=False`` if
    the reranker model cannot be loaded or inference fails.
    """
    start = time.time()
    if not query or not query.strip() or not chunks:
        return {
            "chunks": list(chunks),
            "applied": False,
            "reranker_model": model_name,
            "reranker_used": "skipped",
            "error": None,
            "reranking_scores": [],
            "filtered_below_threshold": 0,
            "latency_ms": 0.0,
        }

    model, used_model, load_err = _get_reranker(model_name=model_name, device=device)
    if model is None:
        return {
            "chunks": list(chunks),
            "applied": False,
            "reranker_model": model_name,
            "reranker_used": used_model,
            "error": load_err,
            "reranking_scores": None,
            "filtered_below_threshold": 0,
            "latency_ms": round((time.time() - start) * 1000, 1),
        }

    pairs = [(query, c.get("text", "")) for c in chunks]
    try:
        try:
            raw_scores = model.predict(pairs, batch_size=batch_size)
        except TypeError:
            raw_scores = model.predict(pairs)
        scores = [float(s) for s in raw_scores]
    except Exception as e:
        err_msg = f"Reranker inference failed ({type(e).__name__}: {e})"
        logger.warning(err_msg)
        return {
            "chunks": list(chunks),
            "applied": False,
            "reranker_model": model_name,
            "reranker_used": used_model,
            "error": err_msg,
            "reranking_scores": None,
            "filtered_below_threshold": 0,
            "latency_ms": round((time.time() - start) * 1000, 1),
        }

    enriched: list[dict] = []
    score_records: list[dict] = []
    for chunk, r_score in zip(chunks, scores):
        updated = dict(chunk)
        updated["rerank_score"] = r_score
        updated["pre_rerank_score"] = updated.get("score")
        updated["score"] = r_score
        ret_scores = dict(updated.get("retrieval_scores") or {})
        ret_scores["rerank_score"] = r_score
        updated["retrieval_scores"] = ret_scores
        enriched.append(updated)
        score_records.append({
            "chunk_id": updated.get("chunk_id"),
            "source_name": updated.get("source_name"),
            "score": round(r_score, 6),
        })

    enriched.sort(key=lambda item: float(item.get("rerank_score", 0.0)), reverse=True)
    score_records.sort(key=lambda item: item["score"], reverse=True)

    filtered_count = 0
    final_chunks = enriched
    if score_threshold is not None:
        above = [c for c in enriched if float(c.get("rerank_score", 0.0)) >= float(score_threshold)]
        filtered_count = len(enriched) - len(above)
        final_chunks = above

    if top_k is not None and top_k > 0:
        final_chunks = final_chunks[:top_k]

    return {
        "chunks": final_chunks,
        "applied": True,
        "reranker_model": model_name,
        "reranker_used": used_model,
        "error": None,
        "reranking_scores": score_records,
        "filtered_below_threshold": filtered_count,
        "latency_ms": round((time.time() - start) * 1000, 1),
    }
