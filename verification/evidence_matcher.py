"""
Evidence-to-claim matcher using Phase 3 retrieval & conflict signals.

Selects only evidence passages relevant to each specific claim, fetches targeted
evidence when needed via RetrieverManager, computes claim-level evidence coverage,
and detects conflicting source passages without polluting unrelated claims.
"""

import logging
import re
from typing import Optional

from retrieval.confidence import detect_conflicting_passages

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "how", "in",
    "is", "it", "its", "may", "of", "on", "or", "that", "the", "their",
    "there", "these", "they", "this", "to", "was", "were", "what", "when",
    "where", "which", "who", "why", "will", "with", "would",
}


def _tokens(text: str) -> set[str]:
    return {
        w for w in re.findall(r"[a-z0-9]{2,}", (text or "").lower())
        if w not in _STOPWORDS
    }


def _score_chunk_for_claim(claim_tokens: set[str], chunk: dict) -> float:
    """Compute lexical token coverage + normalized retrieval bonus for claim relevance."""
    if not claim_tokens:
        return 0.0
    ev_tokens = _tokens(chunk.get("text", ""))
    if not ev_tokens:
        return 0.0
    matched = claim_tokens & ev_tokens
    lexical_cov = len(matched) / len(claim_tokens)
    return round(lexical_cov, 4)


def match_evidence_to_claims(
    claims: list[dict],
    evidence_chunks: list[dict],
    retriever_manager=None,
    retrieval_method: str = "hybrid",
    top_k_per_claim: int = 4,
    alpha: float = 0.5,
    min_lexical_coverage: float = 0.15,
    allow_targeted_retrieval: bool = True,
) -> list[dict]:
    """
    Match relevant evidence chunks to each extracted claim and compute coverage.

    Crucially excludes completely unrelated retrieved passages from being treated
    as verification evidence for a given claim, and tracks conflicting passages.
    """
    matched_results: list[dict] = []

    for claim in claims:
        claim_text = claim.get("claim_text", "")
        c_tokens = _tokens(claim_text)

        scored_pool: list[tuple[float, dict]] = []
        seen_ids: set[str] = set()

        for ch in evidence_chunks or []:
            cid = ch.get("chunk_id") or ch.get("text", "")[:40]
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            cov = _score_chunk_for_claim(c_tokens, ch)
            # Accept chunk if it shares meaningful topic overlap OR has high dense score alongside >=1 token match
            dense_sc = ch.get("dense_score")
            has_topic_link = cov >= min_lexical_coverage or (
                cov > 0 and dense_sc is not None and float(dense_sc) >= 0.45
            )
            if has_topic_link:
                item = dict(ch)
                item["claim_lexical_coverage"] = cov
                scored_pool.append((cov, item))

        # Optionally trigger targeted Phase 3 retrieval if initial pool lacks strong match
        if (
            allow_targeted_retrieval
            and retriever_manager is not None
            and (not scored_pool or max(s for s, _ in scored_pool) < 0.35)
        ):
            try:
                rep = retriever_manager.retrieve_with_report(
                    query=claim_text,
                    method=retrieval_method,
                    top_k=top_k_per_claim,
                    alpha=alpha,
                    use_reranker=False,
                    enable_query_expansion=True,
                )
                for ch in rep.get("retrieved_chunks", []):
                    cid = ch.get("chunk_id") or ch.get("text", "")[:40]
                    if cid in seen_ids:
                        continue
                    seen_ids.add(cid)
                    cov = _score_chunk_for_claim(c_tokens, ch)
                    dense_sc = ch.get("dense_score")
                    if cov >= min_lexical_coverage or (
                        cov > 0 and dense_sc is not None and float(dense_sc) >= 0.45
                    ):
                        item = dict(ch)
                        item["retrieved_via"] = item.get("retrieved_via", "claim_targeted")
                        item["claim_lexical_coverage"] = cov
                        scored_pool.append((cov, item))
            except Exception as e:
                logger.warning("Targeted claim evidence retrieval failed: %s", e)

        scored_pool.sort(key=lambda pair: pair[0], reverse=True)
        selected = [item for _, item in scored_pool[:top_k_per_claim]]

        # Compute union coverage across all matched chunks for this claim
        union_tokens: set[str] = set()
        for ch in selected:
            union_tokens |= (_tokens(ch.get("text", "")) & c_tokens)
        evidence_coverage = round(len(union_tokens) / len(c_tokens), 4) if c_tokens else 0.0

        conflicts = detect_conflicting_passages(selected) if len(selected) >= 2 else []

        matched_results.append({
            "claim": claim,
            "matched_evidence": selected,
            "evidence_coverage": evidence_coverage,
            "conflicting_sources": conflicts,
            "has_conflicting_evidence": len(conflicts) > 0,
        })

    return matched_results
