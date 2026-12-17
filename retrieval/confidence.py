"""
Retrieval confidence assessment and structured reporting for Phase 3 Advanced RAG.

Classifies retrieved evidence as:
    - RELEVANT
    - WEAKLY RELEVANT
    - CONFLICTING
    - MISSING
    - FAILED

Crucially avoids relying on a single similarity scalar alone by combining
lexical query coverage, backend retrieval scores (dense, BM25, RRF, reranker),
and passage-to-passage contradiction checks across top retrieved evidence.
"""

import re
from typing import Optional


class RetrievalConfidence:
    """Operational retrieval confidence classification labels."""
    RELEVANT = "RELEVANT"
    WEAKLY_RELEVANT = "WEAKLY RELEVANT"
    CONFLICTING = "CONFLICTING"
    MISSING = "MISSING"
    FAILED = "FAILED"


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "how", "in", "is",
    "it", "its", "may", "might", "of", "on", "or", "shall", "should", "that",
    "the", "their", "there", "these", "they", "this", "to", "was", "were",
    "what", "when", "where", "which", "who", "why", "will", "with", "would",
}

_NEGATION_WORDS = {
    "not", "no", "never", "none", "neither", "nor", "cannot", "cant",
    "dont", "doesnt", "didnt", "isnt", "arent", "wasnt", "werent",
    "false", "incorrect", "untrue", "without", "denied", "disputed",
}

_OPPOSING_PAIRS = (
    ("enabled", "disabled"),
    ("enable", "disable"),
    ("supported", "unsupported"),
    ("true", "false"),
    ("allow", "prohibit"),
    ("allowed", "prohibited"),
    ("increased", "decreased"),
    ("increase", "decrease"),
    ("higher", "lower"),
    ("public", "private"),
    ("active", "inactive"),
    ("mandatory", "optional"),
    ("required", "optional"),
    ("present", "absent"),
    ("valid", "invalid"),
    ("pass", "fail"),
    ("passed", "failed"),
)


def _content_tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]{2,}", (text or "").lower())
    return [w for w in words if w not in _STOPWORDS]


def _numeric_tokens(text: str) -> set[str]:
    return set(re.findall(r"\b\d+(?:\.\d+)?%?\b", (text or "").lower()))


def detect_conflicting_passages(chunks: list[dict], max_pairs: int = 5) -> list[dict]:
    """
    Detect potential factual conflicts between retrieved passages without running
    a heavy NLI model during retrieval.

    Looks for pairs sharing substantial topic vocabulary that exhibit either:
      1. Explicit polarity opposition (negation asymmetry).
      2. Mutually exclusive state terms (antonym pair on shared topic).
      3. Divergent numeric values / years on tightly overlapping sentences.
    """
    candidates = chunks[:max_pairs]
    conflicts: list[dict] = []

    for i in range(len(candidates)):
        c1 = candidates[i]
        t1 = c1.get("text", "")
        # Strip hyphenated technical identifiers like NO-INFO before checking negation polarity
        t1_clean = re.sub(r"\bno-info\b", "no_info_label", t1, flags=re.IGNORECASE)
        words1_all = set(re.findall(r"[a-z0-9_]+", t1_clean.lower()))
        toks1 = set(_content_tokens(t1_clean)) - _NEGATION_WORDS
        nums1 = _numeric_tokens(t1)

        for j in range(i + 1, len(candidates)):
            c2 = candidates[j]
            if c1.get("chunk_id") == c2.get("chunk_id"):
                continue
            t2 = c2.get("text", "")
            t2_clean = re.sub(r"\bno-info\b", "no_info_label", t2, flags=re.IGNORECASE)
            words2_all = set(re.findall(r"[a-z0-9_]+", t2_clean.lower()))
            toks2 = set(_content_tokens(t2_clean)) - _NEGATION_WORDS
            nums2 = _numeric_tokens(t2)

            same_source = bool(c1.get("source_name") and c1.get("source_name") == c2.get("source_name"))
            shared_topic = (toks1 & toks2) - nums1 - nums2
            if len(shared_topic) < 2:
                continue

            overlap_ratio = len(shared_topic) / max(1, min(len(toks1), len(toks2)))

            # Check 1: Polarity asymmetry on high shared topic overlap (stricter within same document)
            neg1 = bool(words1_all & _NEGATION_WORDS)
            neg2 = bool(words2_all & _NEGATION_WORDS)
            min_shared = 5 if same_source else 3
            min_ov = 0.65 if same_source else 0.45
            if neg1 != neg2 and (len(shared_topic) >= min_shared or overlap_ratio >= min_ov):
                conflicts.append({
                    "chunk_ids": [c1.get("chunk_id"), c2.get("chunk_id")],
                    "sources": [c1.get("source_name"), c2.get("source_name")],
                    "pages": [c1.get("page_number"), c2.get("page_number")],
                    "reason": (
                        f"Negation polarity mismatch across overlapping terms "
                        f"({', '.join(sorted(shared_topic)[:4])})."
                    ),
                })
                continue

            # Check 2: Exclusive antonym pairs on shared topic (ensure mutual exclusivity, not taxo discussions mentioning both terms)
            antonym_hit = None
            for left, right in _OPPOSING_PAIRS:
                if (
                    (left in words1_all and right not in words1_all and right in words2_all and left not in words2_all)
                    or (right in words1_all and left not in words1_all and left in words2_all and right not in words2_all)
                ):
                    antonym_hit = (left, right)
                    break
            if antonym_hit and (len(shared_topic) >= 3 and overlap_ratio >= 0.35):
                conflicts.append({
                    "chunk_ids": [c1.get("chunk_id"), c2.get("chunk_id")],
                    "sources": [c1.get("source_name"), c2.get("source_name")],
                    "pages": [c1.get("page_number"), c2.get("page_number")],
                    "reason": (
                        f"Mutually exclusive state terms '{antonym_hit[0]}' vs '{antonym_hit[1]}' "
                        f"on shared topic ({', '.join(sorted(shared_topic)[:4])})."
                    ),
                })
                continue

            # Check 3: Sentence-level divergent numbers/years on shared phrasing
            sents1 = [s.strip() for s in re.split(r"[.!?\n]+", t1) if s.strip()]
            sents2 = [s.strip() for s in re.split(r"[.!?\n]+", t2) if s.strip()]
            matched_num_conflict = False
            min_sent_shared = 6 if same_source else 4
            for s1 in sents1:
                st1 = set(_content_tokens(s1)) - _numeric_tokens(s1)
                sn1 = _numeric_tokens(s1)
                if not sn1 or len(st1) < min_sent_shared:
                    continue
                for s2 in sents2:
                    st2 = set(_content_tokens(s2)) - _numeric_tokens(s2)
                    sn2 = _numeric_tokens(s2)
                    if not sn2:
                        continue
                    shared_sent = st1 & st2
                    if len(shared_sent) >= min_sent_shared and sn1 != sn2 and not sn1.issubset(sn2) and not sn2.issubset(sn1):
                        conflicts.append({
                            "chunk_ids": [c1.get("chunk_id"), c2.get("chunk_id")],
                            "sources": [c1.get("source_name"), c2.get("source_name")],
                            "pages": [c1.get("page_number"), c2.get("page_number")],
                            "reason": (
                                f"Divergent numeric values ({sorted(sn1)} vs {sorted(sn2)}) "
                                f"on overlapping context ({', '.join(sorted(shared_sent)[:4])})."
                            ),
                        })
                        matched_num_conflict = True
                        break
                if matched_num_conflict:
                    break

    return conflicts


def assess_retrieval_confidence(
    query: str,
    chunks: list[dict],
    retrieval_method: str,
    retrieval_error: Optional[str] = None,
    dense_scores: Optional[list[dict]] = None,
    bm25_scores: Optional[list[dict]] = None,
    rrf_scores: Optional[list[dict]] = None,
    reranking_scores: Optional[list[dict]] = None,
    reranking_applied: bool = False,
    reranker_model: Optional[str] = None,
    reranker_error: Optional[str] = None,
    query_processing: Optional[dict] = None,
    latency_ms: Optional[float] = None,
) -> dict:
    """
    Build a structured retrieval report and assess overall retrieval confidence.
    """
    dense_list = list(dense_scores or [])
    bm25_list = list(bm25_scores or [])
    rrf_list = list(rrf_scores or [])

    sources: list[str] = []
    seen_sources: set[str] = set()
    pages: set[int] = set()
    sections: list[str] = []
    seen_sections: set[str] = set()

    for ch in chunks:
        src = ch.get("source_name")
        if src and src not in seen_sources:
            seen_sources.add(src)
            sources.append(src)
        pg = ch.get("page_number")
        if isinstance(pg, int):
            pages.add(pg)
        sec = ch.get("section") or (ch.get("metadata") or {}).get("section")
        if sec and sec not in seen_sections:
            seen_sections.add(sec)
            sections.append(sec)

    warnings: list[str] = []
    reasons: list[str] = []
    conflicts: list[dict] = []

    if retrieval_error:
        classification = RetrievalConfidence.FAILED
        reasons.append(f"Retrieval failed: {retrieval_error}")
        warnings.append("Retrieval backend failed; cannot verify claims against evidence.")
    elif not chunks:
        classification = RetrievalConfidence.MISSING
        reasons.append("No matching evidence chunks were retrieved for the query.")
        warnings.append("No supporting or contradicting evidence was found in indexed documents.")
    else:
        q_tokens = set(_content_tokens(query))
        if not q_tokens:
            q_tokens = set(re.findall(r"[a-z0-9]+", (query or "").lower()))

        chunk_coverages: list[float] = []
        union_matched: set[str] = set()
        for ch in chunks:
            c_toks = set(_content_tokens(ch.get("text", "")))
            if q_tokens:
                matched = q_tokens & c_toks
                union_matched |= matched
                chunk_coverages.append(len(matched) / len(q_tokens))
            else:
                chunk_coverages.append(0.0)

        max_cov = max(chunk_coverages) if chunk_coverages else 0.0
        union_cov = (len(union_matched) / len(q_tokens)) if q_tokens else 0.0
        top_dense = max((item["score"] for item in dense_list), default=None)
        top_bm25 = max((item["score"] for item in bm25_list), default=None)
        top_rerank = max((item["score"] for item in (reranking_scores or [])), default=None)

        conflicts = detect_conflicting_passages(chunks)

        if conflicts:
            classification = RetrievalConfidence.CONFLICTING
            reasons.append(
                f"Detected {len(conflicts)} potential passage conflict(s) across retrieved evidence."
            )
            warnings.append("Retrieved passages appear to contain conflicting statements.")
        elif max_cov == 0.0 and (top_bm25 is None or top_bm25 <= 0.0) and (top_dense is None or top_dense < 0.25):
            classification = RetrievalConfidence.MISSING
            reasons.append(
                "Zero query term overlap and low dense similarity across retrieved candidates."
            )
            warnings.append("Retrieved chunks do not sufficiently match query terms; evidence appears missing.")
        elif (
            (max_cov >= 0.45 and (top_bm25 is None or top_bm25 > 0.0) and (top_dense is None or top_dense >= 0.22))
            or (union_cov >= 0.60 and (top_dense is not None and top_dense >= 0.30))
            or (reranking_applied and top_rerank is not None and top_rerank > 0.0 and max_cov >= 0.30)
            or (top_dense is not None and top_dense >= 0.55 and max_cov >= 0.25)
        ):
            classification = RetrievalConfidence.RELEVANT
            reasons.append(
                f"Strong multi-signal evidence match (max_query_coverage={max_cov:.2f}, union_coverage={union_cov:.2f})."
            )
        else:
            classification = RetrievalConfidence.WEAKLY_RELEVANT
            reasons.append(
                f"Partial or weak evidence alignment (max_query_coverage={max_cov:.2f}, union_coverage={union_cov:.2f})."
            )
            warnings.append("Retrieved evidence only partially addresses the query; treat answer with caution.")

    if reranker_error:
        warnings.append(f"Reranker fallback used: {reranker_error}")

    effective_query = (query_processing or {}).get("effective_query", query)
    return {
        "query": query,
        "effective_query": effective_query,
        "query_processing": query_processing,
        "retrieved_chunks": chunks,
        "retrieval_method": retrieval_method,
        "dense_scores": dense_list,
        "bm25_scores": bm25_list,
        "rrf_scores": rrf_list,
        "reranking_scores": reranking_scores,
        "source_documents": sources,
        "page_numbers": sorted(pages),
        "sections": sections,
        "classification": classification,
        "confidence_reasons": reasons,
        "conflicts_detected": conflicts,
        "missing_evidence_warnings": warnings,
        "reranking_applied": reranking_applied,
        "reranker_model": reranker_model,
        "reranker_error": reranker_error,
        "latency_ms": latency_ms,
    }
