"""
Unified retrieval interface for the RAG system.

Supports BM25-only, dense-only (FAISS), and hybrid RRF retrieval with optional
query processing, optional CPU cross-encoder reranking, structured evidence
traceability, and multi-signal retrieval confidence assessment.
"""

import json
import logging
import re
import time
from pathlib import Path
from typing import Optional

from retrieval.bm25_store import BM25Store
from retrieval.confidence import assess_retrieval_confidence
from retrieval.embeddings import embed_chunks, embed_query, get_embedding_status
from retrieval.faiss_store import FAISSStore
from retrieval.hybrid import hybrid_search
from retrieval.query_processor import process_query
from retrieval.reranker import rerank_chunks

logger = logging.getLogger(__name__)


def _enrich_chunk_traceability(chunk: dict, method: str) -> dict:
    """Ensure every retrieved chunk exposes normalized traceability fields."""
    item = dict(chunk)
    meta = dict(item.get("metadata") or {})
    section = item.get("section") or meta.get("section")
    item["section"] = section
    item["retrieval_method"] = item.get("retrieval_method") or method

    scores = dict(item.get("retrieval_scores") or {})
    raw_score = item.get("score")
    if method == "bm25":
        bm25_val = float(raw_score) if raw_score is not None else item.get("bm25_score")
        item["bm25_score"] = bm25_val
        scores.setdefault("bm25_score", bm25_val)
    elif method == "dense":
        dense_val = float(raw_score) if raw_score is not None else item.get("dense_score")
        item["dense_score"] = dense_val
        scores.setdefault("dense_score", dense_val)
    else:
        if item.get("bm25_score") is not None:
            scores.setdefault("bm25_score", float(item["bm25_score"]))
        if item.get("dense_score") is not None:
            scores.setdefault("dense_score", float(item["dense_score"]))
        if item.get("rrf_score") is not None:
            scores.setdefault("rrf_score", float(item["rrf_score"]))
    if item.get("rerank_score") is not None:
        scores["rerank_score"] = float(item["rerank_score"])

    item["retrieval_scores"] = scores
    return item


def detect_target_documents(query: str, available_sources: list[str]) -> list[str]:
    """
    Detect when a user query unambiguously targets specific indexed document(s).
    Returns a matching subset of ``available_sources``, or [] to search all.
    """
    if not query or len(available_sources) <= 1:
        return []
    q_low = query.lower()
    if any(
        phrase in q_low
        for phrase in (
            "both pdf", "both paper", "both document", "all pdf", "all document",
            "compare both", "compare the two", "between the two", "across both",
        )
    ):
        return []

    ordered_sources = sorted(set(available_sources))
    matched: list[str] = []

    # 1. Direct filename or stem match
    for src in ordered_sources:
        stem = Path(src).stem.lower()
        if src.lower() in q_low or (len(stem) >= 4 and stem in q_low):
            matched.append(src)
    if 0 < len(matched) < len(ordered_sources):
        return matched

    # 2. Known paper/topic signatures when both target PDFs are present (only if strict subset matches)
    sig_rules = [
        (("mathematics", "zhang", "mitrana", "00856", "hallucination mitigation"), ("mathematics", "00856", "mitigation")),
        (("emnlp", "raghalu", "zimmerman", "tredup", "two-tiered", "two tiered", "no-info"), ("emnlp", "2024")),
    ]
    matched_sigs: list[str] = []
    for query_hints, src_hints in sig_rules:
        if any(h in q_low for h in query_hints):
            for src in ordered_sources:
                if any(sh in src.lower() for sh in src_hints) and src not in matched_sigs:
                    matched_sigs.append(src)
    if 0 < len(matched_sigs) < len(ordered_sources):
        return matched_sigs

    # 3. Ordinal hints ("first pdf" / "second pdf") when corpus size == 2
    if len(ordered_sources) == 2:
        # Canonical order: [PDF1=mathematics..., PDF2=2024.emnlp...] if both exist, else sorted
        pdf1 = next((s for s in ordered_sources if "mathematics" in s.lower()), ordered_sources[0])
        pdf2 = next((s for s in ordered_sources if s != pdf1), ordered_sources[1])
        if any(k in q_low for k in ("first pdf", "first paper", "pdf 1", "paper 1", "document 1")):
            return [pdf1]
        if any(k in q_low for k in ("second pdf", "second paper", "pdf 2", "paper 2", "document 2")):
            return [pdf2]

    return []


def is_exhaustive_query(query: str) -> bool:
    """Detect list/enumeration/section-wide/table queries requiring higher recall."""
    q_low = (query or "").lower()
    return any(
        marker in q_low
        for marker in (
            "list all", "all methods", "all techniques", "all datasets", "all models",
            "all tables", "complete list", "every ", "summarize section", "overview of section",
            "all four", "all 4", "all three", "all 3", "taxonomy", "compare all",
        )
    )


class RetrieverManager:
    """
    Manages BM25 and FAISS stores and provides a unified retrieval API.

    Usage:
        manager = RetrieverManager()
        manager.index_chunks(chunks)
        results = manager.retrieve(query, method="hybrid", top_k=5)
        report = manager.retrieve_with_report(query, method="hybrid", top_k=5)
    """

    def __init__(self):
        self.bm25_store = BM25Store()
        self.faiss_store = FAISSStore()
        self._embedding_model: str = "all-MiniLM-L6-v2"
        self._embedding_model_used: str = "all-MiniLM-L6-v2"
        self._embedding_is_fallback: bool = False
        self._embedding_load_error: Optional[str] = None
        self._embedding_device: str = "cpu"
        self._index_metadata: dict = {}
        self.last_retrieval_report: Optional[dict] = None

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def index_chunks(
        self,
        chunks: list[dict],
        model_name: str = "all-MiniLM-L6-v2",
        device: str = "cpu",
        batch_size: int = 32,
    ) -> dict:
        """Build both BM25 and FAISS indexes from document chunks."""
        if not chunks:
            raise ValueError("No chunks to index")

        self._embedding_model = model_name
        self._embedding_device = device

        start = time.time()

        self.bm25_store.build_index(chunks)

        embeddings = embed_chunks(chunks, model_name, device, batch_size)
        emb_status = get_embedding_status()
        self._embedding_model_used = emb_status.get("actual_model") or model_name
        self._embedding_is_fallback = bool(emb_status.get("is_fallback", False))
        self._embedding_load_error = emb_status.get("load_error")
        self.faiss_store.build_index(chunks, embeddings)

        elapsed = time.time() - start
        stats = {
            "total_chunks": len(chunks),
            "bm25_indexed": self.bm25_store.total_documents,
            "bm25_backend": self.bm25_store.backend,
            "faiss_indexed": self.faiss_store.total_vectors,
            "embedding_model": self._embedding_model_used,
            "embedding_model_requested": model_name,
            "embedding_is_fallback": self._embedding_is_fallback,
            "embedding_load_error": self._embedding_load_error,
            "vector_backend": self.faiss_store.backend,
            "indexing_time_seconds": round(elapsed, 2),
        }
        self._index_metadata = dict(stats)
        logger.info("Indexing complete: %s", stats)
        return stats

    # ------------------------------------------------------------------
    # Retrieval + Structured Reporting
    # ------------------------------------------------------------------

    def retrieve_with_report(
        self,
        query: str,
        method: str = "hybrid",
        top_k: int = 5,
        alpha: float = 0.5,
        dense_weight: Optional[float] = None,
        bm25_weight: Optional[float] = None,
        rrf_k: int = 60,
        use_reranker: bool = False,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        reranker_threshold: Optional[float] = None,
        enable_query_expansion: bool = True,
        enable_query_rewriting: bool = False,
        source_filter: Optional[list[str]] = None,
        auto_scope: bool = True,
        exhaustive_mode: Optional[bool] = None,
    ) -> dict:
        """
        Retrieve relevant chunks and return a complete Phase 3 retrieval report
        including score breakdowns, source/page traceability, optional reranking,
        document scoping, exhaustive sibling expansion, and confidence assessment.
        """
        if method not in ("bm25", "dense", "hybrid"):
            raise ValueError(f"Unknown retrieval method: {method}")

        start = time.time()
        q_trace = process_query(
            query=query,
            enable_expansion=enable_query_expansion,
            enable_rewriting=enable_query_rewriting,
        )
        effective_query = q_trace["effective_query"]

        if not effective_query:
            report = assess_retrieval_confidence(
                query=query or "",
                chunks=[],
                retrieval_method=method,
                query_processing=q_trace,
                latency_ms=0.0,
            )
            report["source_filter"] = list(source_filter) if source_filter else []
            report["exhaustive_mode"] = False
            self.last_retrieval_report = report
            return report

        indexed_chunks = self.bm25_store.chunks or self.faiss_store.chunks or []
        available_sources = sorted({str(c.get("source_name")) for c in indexed_chunks if c.get("source_name")})

        active_filter: list[str] = []
        if source_filter:
            active_filter = [s for s in source_filter if s in available_sources] or list(source_filter)
        elif auto_scope and len(available_sources) > 1:
            active_filter = detect_target_documents(q_trace["original_query"], available_sources)

        is_exhaustive = bool(exhaustive_mode) if exhaustive_mode is not None else is_exhaustive_query(q_trace["original_query"])
        effective_top_k = max(top_k, 10) if is_exhaustive else top_k

        candidate_k = max(effective_top_k * 2, effective_top_k + 5) if use_reranker else effective_top_k
        fetch_k = candidate_k
        if active_filter and indexed_chunks:
            fetch_k = min(len(indexed_chunks), max(candidate_k * 6, 40))

        retrieval_error: Optional[str] = None
        results: list[dict] = []

        try:
            if method == "bm25":
                results = self._retrieve_bm25(effective_query, fetch_k)
            elif method == "dense":
                results = self._retrieve_dense(effective_query, fetch_k)
            else:
                results = self._retrieve_hybrid(
                    query=effective_query,
                    top_k=fetch_k,
                    alpha=alpha,
                    rrf_k=rrf_k,
                    dense_weight=dense_weight,
                    bm25_weight=bm25_weight,
                )
        except Exception as e:
            retrieval_error = f"{type(e).__name__}: {e}"
            logger.exception("Retrieval failed (%s): %s", method, retrieval_error)
            results = []

        if active_filter:
            allowed_set = set(active_filter)
            results = [ch for ch in results if ch.get("source_name") in allowed_set]

        results = [_enrich_chunk_traceability(ch, method) for ch in results]

        # Front-matter metadata recall assist for author/title/affiliation/publication queries
        q_low_orig = (q_trace["original_query"] or "").lower()
        is_meta_query = any(
            kw in q_low_orig
            for kw in (
                "author", "authors", "who wrote", "written by", "title", "affiliation",
                "published", "received", "revised", "accepted", "doi", "abstract", "venue",
            )
        )
        if is_meta_query and indexed_chunks:
            allowed_set = set(active_filter) if active_filter else None
            q_meta_terms = set(re.findall(r"[a-z0-9]{2,}", q_low_orig))
            front_chunks = [
                cand for cand in indexed_chunks
                if cand.get("page_number") == 1
                and (not allowed_set or cand.get("source_name") in allowed_set)
            ]
            front_chunks.sort(
                key=lambda c: len(q_meta_terms & set(re.findall(r"[a-z0-9]{2,}", c.get("text", "").lower()))),
                reverse=True,
            )
            # Keep up to 4 query-relevant lead chunks per scoped document
            front_by_src: dict[str, int] = {}
            prepended: list[dict] = []
            existing_cids = {c.get("chunk_id") for c in results}
            for fc in front_chunks:
                src = str(fc.get("source_name", "unknown"))
                if front_by_src.get(src, 0) >= 4:
                    continue
                if fc.get("chunk_id") not in existing_cids:
                    enr = _enrich_chunk_traceability(dict(fc), f"{method}_frontmatter")
                    enr["score"] = enr.get("score") or 0.35
                    prepended.append(enr)
                    existing_cids.add(fc.get("chunk_id"))
                front_by_src[src] = front_by_src.get(src, 0) + 1
            if prepended:
                results = prepended + results

        reranking_scores: Optional[list[dict]] = None
        reranking_applied = False
        reranker_error: Optional[str] = None
        active_reranker: Optional[str] = None

        if use_reranker and results and not retrieval_error:
            rerank_res = rerank_chunks(
                query=q_trace["original_query"],
                chunks=results,
                model_name=reranker_model,
                device=self._embedding_device,
                score_threshold=reranker_threshold,
                top_k=effective_top_k,
            )
            results = rerank_res["chunks"]
            reranking_applied = bool(rerank_res["applied"])
            reranking_scores = rerank_res.get("reranking_scores")
            reranker_error = rerank_res.get("error")
            active_reranker = rerank_res.get("reranker_used")
            if not reranking_applied:
                results = results[:effective_top_k]
        else:
            results = results[:effective_top_k]

        # Exhaustive sibling expansion: include contiguous chunks in the same (source, section) or table when requested
        if is_exhaustive and results and indexed_chunks:
            seen_cids = {c.get("chunk_id") for c in results}
            allowed_set = set(active_filter) if active_filter else None
            seed_pairs = {
                (c.get("source_name"), c.get("section"))
                for c in results[:3]
                if c.get("section")
            }
            seed_table_pages = {
                (c.get("source_name"), c.get("page_number"))
                for c in results[:3]
                if (c.get("metadata") or {}).get("chunk_type") == "table" or "[Table]" in c.get("text", "")
            }
            max_exh = min(len(indexed_chunks), max(effective_top_k + 6, 16))
            for cand in indexed_chunks:
                if len(results) >= max_exh:
                    break
                cid = cand.get("chunk_id")
                if cid in seen_cids:
                    continue
                if allowed_set and cand.get("source_name") not in allowed_set:
                    continue
                in_sec = (cand.get("source_name"), cand.get("section")) in seed_pairs
                in_tbl_page = (cand.get("source_name"), cand.get("page_number")) in seed_table_pages
                if in_sec or in_tbl_page:
                    enriched = _enrich_chunk_traceability(dict(cand), f"{method}_exhaustive")
                    enriched["score"] = enriched.get("score") or 0.0
                    results.append(enriched)
                    seen_cids.add(cid)

        dense_scores = [
            {
                "chunk_id": ch.get("chunk_id"),
                "source_name": ch.get("source_name"),
                "score": round(float(ch["dense_score"]), 6),
            }
            for ch in results
            if ch.get("dense_score") is not None
        ]
        bm25_scores = [
            {
                "chunk_id": ch.get("chunk_id"),
                "source_name": ch.get("source_name"),
                "score": round(float(ch["bm25_score"]), 6),
            }
            for ch in results
            if ch.get("bm25_score") is not None
        ]
        rrf_scores = [
            {
                "chunk_id": ch.get("chunk_id"),
                "source_name": ch.get("source_name"),
                "score": round(float(ch["rrf_score"]), 6),
            }
            for ch in results
            if ch.get("rrf_score") is not None
        ]

        elapsed_ms = round((time.time() - start) * 1000, 1)
        report = assess_retrieval_confidence(
            query=q_trace["original_query"],
            chunks=results,
            retrieval_method=method,
            retrieval_error=retrieval_error,
            dense_scores=dense_scores,
            bm25_scores=bm25_scores,
            rrf_scores=rrf_scores,
            reranking_scores=reranking_scores,
            reranking_applied=reranking_applied,
            reranker_model=active_reranker or (reranker_model if use_reranker else None),
            reranker_error=reranker_error,
            query_processing=q_trace,
            latency_ms=elapsed_ms,
        )
        self.last_retrieval_report = report
        report["source_filter"] = active_filter
        report["exhaustive_mode"] = is_exhaustive

        logger.info(
            "Retrieval (%s, top_k=%d, filter=%s, exh=%s, conf=%s): %d results in %.1fms",
            method, top_k, active_filter or "all", is_exhaustive, report["classification"], len(results), elapsed_ms,
        )
        return report

    def retrieve(
        self,
        query: str,
        method: str = "hybrid",
        top_k: int = 5,
        alpha: float = 0.5,
        dense_weight: Optional[float] = None,
        bm25_weight: Optional[float] = None,
        rrf_k: int = 60,
        use_reranker: bool = False,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        reranker_threshold: Optional[float] = None,
        enable_query_expansion: bool = True,
        enable_query_rewriting: bool = False,
        source_filter: Optional[list[str]] = None,
        auto_scope: bool = True,
        exhaustive_mode: Optional[bool] = None,
    ) -> list[dict]:
        """
        Retrieve relevant chunks for a query (backward-compatible list return).
        Full confidence and score report is stored on ``self.last_retrieval_report``.
        """
        report = self.retrieve_with_report(
            query=query,
            method=method,
            top_k=top_k,
            alpha=alpha,
            dense_weight=dense_weight,
            bm25_weight=bm25_weight,
            rrf_k=rrf_k,
            use_reranker=use_reranker,
            reranker_model=reranker_model,
            reranker_threshold=reranker_threshold,
            enable_query_expansion=enable_query_expansion,
            enable_query_rewriting=enable_query_rewriting,
            source_filter=source_filter,
            auto_scope=auto_scope,
            exhaustive_mode=exhaustive_mode,
        )
        return report["retrieved_chunks"]

    def _retrieve_bm25(self, query: str, top_k: int) -> list[dict]:
        if not self.bm25_store.is_built:
            logger.warning("BM25 index not built — returning empty results")
            return []
        return self.bm25_store.search(query, top_k)

    def _retrieve_dense(self, query: str, top_k: int) -> list[dict]:
        if not self.faiss_store.is_built:
            logger.warning("FAISS index not built — returning empty results")
            return []
        qe = embed_query(query, self._embedding_model, self._embedding_device)
        return self.faiss_store.search(qe, top_k)

    def _retrieve_hybrid(
        self,
        query: str,
        top_k: int,
        alpha: float,
        rrf_k: int = 60,
        dense_weight: Optional[float] = None,
        bm25_weight: Optional[float] = None,
    ) -> list[dict]:
        if not self.bm25_store.is_built or not self.faiss_store.is_built:
            logger.warning("One or both indexes not built — falling back")
            if self.bm25_store.is_built:
                return self._retrieve_bm25(query, top_k)
            if self.faiss_store.is_built:
                return self._retrieve_dense(query, top_k)
            return []
        qe = embed_query(query, self._embedding_model, self._embedding_device)
        return hybrid_search(
            query=query,
            query_embedding=qe,
            bm25_store=self.bm25_store,
            faiss_store=self.faiss_store,
            top_k=top_k,
            alpha=alpha,
            k_constant=rrf_k,
            dense_weight=dense_weight,
            bm25_weight=bm25_weight,
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, dir_path: Path, metadata: Optional[dict] = None) -> None:
        """Save both indexes and corpus/embedding metadata manifest to disk."""
        dir_path = Path(dir_path)
        dir_path.mkdir(parents=True, exist_ok=True)
        self.bm25_store.save(dir_path / "bm25")
        self.faiss_store.save(dir_path / "faiss")

        manifest = {
            **self._index_metadata,
            **(metadata or {}),
            "embedding_model_requested": self._embedding_model,
            "embedding_model_used": self._embedding_model_used,
            "embedding_is_fallback": self._embedding_is_fallback,
            "embedding_load_error": self._embedding_load_error,
            "embedding_device": self._embedding_device,
            "vector_backend": self.faiss_store.backend,
        }
        with open(dir_path / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, default=str)

    def load(self, dir_path: Path) -> dict:
        """Load both indexes and manifest metadata from disk."""
        dir_path = Path(dir_path)
        bm25_dir = dir_path / "bm25"
        faiss_dir = dir_path / "faiss"
        manifest_path = dir_path / "manifest.json"
        if bm25_dir.exists():
            self.bm25_store.load(bm25_dir)
        if faiss_dir.exists():
            self.faiss_store.load(faiss_dir)
        manifest: dict = {}
        if manifest_path.exists():
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            self._index_metadata = manifest
            self._embedding_model = manifest.get("embedding_model_requested", self._embedding_model)
            self._embedding_model_used = manifest.get("embedding_model_used", self._embedding_model)
            self._embedding_is_fallback = bool(manifest.get("embedding_is_fallback", False))
            self._embedding_load_error = manifest.get("embedding_load_error")
            self._embedding_device = manifest.get("embedding_device", self._embedding_device)
        return manifest

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_indexed(self) -> bool:
        return self.bm25_store.is_built or self.faiss_store.is_built

    @property
    def status(self) -> dict:
        return {
            "bm25_ready": self.bm25_store.is_built,
            "bm25_backend": self.bm25_store.backend,
            "faiss_ready": self.faiss_store.is_built,
            "bm25_documents": self.bm25_store.total_documents,
            "faiss_vectors": self.faiss_store.total_vectors,
            "vector_backend": self.faiss_store.backend,
            "embedding_model": self._embedding_model_used,
            "embedding_model_requested": self._embedding_model,
            "embedding_is_fallback": self._embedding_is_fallback,
            "embedding_load_error": self._embedding_load_error,
        }
