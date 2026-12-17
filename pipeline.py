"""
Main pipeline orchestrator for the RAG Hallucination Detection system.

Provides the end-to-end pipeline that ties together ingestion,
retrieval, generation, verification, correction, and final verification.
"""

import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from config.settings import get_config, Verdict, DOCUMENTS_DIR, INDEXES_DIR

logger = logging.getLogger(__name__)


def _compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_corpus_manifest_inputs(
    source_path: Path,
    supported_formats: tuple[str, ...],
    chunk_size: int,
    chunk_overlap: int,
    embedding_model: str,
) -> tuple[str, list[dict]]:
    """Compute deterministic corpus hash and per-file metadata."""
    source_path = Path(source_path)
    if source_path.is_file():
        files = [source_path]
    elif source_path.is_dir():
        files = sorted(
            f for f in source_path.iterdir()
            if f.is_file() and f.suffix.lower() in supported_formats
        )
    else:
        return "", []

    file_records: list[dict] = []
    hasher = hashlib.sha256()
    hasher.update(f"cs={chunk_size}|co={chunk_overlap}|emb={embedding_model}|".encode("utf-8"))

    for f in files:
        try:
            file_hash = _compute_file_sha256(f)
            size_bytes = f.stat().st_size
        except OSError:
            file_hash = "unreadable"
            size_bytes = -1
        file_records.append({
            "name": f.name,
            "size_bytes": size_bytes,
            "sha256": file_hash[:16],
        })
        hasher.update(f"{f.name}:{size_bytes}:{file_hash}|".encode("utf-8"))

    return hasher.hexdigest()[:24], file_records


class RAGPipeline:
    """
    End-to-end RAG pipeline with claim-level verification and correction.

    Usage:
        pipeline = RAGPipeline()
        pipeline.ingest_documents(Path("data/documents"))
        result = pipeline.run_query("What is RAG?")
    """

    def __init__(self, config=None):
        self.config = config or get_config()
        self._retriever = None
        self._chunks: list[dict] = []
        self._is_indexed = False
        self._chunk_size: Optional[int] = None
        self._chunk_overlap: Optional[int] = None
        self._corpus_hash: Optional[str] = None
        self._corpus_files: list[dict] = []
        self._ingestion_errors: list[dict] = []
        self._ingestion_warnings: list[str] = []
        self._ingestion_duplicates: list[dict] = []
        self._risk_meta_classifier = None
        self._risk_calibrator: Optional[dict] = None
        self._loaded_risk_model_path: Optional[str] = None
        self._loaded_risk_calibrator_path: Optional[str] = None

    def _resolve_risk_artifacts(
        self,
        risk_meta_classifier: Optional[Any] = None,
        risk_calibrator: Optional[dict] = None,
        risk_model_path: Optional[str] = None,
        risk_calibrator_path: Optional[str] = None,
        experimental_ml_enabled: Optional[bool] = None,
    ) -> dict[str, Any]:
        """
        Resolve ML meta-classifier and validation calibrator from explicit objects or
        configured artifact paths. Missing or invalid artifacts degrade safely to heuristic /
        uncalibrated scoring with explicit warnings rather than crashing inference.

        Layer C (Experimental ML) remains disabled by default for global config paths unless
        ``experimental_ml_enabled`` is True or caller supplies explicit classifier objects/paths.
        """
        warnings: list[str] = []
        exp_flag = (
            bool(experimental_ml_enabled)
            if experimental_ml_enabled is not None
            else bool(getattr(self.config.risk, "experimental_ml_enabled", False))
        )

        # 1. Resolve meta-classifier
        active_clf = risk_meta_classifier
        if active_clf is not None:
            model_status = "provided"
            resolved_model_path = None
        else:
            cfg_model_path = getattr(self.config.risk, "model_path", None)
            if risk_model_path is None and cfg_model_path and not exp_flag:
                resolved_model_path = None
                model_status = "disabled_by_default_experimental_only"
            else:
                resolved_model_path = risk_model_path or (cfg_model_path if exp_flag else None)
                if not resolved_model_path:
                    model_status = "not_configured_heuristic_fallback"
                elif self._risk_meta_classifier is not None and self._loaded_risk_model_path == resolved_model_path:
                    active_clf = self._risk_meta_classifier
                    model_status = "loaded_cached"
                else:
                    from verification.risk.meta_classifier import RiskMetaClassifier
                    try:
                        active_clf = RiskMetaClassifier.load(Path(resolved_model_path))
                        self._risk_meta_classifier = active_clf
                        self._loaded_risk_model_path = resolved_model_path
                        model_status = "loaded_from_disk"
                    except FileNotFoundError as e:
                        model_status = "missing_artifact_heuristic_fallback"
                        warnings.append(str(e))
                        logger.warning("Risk meta-classifier missing (%s); falling back to heuristic risk.", e)
                    except Exception as e:
                        model_status = "invalid_artifact_heuristic_fallback"
                        warnings.append(f"Failed to load risk meta-classifier from {resolved_model_path}: {e}")
                        logger.warning("Risk meta-classifier invalid (%s); falling back to heuristic risk.", e)

        # 2. Resolve calibrator
        active_cal = risk_calibrator
        if active_cal is not None:
            cal_status = "provided_valid" if active_cal.get("is_calibrated") else "provided_uncalibrated"
            resolved_cal_path = None
        else:
            cfg_cal_path = getattr(self.config.risk, "calibrator_path", None)
            if risk_calibrator_path is None and cfg_cal_path and not exp_flag:
                resolved_cal_path = None
                cal_status = "disabled_by_default_experimental_only"
            else:
                resolved_cal_path = risk_calibrator_path or (cfg_cal_path if exp_flag else None)
                if not resolved_cal_path:
                    cal_status = "not_configured"
                elif self._risk_calibrator is not None and self._loaded_risk_calibrator_path == resolved_cal_path:
                    active_cal = self._risk_calibrator
                    cal_status = "loaded_cached"
                else:
                    from verification.risk.calibration import load_calibrator
                    try:
                        active_cal = load_calibrator(Path(resolved_cal_path))
                        self._risk_calibrator = active_cal
                        self._loaded_risk_calibrator_path = resolved_cal_path
                        cal_status = "loaded_from_disk"
                    except FileNotFoundError as e:
                        cal_status = "missing_artifact_uncalibrated"
                        warnings.append(str(e))
                        logger.warning("Risk calibrator missing (%s); keeping raw ML scores uncalibrated.", e)
                    except Exception as e:
                        cal_status = "invalid_artifact_uncalibrated"
                        warnings.append(f"Failed to load risk calibrator from {resolved_cal_path}: {e}")
                        logger.warning("Risk calibrator invalid (%s); keeping raw ML scores uncalibrated.", e)

        return {
            "meta_classifier": active_clf,
            "calibrator": active_cal,
            "model_load_status": model_status,
            "calibrator_load_status": cal_status,
            "model_path": resolved_model_path,
            "calibrator_path": resolved_cal_path,
            "experimental_ml_active": active_clf is not None,
            "artifact_warnings": warnings,
        }

    # ------------------------------------------------------------------
    # Document Ingestion & Index Persistence
    # ------------------------------------------------------------------

    def ingest_documents(
        self,
        source_path: Path,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        embedding_model: Optional[str] = None,
        index_dir: Optional[Path] = None,
        persist_index: bool = False,
    ) -> dict:
        """
        Ingest documents: load, clean, chunk, and index.

        Preserves per-file errors, actual chunking hyperparameters, and
        embedding model provenance. Optionally saves persisted indexes with
        corpus/model metadata.
        """
        from ingestion.loaders import load_document, load_directory_with_report
        from ingestion.cleaning import clean_pages
        from ingestion.chunking import chunk_pages
        from retrieval.search import RetrieverManager

        start = time.time()

        source_path = Path(source_path)
        cs = int(chunk_size if chunk_size is not None else self.config.retrieval.chunk_size)
        co = int(chunk_overlap if chunk_overlap is not None else self.config.retrieval.chunk_overlap)
        emb_model = embedding_model or self.config.embedding.model_name

        if cs <= 0:
            raise ValueError(f"chunk_size must be positive, got {cs}")
        if co < 0 or co >= cs:
            raise ValueError(f"chunk_overlap ({co}) must be >= 0 and < chunk_size ({cs})")

        self._ingestion_errors = []
        self._ingestion_warnings = []
        self._ingestion_duplicates = []
        files_loaded: list[str] = []

        # Load with per-file reporting
        if source_path.is_dir():
            report = load_directory_with_report(
                source_path,
                self.config.supported_formats,
                self.config.max_file_size_mb,
            )
            pages = report["pages"]
            files_loaded = report["files_loaded"]
            self._ingestion_errors = report["file_errors"]
            self._ingestion_warnings = report["warnings"]
            self._ingestion_duplicates = report.get("duplicates", [])
        elif source_path.is_file():
            try:
                pages = load_document(source_path, self.config.max_file_size_mb)
                if pages:
                    files_loaded = [source_path.name]
                else:
                    self._ingestion_errors = [{
                        "file": source_path.name,
                        "error": f"No extractable text found in {source_path.name}.",
                    }]
            except Exception as e:
                err_msg = f"{type(e).__name__}: {e}"
                self._ingestion_errors = [{"file": source_path.name, "error": err_msg}]
                pages = []
        else:
            raise FileNotFoundError(f"Path not found: {source_path}")

        if not pages:
            self._is_indexed = False
            self._chunks = []
            self._retriever = None
            if persist_index:
                self.clear_persisted_index(index_dir)
            err_detail = (
                "; ".join(f"{e['file']}: {e['error']}" for e in self._ingestion_errors)
                if self._ingestion_errors
                else "No text extracted from documents."
            )
            return {
                "status": "error",
                "message": err_detail,
                "pages_extracted": 0,
                "pages_after_cleaning": 0,
                "total_chunks": 0,
                "chunk_size": cs,
                "chunk_overlap": co,
                "files_loaded": [],
                "file_errors": list(self._ingestion_errors),
                "warnings": list(self._ingestion_warnings),
                "duplicates": list(self._ingestion_duplicates),
            }

        # Clean
        cleaned = clean_pages(pages)

        # Chunk
        self._chunks = chunk_pages(cleaned, chunk_size=cs, chunk_overlap=co)

        if not self._chunks:
            self._is_indexed = False
            self._retriever = None
            return {
                "status": "error",
                "message": "No chunks created after text cleaning.",
                "pages_extracted": len(pages),
                "pages_after_cleaning": len(cleaned),
                "total_chunks": 0,
                "chunk_size": cs,
                "chunk_overlap": co,
                "files_loaded": files_loaded,
                "file_errors": list(self._ingestion_errors),
                "warnings": list(self._ingestion_warnings),
            }

        # Index
        self._retriever = RetrieverManager()
        index_stats = self._retriever.index_chunks(
            self._chunks,
            model_name=emb_model,
            device=self.config.embedding.device,
            batch_size=self.config.embedding.batch_size,
        )

        corpus_hash, file_records = _compute_corpus_manifest_inputs(
            source_path=source_path,
            supported_formats=self.config.supported_formats,
            chunk_size=cs,
            chunk_overlap=co,
            embedding_model=emb_model,
        )
        self._chunk_size = cs
        self._chunk_overlap = co
        self._corpus_hash = corpus_hash
        self._corpus_files = file_records
        self._is_indexed = True
        elapsed = time.time() - start

        status_label = "partial_success" if self._ingestion_errors else "success"

        if persist_index:
            target_dir = Path(index_dir) if index_dir else INDEXES_DIR
            self._retriever.save(
                target_dir,
                metadata={
                    "corpus_hash": corpus_hash,
                    "files": file_records,
                    "chunk_size": cs,
                    "chunk_overlap": co,
                    "total_chunks": len(self._chunks),
                    "pages_extracted": len(pages),
                    "pages_after_cleaning": len(cleaned),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
            )

        result = {
            "status": status_label,
            "pages_extracted": len(pages),
            "pages_after_cleaning": len(cleaned),
            "total_chunks": len(self._chunks),
            "chunk_size": cs,
            "chunk_overlap": co,
            "corpus_hash": corpus_hash,
            "files_loaded": files_loaded,
            "file_errors": list(self._ingestion_errors),
            "warnings": list(self._ingestion_warnings),
            "duplicates": list(self._ingestion_duplicates),
            "indexing": index_stats,
            "loaded_from_cache": False,
            "total_time_seconds": round(elapsed, 2),
        }

        logger.info("Ingestion complete: %s", result)
        return result

    def load_or_ingest_documents(
        self,
        source_path: Path,
        index_dir: Optional[Path] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        embedding_model: Optional[str] = None,
    ) -> dict:
        """
        Reuse a persisted index ONLY when corpus hash, chunking parameters,
        and embedding-model metadata all match; otherwise rebuild and persist.
        """
        from retrieval.search import RetrieverManager
        from retrieval.embeddings import embed_query, get_embedding_status

        source_path = Path(source_path)
        target_dir = Path(index_dir) if index_dir else INDEXES_DIR
        cs = int(chunk_size if chunk_size is not None else self.config.retrieval.chunk_size)
        co = int(chunk_overlap if chunk_overlap is not None else self.config.retrieval.chunk_overlap)
        emb_model = embedding_model or self.config.embedding.model_name

        corpus_hash, file_records = _compute_corpus_manifest_inputs(
            source_path=source_path,
            supported_formats=self.config.supported_formats,
            chunk_size=cs,
            chunk_overlap=co,
            embedding_model=emb_model,
        )

        manifest_path = target_dir / "manifest.json"
        if corpus_hash and manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                # Verify live embedding backend availability matches cached index
                embed_query("cache_probe", emb_model, self.config.embedding.device)
                live_emb = get_embedding_status()

                matches = (
                    manifest.get("corpus_hash") == corpus_hash
                    and manifest.get("chunk_size") == cs
                    and manifest.get("chunk_overlap") == co
                    and manifest.get("embedding_model_requested") == emb_model
                    and bool(manifest.get("embedding_is_fallback", False)) == bool(live_emb.get("is_fallback", False))
                    and manifest.get("embedding_model_used") == (live_emb.get("actual_model") or emb_model)
                )
                if matches:
                    rm = RetrieverManager()
                    rm.load(target_dir)
                    if rm.is_indexed and rm.bm25_store.chunks:
                        self._retriever = rm
                        self._chunks = list(rm.bm25_store.chunks)
                        self._chunk_size = cs
                        self._chunk_overlap = co
                        self._corpus_hash = corpus_hash
                        self._corpus_files = file_records
                        self._is_indexed = True
                        self._ingestion_errors = []
                        self._ingestion_warnings = []
                        logger.info("Loaded matching persisted index from %s (%d chunks)", target_dir, len(self._chunks))
                        return {
                            "status": "success",
                            "pages_extracted": manifest.get("pages_extracted", 0),
                            "pages_after_cleaning": manifest.get("pages_after_cleaning", 0),
                            "total_chunks": len(self._chunks),
                            "chunk_size": cs,
                            "chunk_overlap": co,
                            "corpus_hash": corpus_hash,
                            "files_loaded": [r["name"] for r in file_records],
                            "file_errors": [],
                            "warnings": [],
                            "indexing": rm.status,
                            "loaded_from_cache": True,
                            "total_time_seconds": 0.0,
                        }
            except Exception as e:
                logger.warning("Persisted index at %s could not be reused (%s); rebuilding.", target_dir, e)

        return self.ingest_documents(
            source_path=source_path,
            chunk_size=cs,
            chunk_overlap=co,
            embedding_model=emb_model,
            index_dir=target_dir,
            persist_index=True,
        )

    @staticmethod
    def clear_persisted_index(index_dir: Optional[Path] = None) -> None:
        """Remove persisted index artifacts so deleted documents never remain queryable."""
        target_dir = Path(index_dir) if index_dir else INDEXES_DIR
        if not target_dir.exists():
            return
        for fname in ("manifest.json", "bm25_store.pkl", "faiss.index", "faiss_chunks.json", "faiss_embeddings.npy"):
            p = target_dir / fname
            if p.exists() and p.is_file():
                try:
                    p.unlink()
                except OSError as exc:
                    logger.warning("Failed to remove stale index file %s: %s", p, exc)

    def delete_document(
        self,
        document_name: str,
        documents_dir: Optional[Path] = None,
        index_dir: Optional[Path] = None,
        store: Optional[Any] = None,
    ) -> dict[str, Any]:
        """
        Safely delete a single document and keep in-memory chunks, persisted disk
        indexes, and optional SQLite document registry completely synchronized.
        """
        safe_name = Path(document_name).name
        if safe_name != document_name or safe_name in ("", ".", ".."):
            raise ValueError(f"Invalid document name for deletion: {document_name!r}")

        docs_root = Path(documents_dir) if documents_dir else DOCUMENTS_DIR
        idx_root = Path(index_dir) if index_dir else INDEXES_DIR
        target = (docs_root / safe_name).resolve()
        if target.parent != docs_root.resolve():
            raise ValueError("Path traversal rejected during document deletion.")

        existed = target.exists() and target.is_file()
        if existed:
            target.unlink()

        if store is not None and hasattr(store, "delete_document_metadata"):
            store.delete_document_metadata(safe_name)

        remaining = [
            f for f in docs_root.iterdir()
            if f.is_file() and f.suffix.lower() in self.config.supported_formats
        ] if docs_root.exists() else []

        if not remaining:
            self._retriever = None
            self._chunks = []
            self._is_indexed = False
            self._corpus_hash = None
            self._corpus_files = []
            self.clear_persisted_index(idx_root)
            return {
                "status": "cleared",
                "deleted_file": safe_name,
                "existed": existed,
                "remaining_files": 0,
                "total_chunks": 0,
            }

        reingest = self.ingest_documents(
            docs_root,
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
            index_dir=idx_root,
            persist_index=True,
        )
        return {
            "status": reingest.get("status", "success"),
            "deleted_file": safe_name,
            "existed": existed,
            "remaining_files": len(remaining),
            "total_chunks": reingest.get("total_chunks", 0),
            "ingestion": reingest,
        }

    # ------------------------------------------------------------------
    # Query Pipeline
    # ------------------------------------------------------------------

    def run_query(
        self,
        query: str,
        retrieval_method: Optional[str] = None,
        top_k: Optional[int] = None,
        alpha: Optional[float] = None,
        correction_strategy: Optional[str] = None,
        run_correction: bool = True,
        llm_model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        allow_nli_fallback: Optional[bool] = None,
        entailment_threshold: Optional[float] = None,
        contradiction_threshold: Optional[float] = None,
        rrf_k: Optional[int] = None,
        dense_weight: Optional[float] = None,
        bm25_weight: Optional[float] = None,
        enable_reranker: Optional[bool] = None,
        reranker_model: Optional[str] = None,
        reranker_threshold: Optional[float] = None,
        enable_query_expansion: Optional[bool] = None,
        enable_query_rewriting: Optional[bool] = None,
        enable_internal_signals: Optional[bool] = None,
        internal_signal_model: Optional[str] = None,
        enable_perplexity: Optional[bool] = None,
        enable_entropy: Optional[bool] = None,
        enable_hidden_states: Optional[bool] = None,
        enable_attention: Optional[bool] = None,
        enable_risk_assessment: Optional[bool] = None,
        enable_experimental_ml: Optional[bool] = None,
        risk_meta_classifier: Optional[Any] = None,
        risk_calibrator: Optional[dict] = None,
        risk_model_path: Optional[str] = None,
        risk_calibrator_path: Optional[str] = None,
        source_filter: Optional[list[str]] = None,
        auto_scope: bool = True,
        exhaustive_mode: Optional[bool] = None,
        unsupported_includes_insufficient: bool = True,
    ) -> dict:
        """
        Run the full query pipeline: retrieve -> generate -> verify -> correct -> re-verify.

        Enforces 3-layer separation:
          - Layer A (Primary): Evidence retrieval, NLI verification, consistency, aggregation
          - Layer B (Supplementary): Heuristic risk aggregation & optional internal uncertainty
          - Layer C (Experimental): Disabled by default unless valid ML/calibrator artifacts enabled
        """
        if not query or not str(query).strip():
            return {"error": "Query cannot be empty."}
        if not self._is_indexed or self._retriever is None:
            return {"error": "No documents indexed. Please ingest documents first."}

        pipeline_start = time.time()
        method = retrieval_method or self.config.retrieval.method
        k = top_k or self.config.retrieval.top_k
        a = alpha if alpha is not None else self.config.retrieval.hybrid_alpha
        active_rrf_k = int(rrf_k if rrf_k is not None else self.config.retrieval.rrf_k)
        active_dense_w = dense_weight if dense_weight is not None else self.config.retrieval.dense_weight
        active_bm25_w = bm25_weight if bm25_weight is not None else self.config.retrieval.bm25_weight
        active_rerank = bool(
            enable_reranker if enable_reranker is not None else self.config.retrieval.enable_reranker
        )
        active_rerank_model = reranker_model or self.config.retrieval.reranker_model
        active_rerank_thresh = (
            reranker_threshold if reranker_threshold is not None else self.config.retrieval.reranker_threshold
        )
        active_q_exp = bool(
            enable_query_expansion
            if enable_query_expansion is not None
            else self.config.retrieval.enable_query_expansion
        )
        active_q_rew = bool(
            enable_query_rewriting
            if enable_query_rewriting is not None
            else self.config.retrieval.enable_query_rewriting
        )
        active_int_enabled = bool(
            enable_internal_signals
            if enable_internal_signals is not None
            else self.config.internal_signals.enabled
        )
        active_int_model = internal_signal_model or self.config.internal_signals.model_name
        active_int_ppl = (
            enable_perplexity
            if enable_perplexity is not None
            else self.config.internal_signals.enable_perplexity
        )
        active_int_ent = (
            enable_entropy
            if enable_entropy is not None
            else self.config.internal_signals.enable_token_entropy
        )
        active_int_hs = (
            enable_hidden_states
            if enable_hidden_states is not None
            else self.config.internal_signals.enable_hidden_states
        )
        active_int_attn = (
            enable_attention
            if enable_attention is not None
            else self.config.internal_signals.enable_attention_analysis
        )
        strategy = correction_strategy or self.config.correction.strategy
        active_llm = llm_model or self.config.llm.model_name
        active_temp = float(temperature if temperature is not None else self.config.llm.temperature)
        active_max_tok = int(max_tokens if max_tokens is not None else self.config.llm.max_tokens)
        allow_fb = bool(
            allow_nli_fallback
            if allow_nli_fallback is not None
            else self.config.verification.allow_nli_fallback
        )
        ent_thresh = float(
            entailment_threshold
            if entailment_threshold is not None
            else self.config.verification.entailment_threshold
        )
        con_thresh = float(
            contradiction_threshold
            if contradiction_threshold is not None
            else self.config.verification.contradiction_threshold
        )

        # 1. Retrieve with structured Phase 3 report (supports document scoping & exhaustive mode)
        retrieval_report = self._retriever.retrieve_with_report(
            query=query,
            method=method,
            top_k=k,
            alpha=a,
            dense_weight=active_dense_w,
            bm25_weight=active_bm25_w,
            rrf_k=active_rrf_k,
            use_reranker=active_rerank,
            reranker_model=active_rerank_model,
            reranker_threshold=active_rerank_thresh,
            enable_query_expansion=active_q_exp,
            enable_query_rewriting=active_q_rew,
            source_filter=source_filter,
            auto_scope=auto_scope,
            exhaustive_mode=exhaustive_mode,
        )
        evidence_chunks = retrieval_report["retrieved_chunks"]
        for ch in evidence_chunks:
            ch["retrieved_via"] = "initial"

        # 2. Generate answer
        from generation.answer_generator import format_grounded_response, generate_answer
        from generation.gemini_client import is_groq_model

        active_llm_key = (
            getattr(self.config.llm, "groq_api_key", None)
            if is_groq_model(active_llm)
            else self.config.llm.api_key
        )

        gen_result = generate_answer(
            query=query,
            evidence_chunks=evidence_chunks,
            model_name=active_llm,
            api_key=active_llm_key,
            temperature=active_temp,
            max_tokens=active_max_tok,
        )

        # 3. Extract claims
        from verification.claim_extractor import extract_claims

        claim_result = extract_claims(
            answer=gen_result["answer"],
            method="llm",
            model_name=active_llm,
            api_key=active_llm_key,
        )

        # 4. Verify claims
        from verification.verdict_mapper import verify_all_claims
        from evaluation.claim_metrics import compare_before_after

        verification_result = verify_all_claims(
            claims=claim_result["claims"],
            evidence_chunks=evidence_chunks,
            nli_model_name=self.config.verification.nli_model,
            nli_device=self.config.verification.device,
            entailment_threshold=ent_thresh,
            contradiction_threshold=con_thresh,
            allow_fallback=allow_fb,
            abstained=claim_result.get("is_abstention", False),
            batch_size=self.config.verification.batch_size,
            retriever_manager=self._retriever,
            retrieval_method=method,
            alpha=a,
            match_evidence=True,
            enable_factual_checks=True,
            enable_semantic_consistency=self.config.verification.enable_semantic_consistency,
            use_llm_verifier=self.config.verification.use_llm_verifier,
            llm_model_name=active_llm,
            api_key=active_llm_key,
            enable_five_level=True,
            unsupported_includes_insufficient=unsupported_includes_insufficient,
        )

        # 5. Correction + Final Verification (against complete evidence set)
        correction_result = None
        final_verification = None
        correction_comparison = None
        correction_skipped_reason = None
        complete_evidence_pool = list(evidence_chunks)

        if run_correction and verification_result["verdicts"]:
            if verification_result.get("verification_status") == "error":
                correction_skipped_reason = (
                    "Initial claim verification encountered verifier errors; "
                    "correction was skipped to avoid corrupting unverified content."
                )
                logger.warning(correction_skipped_reason)
            else:
                has_problems = any(
                    v["verdict"] != Verdict.SUPPORTED
                    for v in verification_result["verdicts"]
                )

                if has_problems:
                    from correction.correction_pipeline import correct_claims, merge_evidence_chunks

                    llm_config = {
                        "model_name": active_llm,
                        "api_key": active_llm_key,
                        "temperature": active_temp,
                        "max_tokens": active_max_tok,
                        "retrieval_method": method,
                        "alpha": a,
                        "re_retrieval_top_k": self.config.correction.re_retrieval_top_k,
                    }

                    correction_result = correct_claims(
                        original_answer=gen_result["answer"],
                        verdicts=verification_result["verdicts"],
                        evidence_chunks=evidence_chunks,
                        retriever_manager=self._retriever,
                        llm_config=llm_config,
                        strategy=strategy,
                    )

                    # Complete evidence set used during initial retrieval + correction re-retrieval
                    complete_evidence_pool = merge_evidence_chunks(
                        evidence_chunks,
                        correction_result.get("evidence_used") or [],
                    )

                    # 6. Final verification of corrected answer against COMPLETE evidence set
                    corrected_answer = correction_result["corrected_answer"]
                    final_claims = extract_claims(
                        answer=corrected_answer,
                        method="llm",
                        model_name=active_llm,
                        api_key=active_llm_key,
                    )

                    is_abstained = bool(
                        correction_result.get("abstained", False)
                        or final_claims.get("is_abstention", False)
                    )

                    final_verification = verify_all_claims(
                        claims=final_claims["claims"],
                        evidence_chunks=complete_evidence_pool,
                        nli_model_name=self.config.verification.nli_model,
                        nli_device=self.config.verification.device,
                        entailment_threshold=ent_thresh,
                        contradiction_threshold=con_thresh,
                        allow_fallback=allow_fb,
                        abstained=is_abstained,
                        batch_size=self.config.verification.batch_size,
                        retriever_manager=self._retriever,
                        retrieval_method=method,
                        alpha=a,
                        match_evidence=True,
                        enable_factual_checks=True,
                        enable_semantic_consistency=self.config.verification.enable_semantic_consistency,
                        use_llm_verifier=self.config.verification.use_llm_verifier,
                        llm_model_name=active_llm,
                        api_key=active_llm_key,
                        enable_five_level=True,
                    )
                    final_verification["claims"] = final_claims["claims"]
                    final_verification["extraction"] = final_claims
                    final_verification["evidence_used"] = complete_evidence_pool

                    correction_comparison = compare_before_after(
                        initial_verdicts=verification_result["verdicts"],
                        final_verdicts=final_verification["verdicts"],
                        initial_status=verification_result.get("verification_status", "verified"),
                        final_status=final_verification.get("verification_status", "verified"),
                        abstained=is_abstained,
                    )

        # 7. Optional experimental model-internal signals (strictly separate from Phase 4 verdicts)
        from verification.internal_signals.analyzer import analyze_internal_signals

        internal_signals_result = analyze_internal_signals(
            text=gen_result.get("answer", ""),
            claims=claim_result.get("claims", []),
            enabled=active_int_enabled,
            enable_perplexity=active_int_ppl,
            enable_entropy=active_int_ent,
            enable_hidden_states=active_int_hs,
            enable_attention=active_int_attn,
            model_name=active_int_model,
            device=self.config.internal_signals.device,
            max_length=self.config.internal_signals.max_length,
            batch_size=self.config.internal_signals.batch_size,
            layers=self.config.internal_signals.layers,
        )

        # 8. Phase 6 multi-signal risk aggregation & calibration (never alters Phase 4 verdicts)
        active_risk_enabled = (
            self.config.risk.enabled if enable_risk_assessment is None else enable_risk_assessment
        )
        if active_risk_enabled:
            from verification.risk.aggregator import calculate_answer_risk, calculate_claim_risk
            from verification.risk.explanation import explain_risk_prediction
            from verification.risk.feature_extractor import (
                extract_answer_risk_features,
                extract_risk_features,
            )
            from verification.risk.report import build_answer_risk_report, build_risk_report

            resolved_risk = self._resolve_risk_artifacts(
                risk_meta_classifier=risk_meta_classifier,
                risk_calibrator=risk_calibrator,
                risk_model_path=risk_model_path,
                risk_calibrator_path=risk_calibrator_path,
                experimental_ml_enabled=enable_experimental_ml,
            )
            active_clf = resolved_risk["meta_classifier"]
            active_cal = resolved_risk["calibrator"]

            claim_features = [
                extract_risk_features(
                    verdict_entry=v,
                    retrieval_report=retrieval_report,
                    internal_signals_report=internal_signals_result,
                )
                for v in verification_result.get("verdicts", [])
            ]
            answer_features = extract_answer_risk_features(
                claim_feature_list=claim_features,
                retrieval_report=retrieval_report,
                internal_signals_report=internal_signals_result,
            )
            claim_risks = [
                calculate_claim_risk(
                    cf,
                    meta_classifier=active_clf,
                    calibrator=active_cal,
                )
                for cf in claim_features
            ]
            claim_reports = [
                build_risk_report(
                    verdict_entry=v,
                    features_record=cf,
                    risk_result=cr,
                    explanation=explain_risk_prediction(
                        cf, cr, meta_classifier=active_clf
                    ),
                )
                for v, cf, cr in zip(
                    verification_result.get("verdicts", []),
                    claim_features,
                    claim_risks,
                )
            ]
            answer_risk = calculate_answer_risk(claim_risks, answer_features=answer_features)
            risk_assessment_result: dict[str, Any] = {
                "status": "success",
                **build_answer_risk_report(
                    answer_risk=answer_risk,
                    claim_reports=claim_reports,
                    answer_features=answer_features,
                    metadata={
                        "verifier_used": verification_result.get("verifier_used"),
                        "internal_signals_status": internal_signals_result.get("status"),
                        "meta_classifier_used": (
                            active_clf.model_type if active_clf else "heuristic_baseline"
                        ),
                        "model_load_status": resolved_risk["model_load_status"],
                        "calibrator_load_status": resolved_risk["calibrator_load_status"],
                        "calibrated_probability_available": bool(answer_risk.get("is_calibrated", False)),
                        "assessed_stage": "initial_answer",
                        "artifact_warnings": resolved_risk["artifact_warnings"],
                    },
                ),
            }
        else:
            risk_assessment_result = {"status": "disabled"}

        pipeline_latency = round((time.time() - pipeline_start) * 1000, 1)
        retriever_status = self._retriever.status if self._retriever else {}
        actual_cs = self._chunk_size if self._chunk_size is not None else self.config.retrieval.chunk_size
        actual_co = self._chunk_overlap if self._chunk_overlap is not None else self.config.retrieval.chunk_overlap

        # Compile result
        result = {
            "query": query,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "retrieval": {
                "method": method,
                "top_k": k,
                "alpha": a if method == "hybrid" else None,
                "rrf_k": active_rrf_k if method == "hybrid" else None,
                "chunks_retrieved": len(evidence_chunks),
                "evidence": evidence_chunks,
                "classification": retrieval_report.get("classification"),
                "confidence_reasons": retrieval_report.get("confidence_reasons", []),
                "conflicts_detected": retrieval_report.get("conflicts_detected", []),
                "missing_evidence_warnings": retrieval_report.get("missing_evidence_warnings", []),
                "dense_scores": retrieval_report.get("dense_scores", []),
                "bm25_scores": retrieval_report.get("bm25_scores", []),
                "rrf_scores": retrieval_report.get("rrf_scores", []),
                "reranking_scores": retrieval_report.get("reranking_scores"),
                "reranking_applied": retrieval_report.get("reranking_applied", False),
                "reranker_model": retrieval_report.get("reranker_model"),
                "reranker_error": retrieval_report.get("reranker_error"),
                "source_documents": retrieval_report.get("source_documents", []),
                "source_filter": retrieval_report.get("source_filter", []),
                "exhaustive_mode": retrieval_report.get("exhaustive_mode", False),
                "page_numbers": retrieval_report.get("page_numbers", []),
                "sections": retrieval_report.get("sections", []),
                "query_processing": retrieval_report.get("query_processing"),
                "latency_ms": retrieval_report.get("latency_ms"),
            },
            "evidence_pool": complete_evidence_pool,
            "generation": gen_result,
            "structured_response": format_grounded_response(
                answer=(
                    correction_result.get("corrected_answer")
                    if correction_result
                    else gen_result.get("answer", "")
                ),
                evidence_chunks=complete_evidence_pool,
                evidence_status=(
                    ((final_verification or verification_result).get("overall_assessment") or {})
                    .get("external_3label_summary", {})
                    .get("overall_label", "UNSUPPORTED")
                ),
                is_unrelated=bool(
                    retrieval_report.get("classification") == "MISSING"
                    or (
                        claim_result.get("is_abstention")
                        and not (correction_result and not correction_result.get("abstained"))
                    )
                ),
            ),
            "claims": claim_result,
            "verification": verification_result,
            "correction": correction_result,
            "correction_skipped_reason": correction_skipped_reason,
            "final_verification": final_verification,
            "correction_comparison": correction_comparison,
            "internal_signals": internal_signals_result,
            "risk_assessment": risk_assessment_result,
            "architecture_layers": {
                "layer_a_evidence_verification": {
                    "role": "Primary production verification backbone (verdicts never altered by Layer B/C)",
                    "retrieval_method": method,
                    "verifier_used": verification_result.get("verifier_used"),
                    "overall_verdict": (
                        (final_verification or verification_result).get("overall_assessment", {}).get("label")
                    ),
                },
                "layer_b_supplementary_risk": {
                    "role": "Diagnostic risk & optional surrogate internal uncertainty (non-authoritative)",
                    "heuristic_enabled": bool(active_risk_enabled),
                    "internal_signals_enabled": active_int_enabled,
                    "internal_signals_status": internal_signals_result.get("status"),
                },
                "layer_c_experimental_ml": {
                    "role": "Experimental ML classifier & validation calibration (disabled by default)",
                    "active": bool(
                        active_risk_enabled
                        and (risk_assessment_result.get("metadata") or {}).get("meta_classifier_used") != "heuristic_baseline"
                    ),
                    "model_load_status": (risk_assessment_result.get("metadata") or {}).get("model_load_status"),
                    "calibrator_load_status": (risk_assessment_result.get("metadata") or {}).get("calibrator_load_status"),
                },
            },
            "pipeline_config": {
                "retrieval_method": method,
                "top_k": k,
                "alpha": a if method == "hybrid" else None,
                "rrf_k": active_rrf_k if method == "hybrid" else None,
                "dense_weight": active_dense_w,
                "bm25_weight": active_bm25_w,
                "reranker_enabled": active_rerank,
                "reranker_model": active_rerank_model if active_rerank else None,
                "query_expansion_enabled": active_q_exp,
                "query_rewriting_enabled": active_q_rew,
                "chunk_size": actual_cs,
                "chunk_overlap": actual_co,
                "corpus_hash": self._corpus_hash,
                "indexed_files": [f["name"] for f in self._corpus_files],
                "embedding_model_requested": retriever_status.get("embedding_model_requested", self.config.embedding.model_name),
                "embedding_model": retriever_status.get("embedding_model", self.config.embedding.model_name),
                "embedding_is_fallback": retriever_status.get("embedding_is_fallback", False),
                "nli_model_requested": self.config.verification.nli_model,
                "nli_model": verification_result.get("verifier_used", self.config.verification.nli_model),
                "nli_is_fallback": verification_result.get("is_fallback", False),
                "allow_nli_fallback": allow_fb,
                "entailment_threshold": ent_thresh,
                "contradiction_threshold": con_thresh,
                "llm_model_requested": gen_result.get("model_requested", active_llm),
                "llm_model": gen_result.get("model_used", active_llm),
                "llm_is_fallback": gen_result.get("is_fallback", False),
                "temperature": active_temp,
                "max_tokens": active_max_tok,
                "correction_strategy": strategy if run_correction else "disabled",
                "internal_signals_enabled": active_int_enabled,
                "internal_signal_model": active_int_model if active_int_enabled else None,
                "risk_assessment_enabled": active_risk_enabled,
                "source_filter": retrieval_report.get("source_filter", []),
                "exhaustive_mode": retrieval_report.get("exhaustive_mode", False),
                "unsupported_includes_insufficient": unsupported_includes_insufficient,
            },
            "pipeline_latency_ms": pipeline_latency,
        }

        logger.info("Pipeline complete in %.1fms for query: %s", pipeline_latency, query[:80])
        return result

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_ready(self) -> bool:
        return self._is_indexed

    @property
    def status(self) -> dict:
        ret_status = self._retriever.status if self._retriever else {}
        return {
            "is_indexed": self._is_indexed,
            "total_chunks": len(self._chunks),
            "chunk_size": self._chunk_size,
            "chunk_overlap": self._chunk_overlap,
            "corpus_hash": self._corpus_hash,
            "corpus_files": list(self._corpus_files),
            "ingestion_errors": list(self._ingestion_errors),
            "retriever_status": ret_status or None,
            "config": {
                "embedding_model": ret_status.get("embedding_model", self.config.embedding.model_name),
                "nli_model": self.config.verification.nli_model,
                "llm_model": self.config.llm.model_name,
                "retrieval_method": self.config.retrieval.method,
                "top_k": self.config.retrieval.top_k,
            },
        }

    @property
    def chunks(self) -> list[dict]:
        return list(self._chunks)
