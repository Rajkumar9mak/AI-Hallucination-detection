"""
Streamlit session state, resource caching, and active-analysis helpers for Phase 7.

Ensures heavyweight model checks and disk lookups avoid repeated work on every rerun,
prevents sensitive user queries from entering shared caches, and keeps large tensors
out of session state.
"""

import json
from pathlib import Path
from typing import Any, Optional

import streamlit as st  # type: ignore

from config.settings import DATA_DIR, DOCUMENTS_DIR, INDEXES_DIR, get_config

NAV_PAGES: list[tuple[str, str, str]] = [
    ("overview", "🏠", "Overview"),
    ("chat", "💬", "AI Chat"),
    ("claim_analysis", "🛡️", "Claim Analysis"),
    ("evidence_explorer", "🔍", "Evidence Explorer"),
    ("internal_signals", "🧠", "Internal Signals"),
    ("risk_assessment", "⚠️", "Risk Assessment"),
    ("research_dashboard", "📊", "Research Dashboard"),
    ("document_management", "📁", "Document Management"),
    ("model_settings", "⚙️", "Model Settings"),
]


def init_session_state() -> None:
    """Initialize required Streamlit session state keys safely."""
    defaults: dict[str, Any] = {
        "pipeline": None,
        "last_result": None,
        "ingestion_stats": None,
        "experiment_history": [],
        "current_page": "overview",
        "active_conversation_id": None,
        "show_share_modal": False,
        "show_chat_attach": False,
        "startup_ingestion_error": None,
        "startup_ingestion_warnings": [],
        "ui_theme": "dark",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def get_theme() -> str:
    return str(st.session_state.get("ui_theme", "dark")).lower()


@st.cache_data(ttl=15, show_spinner=False)
def check_hf_model_cached(model_name: str) -> dict[str, Any]:
    """
    Safely check whether a Hugging Face model snapshot is present locally without
    triggering any network download.
    """
    if not model_name:
        return {"cached": False, "detail": "No model name specified."}
    try:
        from huggingface_hub import snapshot_download
        path = snapshot_download(repo_id=model_name, local_files_only=True)
        return {"cached": True, "detail": f"Cached locally ({Path(path).name})"}
    except Exception:
        return {"cached": False, "detail": "Not cached locally (offline unavailable)"}


@st.cache_data(ttl=10, show_spinner=False)
def load_phase6_ablation_json() -> Optional[dict[str, Any]]:
    """Load saved Phase 6 ablation results from disk when present."""
    ablation_path = DATA_DIR / "results" / "phase6_ablation_latest.json"
    if not ablation_path.exists():
        return None
    try:
        return json.loads(ablation_path.read_text(encoding="utf-8"))
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def get_shared_retriever_config_note() -> str:
    """Lightweight marker proving resource cache readiness without holding model weights."""
    return "cpu-ready"


def sync_pipeline_with_documents(force_reindex: bool = False) -> Optional[Any]:
    """
    Synchronize session pipeline with indexed files on disk cleanly once, reusing
    manifest-validated cached indexes unless ``force_reindex`` is True.
    """
    config = get_config()
    doc_file_names = sorted(
        f.name for f in DOCUMENTS_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in config.supported_formats
    ) if DOCUMENTS_DIR.exists() else []

    curr_pipeline = st.session_state.get("pipeline")
    indexed_sources = (
        sorted({c.get("source_name") for c in curr_pipeline.chunks})
        if curr_pipeline and hasattr(curr_pipeline, "chunks") and curr_pipeline.chunks
        else []
    )

    if force_reindex or curr_pipeline is None or doc_file_names != indexed_sources:
        if doc_file_names:
            try:
                from pipeline import RAGPipeline
                pipe = RAGPipeline(config=config)
                cs = int(st.session_state.get("cfg_chunk_size", config.retrieval.chunk_size))
                co = int(st.session_state.get("cfg_chunk_overlap", config.retrieval.chunk_overlap))
                if force_reindex:
                    stats = pipe.ingest_documents(
                        DOCUMENTS_DIR,
                        index_dir=INDEXES_DIR,
                        chunk_size=cs,
                        chunk_overlap=co,
                        embedding_model=config.embedding.model_name,
                        persist_index=True,
                    )
                else:
                    stats = pipe.load_or_ingest_documents(
                        DOCUMENTS_DIR,
                        index_dir=INDEXES_DIR,
                        chunk_size=cs,
                        chunk_overlap=co,
                        embedding_model=config.embedding.model_name,
                    )
                st.session_state.ingestion_stats = stats
                if stats.get("status") == "error":
                    st.session_state.pipeline = None
                    st.session_state.startup_ingestion_error = stats.get("message", "Unknown ingestion error.")
                else:
                    st.session_state.pipeline = pipe
                    st.session_state.startup_ingestion_error = None
                    file_errs = [f"{e['file']}: {e['error']}" for e in stats.get("file_errors", [])]
                    st.session_state.startup_ingestion_warnings = file_errs + stats.get("warnings", [])
                    try:
                        from ui.conversation_store import ConversationStore
                        db_store = ConversationStore()
                        chunk_cnt_map: dict[str, int] = {}
                        for ch in pipe.chunks:
                            sn = str(ch.get("source_name") or "")
                            chunk_cnt_map[sn] = chunk_cnt_map.get(sn, 0) + 1
                        for finfo in pipe._corpus_files:
                            fname = finfo.get("name", "")
                            if fname:
                                db_store.upsert_document_metadata(
                                    document_name=fname,
                                    content_hash=finfo.get("sha256"),
                                    size_bytes=int(finfo.get("size_bytes", 0)),
                                    chunk_count=chunk_cnt_map.get(fname, 0),
                                    chunk_size=cs,
                                    chunk_overlap=co,
                                    status="indexed" if chunk_cnt_map.get(fname, 0) > 0 else "error",
                                )
                    except Exception:
                        pass
            except Exception as e:
                from generation.gemini_client import sanitize_error_message
                st.session_state.pipeline = None
                st.session_state.startup_ingestion_error = sanitize_error_message(f"{type(e).__name__}: {e}")
        else:
            if (INDEXES_DIR / "manifest.json").exists():
                try:
                    from pipeline import RAGPipeline
                    RAGPipeline.clear_persisted_index(INDEXES_DIR)
                except Exception:
                    pass
            st.session_state.pipeline = None
            st.session_state.ingestion_stats = None
            st.session_state.startup_ingestion_error = None
            st.session_state.startup_ingestion_warnings = []

    return st.session_state.get("pipeline")


def get_active_analysis(store=None) -> tuple[Optional[dict[str, Any]], str]:
    """
    Return the active pipeline analysis result dictionary from session state or fall
    back to the most recent assistant message persisted in SQLite.
    """
    last_res = st.session_state.get("last_result")
    if isinstance(last_res, dict) and last_res:
        return last_res, "Current session query"

    if store is not None:
        active_id = st.session_state.get("active_conversation_id")
        if active_id:
            msgs = store.get_messages(active_id)
            for m in reversed(msgs):
                if m.get("role") == "assistant" and isinstance(m.get("metadata"), dict):
                    return m["metadata"], "Active conversation history"
        recent = store.get_recent_analyses(limit=1)
        if recent and isinstance(recent[0].get("metadata"), dict):
            return recent[0]["metadata"], f"Latest stored analysis ({recent[0].get('created_at', '')})"

    return None, "None"
