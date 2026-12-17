"""
Document Management Page (Phase 7).

Supports uploading PDF, DOCX, TXT, Markdown, and CSV files, surfacing per-file
validation/ingestion errors and duplicate warnings, viewing document and chunk
counts, inspecting indexed chunks with source/page/section metadata, and safely
removing individual documents.
"""

import html
from pathlib import Path

import pandas as pd
import streamlit as st  # type: ignore

from config.settings import DOCUMENTS_DIR, INDEXES_DIR, get_config
from generation.gemini_client import sanitize_error_message
from ingestion.loaders import validate_file_content
from pipeline import RAGPipeline
from ui.conversation_store import ConversationStore
from ui.pages.ai_chat import _sanitize_upload_filename
from ui.state import sync_pipeline_with_documents
from ui.styles import clean_html


def validate_uploaded_file_bytes(name: str, raw_bytes: bytes, supported_formats: tuple, max_size_mb: int) -> tuple[bool, str]:
    """Validate an uploaded file's filename, extension, content header, non-emptiness, and size limit."""
    try:
        safe_name = _sanitize_upload_filename(name)
    except ValueError as ve:
        return False, f"{name}: {ve}"

    ext = Path(safe_name).suffix.lower()
    if ext not in supported_formats:
        return False, f"{safe_name}: unsupported format '{ext}' (allowed: {', '.join(supported_formats)})."
    if len(raw_bytes) == 0:
        return False, f"{safe_name}: file is empty (0 bytes)."
    max_bytes = max_size_mb * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        size_mb = len(raw_bytes) / (1024 * 1024)
        return False, f"{safe_name}: size {size_mb:.1f} MB exceeds {max_size_mb} MB limit."
    try:
        validate_file_content(raw_bytes, ext, safe_name)
    except ValueError as ve:
        return False, str(ve)
    return True, safe_name


def render_document_management() -> None:
    """Render Document Management & Chunk Inspector page."""
    config = get_config()
    pipeline = st.session_state.get("pipeline")
    stats = st.session_state.get("ingestion_stats") or {}

    st.header("📁 Document Management")
    st.caption("Upload, index, inspect, and safely manage PDF, DOCX, TXT, Markdown, and CSV knowledge sources.")

    if st.session_state.get("startup_ingestion_error"):
        st.error(f"Ingestion error: {st.session_state['startup_ingestion_error']}")

    # 1. Upload & Ingest Section
    st.subheader("Upload Documents")
    uploaded_files = st.file_uploader(
        "Supported formats: PDF, DOCX, TXT, MD, CSV",
        type=["pdf", "docx", "txt", "md", "csv"],
        accept_multiple_files=True,
        key="dm_file_uploader",
    )

    c_cs, c_co, c_btn = st.columns([1, 1, 1.2], vertical_alignment="bottom")
    with c_cs:
        chunk_size = st.number_input(
            "Chunk Size (chars)",
            min_value=100,
            max_value=2000,
            value=int(st.session_state.get("cfg_chunk_size", config.retrieval.chunk_size)),
            step=50,
            key="dm_chunk_size",
        )
    with c_co:
        max_co = max(0, chunk_size - 10)
        chunk_overlap = st.number_input(
            "Chunk Overlap (chars)",
            min_value=0,
            max_value=max_co,
            value=min(int(st.session_state.get("cfg_chunk_overlap", config.retrieval.chunk_overlap)), max_co),
            step=10,
            key="dm_chunk_overlap",
        )
    with c_btn:
        ingest_clicked = st.button("📥 Upload & Index Selected", type="primary", use_container_width=True, key="dm_ingest_btn")

    if ingest_clicked:
        if not uploaded_files:
            st.warning("Select one or more supported files first.")
        else:
            DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
            upload_errs: list[str] = []
            saved = 0
            for uf in uploaded_files:
                raw = uf.getvalue()
                ok, msg_or_name = validate_uploaded_file_bytes(
                    uf.name, raw, config.supported_formats, config.max_file_size_mb
                )
                if not ok:
                    upload_errs.append(msg_or_name)
                    continue
                try:
                    (DOCUMENTS_DIR / msg_or_name).write_bytes(raw)
                    saved += 1
                except Exception as e:
                    upload_errs.append(f"{msg_or_name}: {sanitize_error_message(e)}")

            for err in upload_errs:
                st.error(err)

            if saved > 0:
                st.session_state["cfg_chunk_size"] = chunk_size
                st.session_state["cfg_chunk_overlap"] = chunk_overlap
                with st.spinner("Extracting structure, chunking, and building FAISS + BM25 indexes..."):
                    sync_pipeline_with_documents(force_reindex=True)
                st.rerun()

    # Duplicate warnings & file errors
    for warn in stats.get("warnings") or []:
        st.warning(f"Ingestion warning: {warn}")
    for ferr in stats.get("file_errors") or []:
        st.error(f"File error ({ferr.get('file', '?')}): {ferr.get('error', 'Unknown')}")

    st.markdown("---")

    # 2. Indexed Documents Inventory
    st.subheader("Indexed Knowledge Base")
    doc_files = sorted(
        f for f in DOCUMENTS_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in config.supported_formats
    ) if DOCUMENTS_DIR.exists() else []

    if not doc_files:
        st.info("No documents stored in `data/documents/`. Upload PDF, DOCX, TXT, MD, or CSV files above.")
        return

    chunks = list(pipeline.chunks) if (pipeline and hasattr(pipeline, "chunks")) else []
    chunks_by_doc: dict[str, list[dict]] = {}
    for ch in chunks:
        src = str(ch.get("source_name", "Unknown"))
        chunks_by_doc.setdefault(src, []).append(ch)

    doc_rows = []
    for f in doc_files:
        doc_chunks = chunks_by_doc.get(f.name, [])
        pages = sorted({c.get("page_number") for c in doc_chunks if c.get("page_number") is not None})
        doc_rows.append({
            "Document Name": f.name,
            "Format": f.suffix.lower(),
            "Size (KB)": round(f.stat().st_size / 1024.0, 2),
            "Chunk Count": len(doc_chunks),
            "Pages Covered": len(pages) if pages else "N/A",
            "Indexed": "Yes" if doc_chunks else "Pending",
        })
    st.dataframe(pd.DataFrame(doc_rows), use_container_width=True, hide_index=True)

    st.caption(
        f"Total Documents: **{len(doc_files)}** | Total Chunks: **{len(chunks)}** | "
        f"Chunking: size={stats.get('chunk_size', config.retrieval.chunk_size)}, "
        f"overlap={stats.get('chunk_overlap', config.retrieval.chunk_overlap)}"
    )

    # Safe per-document deletion
    col_del_sel, col_del_btn = st.columns([2.2, 1.0], vertical_alignment="bottom")
    with col_del_sel:
        target_doc = st.selectbox(
            "Select Document to Remove Safely",
            options=[f.name for f in doc_files],
            key="dm_delete_select",
        )
    with col_del_btn:
        if st.button("🗑️ Remove Selected Document", use_container_width=True, key="dm_delete_btn"):
            store = ConversationStore()
            active_pipe = pipeline or RAGPipeline(config=config)
            with st.spinner(f"Removing {target_doc} and synchronizing index & database..."):
                del_res = active_pipe.delete_document(
                    target_doc,
                    documents_dir=DOCUMENTS_DIR,
                    index_dir=INDEXES_DIR,
                    store=store,
                )
            if del_res.get("status") == "cleared":
                st.session_state.pipeline = None
                st.session_state.ingestion_stats = None
            else:
                st.session_state.pipeline = active_pipe
                st.session_state.ingestion_stats = del_res.get("ingestion")
            st.rerun()

    st.markdown("---")

    # 3. Indexed Chunk Inspector
    st.subheader("Indexed Chunk Inspector")
    if not chunks:
        st.info("No indexed chunks in memory yet.")
        return

    inspect_doc = st.selectbox(
        "Filter Chunks by Document",
        options=["All Documents"] + [f.name for f in doc_files],
        key="dm_inspect_doc",
    )
    filtered_chunks = chunks if inspect_doc == "All Documents" else chunks_by_doc.get(inspect_doc, [])
    st.caption(f"Displaying up to 25 of {len(filtered_chunks)} chunk(s).")

    for ch in filtered_chunks[:25]:
        src = html.escape(str(ch.get("source_name", "Unknown")))
        page = html.escape(str(ch.get("page_number", "N/A")))
        sec = html.escape(str(ch.get("section") or "General"))
        cid = html.escape(str(ch.get("chunk_id", "?")))
        is_tbl = " [Table]" if ch.get("is_table") else ""
        st.markdown(clean_html(f"""
        <div class="evidence-box">
            <span class="evidence-citation">{src} • Page {page} • Section: {sec} • Chunk: {cid}{is_tbl}</span>
            <div>{html.escape(str(ch.get('text', ''))[:600]).replace(chr(10), '<br>')}</div>
        </div>
        """), unsafe_allow_html=True)
