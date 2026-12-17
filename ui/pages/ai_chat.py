"""
AI Chat page for ClaimGuard AI (Phase 7) — modern conversational interface
combining grounded QA, original + corrected answer transparency, 6-count
verification summary, copy & export helpers, inline document upload, and direct
links to Claim Analysis, Risk Assessment, and Internal Signals.
"""

import html
from pathlib import Path

import streamlit as st  # type: ignore

from config.settings import DEPRECATED_GEMINI_MODELS, DOCUMENTS_DIR, INDEXES_DIR, get_config
from generation.gemini_client import sanitize_error_message
from ingestion.loaders import validate_file_content
from pipeline import RAGPipeline
from ui.chat_components import (
    render_claim_card,
    render_correction_delta,
    render_verification_summary,
)
from ui.conversation_store import ConversationStore
from ui.styles import clean_html, get_theme_palette

_MODEL_OPTIONS: list[tuple[str, str]] = [
    ("Llama 3.3 70B (Groq)", "llama-3.3-70b-versatile"),
    ("Llama 3.1 8B (Groq)", "llama-3.1-8b-instant"),
    ("Gemini 3.8 Flash", "gemini-3.8-flash"),
    ("Extractive Synthesizer", "extractive-evidence-synthesizer"),
]
_LABEL_TO_MODEL = dict(_MODEL_OPTIONS)
_MODEL_TO_LABEL = {v: k for k, v in _MODEL_OPTIONS}


def _render_assistant_message(msg: dict, msg_index: int) -> None:
    """Render an assistant response with original answer transparency, 5-level summary, copy, and deep-inspect actions."""
    p = get_theme_palette()
    content = msg.get("content", "")
    meta = msg.get("metadata") or {}
    msg_key = msg.get("id") or f"idx_{msg_index}"

    with st.chat_message("assistant"):
        st.markdown(clean_html(f"""
        <div style="background: {p['bg_card']}; border: 1px solid {p['border']}; border-left: 4px solid {p['accent']}; border-radius: 14px; padding: 16px 20px; font-size: 15px; line-height: 1.6; color: {p['text_primary']};">
            {html.escape(content).replace(chr(10), '<br>')}
        </div>
        """), unsafe_allow_html=True)

        if not meta:
            return

        gen = meta.get("generation", {})
        original_answer = (gen.get("answer") or "").strip()
        if gen.get("is_fallback"):
            req_m = gen.get("model_requested", "LLM")
            used_m = gen.get("model_used", "fallback")
            err = gen.get("generation_error") or "LLM unavailable"
            st.warning(f"Generator fallback: requested `{req_m}`, used `{used_m}` ({err}).")

        # Never hide the original answer when correction produced a modified final answer
        if original_answer and original_answer != content.strip():
            with st.expander("📝 Original Generated Answer (Pre-Correction)", expanded=False):
                st.write(original_answer)

        if meta.get("correction_skipped_reason"):
            st.error(meta["correction_skipped_reason"])

        initial_verif = meta.get("verification") or {}
        final_verif = meta.get("final_verification")
        correction = meta.get("correction")
        comparison = meta.get("correction_comparison")

        effective_verif = final_verif if final_verif else initial_verif
        summary = effective_verif.get("summary", {})

        render_verification_summary(
            summary=summary,
            latency_ms=meta.get("pipeline_latency_ms", effective_verif.get("latency_ms", 0)),
            overall_assessment=effective_verif.get("overall_assessment"),
            verifier_used=effective_verif.get("verifier_used"),
            is_fallback=bool(effective_verif.get("is_fallback", False)),
            errors=effective_verif.get("errors"),
            verification_status=effective_verif.get("verification_status", "verified"),
        )

        # Complete 5-level claim count breakdown
        if summary:
            st.caption(
                f"Claim Breakdown — Extracted: **{summary.get('total_claims', 0)}** | "
                f"Supported: **{summary.get('supported', 0)}** | "
                f"Contradicted: **{summary.get('contradicted', 0)}** | "
                f"Partially Supported: **{summary.get('partially_supported', 0)}** | "
                f"Insufficient Evidence: **{summary.get('insufficient', 0)}** | "
                f"Not Verifiable: **{summary.get('not_verifiable', 0)}**"
            )

        # Explicit 4-part separation panel (Generated Answer | Evidence Verification | Hallucination Risk | Model Uncertainty)
        risk_blk = meta.get("risk_assessment") or {}
        ans_risk = risk_blk.get("answer_risk") or {}
        int_sig = meta.get("internal_signals") or {}
        ret_blk = meta.get("retrieval") or {}
        ov_lbl = (effective_verif.get("overall_assessment") or {}).get("label", effective_verif.get("verification_status", "N/A"))
        s_gen, s_ev, s_risk, s_unc = st.columns(4)
        with s_gen:
            st.caption("**1. Generated Answer**")
            st.write(f"`{gen.get('model_used', 'N/A')}`")
        with s_ev:
            st.caption("**2. Evidence Verification (Layer A)**")
            st.write(f"`{ov_lbl}` ({ret_blk.get('method', 'N/A')}: {ret_blk.get('classification', 'N/A')})")
        with s_risk:
            st.caption("**3. Hallucination Risk (Layer B/C)**")
            heur_s = ans_risk.get("heuristic_risk_score")
            ml_s = ans_risk.get("ml_raw_risk_score")
            cal_s = ans_risk.get("calibrated_hallucination_probability")
            risk_parts = [f"Heur={heur_s:.2f}" if isinstance(heur_s, (int, float)) else "Heur=N/A"]
            if isinstance(ml_s, (int, float)):
                risk_parts.append(f"ML={ml_s:.2f}")
            if isinstance(cal_s, (int, float)):
                risk_parts.append(f"Prob={cal_s:.2f}")
            st.write(f"`{ans_risk.get('risk_category', 'N/A')}` ({', '.join(risk_parts)})")
        with s_unc:
            st.caption("**4. Model Uncertainty (Surrogate)**")
            if int_sig.get("status") == "success":
                ppl_v = ((int_sig.get("signals") or {}).get("perplexity") or {}).get("sequence_perplexity")
                st.write(f"PPL=`{ppl_v:.2f}`" if isinstance(ppl_v, (int, float)) else f"`{int_sig.get('model', 'surrogate')}`")
            else:
                st.write(f"`{int_sig.get('status', 'disabled')}` (non-authoritative)")

        # Toolbar: Copy Response + Deep Inspection shortcuts
        act1, act2, act3, act4 = st.columns(4)
        with act1:
            copy_flag = f"show_copy_{msg_key}"
            if st.button("📋 Copy Answer", key=f"btn_copy_{msg_key}", use_container_width=True):
                st.session_state[copy_flag] = not st.session_state.get(copy_flag, False)
        with act2:
            if st.button("🛡️ Claim Analysis", key=f"btn_claims_{msg_key}", use_container_width=True):
                st.session_state.last_result = meta
                st.session_state.current_page = "claim_analysis"
                st.rerun()
        with act3:
            if st.button("⚠️ Risk Assessment", key=f"btn_risk_{msg_key}", use_container_width=True):
                st.session_state.last_result = meta
                st.session_state.current_page = "risk_assessment"
                st.rerun()
        with act4:
            if st.button("🧠 Internal Signals", key=f"btn_int_{msg_key}", use_container_width=True):
                st.session_state.last_result = meta
                st.session_state.current_page = "internal_signals"
                st.rerun()

        if st.session_state.get(f"show_copy_{msg_key}"):
            st.code(content, language=None)

        # Inline expandable Claim Verification
        initial_verdicts = initial_verif.get("verdicts", [])
        final_verdicts = final_verif.get("verdicts", []) if final_verif else []
        display_verdicts = final_verdicts if final_verif else initial_verdicts

        with st.expander(f"🛡️ Claim Verification ({len(display_verdicts)} claim(s))", expanded=False):
            if correction and initial_verdicts and final_verif:
                st.caption("Showing post-correction final verification claims below (initial claims are preserved inside Correction).")
            if not display_verdicts:
                st.info("No atomic factual claims were extracted from this response.")
            for idx, v in enumerate(display_verdicts, 1):
                render_claim_card(v, idx)

        if correction:
            render_correction_delta(
                correction=correction,
                final_verification=final_verif,
                initial_summary=initial_verif.get("summary"),
                correction_comparison=comparison,
            )

        evidence_pool = meta.get("evidence_pool") or meta.get("retrieval", {}).get("evidence", [])
        struct_resp = meta.get("structured_response") or {}
        if struct_resp.get("sources"):
            with st.expander(f"📑 Grounded Sources & Status ({struct_resp.get('evidence_status', 'N/A')})", expanded=False):
                st.caption(f"Evidence Status: **{struct_resp.get('evidence_status', 'N/A')}**")
                for src_item in struct_resp["sources"]:
                    sec_part = f" | Section: {src_item['section']}" if src_item.get("section") else ""
                    st.markdown(
                        f"- `{src_item.get('source_name', 'Unknown')}` — Page {src_item.get('page_number', '?')}{sec_part} (`{src_item.get('chunk_id', '?')}`)"
                    )

        if evidence_pool:
            with st.expander(f"📚 Evidence Considered ({len(evidence_pool)} chunk(s))", expanded=False):
                for ev in evidence_pool:
                    src = html.escape(str(ev.get("source_name", "Unknown")))
                    page = html.escape(str(ev.get("page_number", "N/A")))
                    cid = html.escape(str(ev.get("chunk_id", "?")))
                    via = html.escape(str(ev.get("retrieved_via", "initial")))
                    score_val = ev.get("score")
                    score_str = f" • Score: {score_val:.4f}" if isinstance(score_val, (int, float)) else ""
                    st.markdown(clean_html(f"""
                    <div class="evidence-box">
                        <span class="evidence-citation">Source: {src} (Page {page}) • Chunk: {cid} • Via: {via}{score_str}</span>
                        <div>{html.escape(str(ev.get('text', ''))).replace(chr(10), '<br>')}</div>
                    </div>
                    """), unsafe_allow_html=True)

        p_cfg = meta.get("pipeline_config", {})
        if p_cfg:
            st.caption(
                f"Model: `{p_cfg.get('llm_model', 'N/A')}` | Retrieval: `{p_cfg.get('retrieval_method', 'N/A')}` "
                f"(Top-K={p_cfg.get('top_k', 'N/A')}) | Chunking: {p_cfg.get('chunk_size', '?')}/{p_cfg.get('chunk_overlap', '?')}"
            )


def render_ai_chat(store: ConversationStore | None = None) -> None:
    """Render the conversational AI Chat workspace."""
    config = get_config()
    pipeline: RAGPipeline | None = st.session_state.get("pipeline")
    store = store or ConversationStore()
    p = get_theme_palette()

    if st.session_state.get("startup_ingestion_error"):
        st.error(f"Startup document indexing error: {st.session_state['startup_ingestion_error']}")
    for warn in st.session_state.get("startup_ingestion_warnings", []):
        st.warning(warn)

    active_conv_id = st.session_state.get("active_conversation_id")
    if not active_conv_id:
        active_conv_id = store.create_conversation("New Chat")
        st.session_state["active_conversation_id"] = active_conv_id

    conv = store.get_conversation(active_conv_id)
    conv_title = conv["title"] if conv else "New Chat"

    # Header bar
    col_t, col_status = st.columns([3, 1], vertical_alignment="center")
    with col_t:
        st.markdown(
            f'<div style="font-size: 20px; font-weight: 800; color: {p["text_primary"]}; margin-bottom: 6px;">💬 {html.escape(conv_title)}</div>',
            unsafe_allow_html=True,
        )
    with col_status:
        if pipeline and pipeline.is_ready:
            st.markdown(
                f'<div style="text-align: right;"><span class="status-badge status-online">⚡ {len(pipeline.chunks)} Chunks Indexed</span></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div style="text-align: right;"><span style="background: rgba(245, 158, 11, 0.18); color: #F2B94B; padding: 4px 10px; border-radius: 9999px; font-size: 11px; font-weight: 700;">⚠️ No Index</span></div>',
                unsafe_allow_html=True,
            )

    messages = store.get_messages(active_conv_id)

    if not messages:
        st.markdown(clean_html(f"""
        <div style="text-align: center; padding: 34px 18px 14px 18px;">
            <div style="display: inline-flex; align-items: center; justify-content: center; width: 58px; height: 58px; border-radius: 16px; background: linear-gradient(135deg, #E63932, #FF554D); font-size: 26px; color: #FFFFFF; margin-bottom: 14px;">
                ⚡
            </div>
            <div style="font-size: 22px; font-weight: 800; color: {p['text_primary']}; margin-bottom: 6px;">
                Ask anything about your documents.
            </div>
            <div style="font-size: 14px; color: {p['text_secondary']}; max-width: 560px; margin: 0 auto 18px auto; line-height: 1.55;">
                Upload documents, ask questions, and inspect evidence-backed answers, 5-level claim verification, model-internal signals, and calibrated risk estimates.
            </div>
        </div>
        """), unsafe_allow_html=True)

    for idx, msg in enumerate(messages):
        role = msg["role"]
        content = msg["content"]
        if role == "user":
            with st.chat_message("user"):
                st.text(content)
        elif role == "assistant":
            _render_assistant_message(msg, idx)
        elif role == "system":
            if content.startswith("⚠️") or content.startswith("❌"):
                st.warning(sanitize_error_message(content))
            else:
                st.info(content)

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    if "show_chat_attach" not in st.session_state:
        st.session_state["show_chat_attach"] = False
    if "chat_query_buffer" not in st.session_state:
        st.session_state["chat_query_buffer"] = ""

    active_docs = sorted(
        f.name for f in DOCUMENTS_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in config.supported_formats
    ) if DOCUMENTS_DIR.exists() else []

    with st.container():
        st.markdown('<div class="shadcn-prompt-card">', unsafe_allow_html=True)

        if active_docs:
            col_chips, col_del = st.columns([4, 1.2], vertical_alignment="center")
            with col_chips:
                chips = "".join([
                    f'<span class="shadcn-attachment-chip">📄 <span>{html.escape(doc_name)}</span></span>'
                    for doc_name in active_docs[:6]
                ])
                st.markdown(f'<div style="display: flex; flex-wrap: wrap; gap: 8px;">{chips}</div>', unsafe_allow_html=True)
            with col_del:
                if st.button("✕ Clear Docs", help="Delete uploaded documents and reset index", key="btn_clear_uploaded_docs"):
                    if DOCUMENTS_DIR.exists():
                        for f in DOCUMENTS_DIR.iterdir():
                            if f.is_file():
                                f.unlink()
                    RAGPipeline.clear_persisted_index(INDEXES_DIR)
                    store.clear_document_metadata()
                    st.session_state.pipeline = None
                    st.session_state.ingestion_stats = None
                    st.session_state.startup_ingestion_error = None
                    st.rerun()
            st.markdown(f'<div style="height: 6px; border-bottom: 1px solid {p["border"]}; margin-bottom: 10px;"></div>', unsafe_allow_html=True)

        if st.session_state["show_chat_attach"]:
            st.caption("Upload Document(s) to Knowledge Base (.pdf, .docx, .txt, .md, .csv):")
            uploaded = st.file_uploader(
                "Upload and index documents",
                type=["pdf", "txt", "docx", "md", "csv"],
                accept_multiple_files=True,
                key="chat_uploader",
                label_visibility="collapsed",
            )
            if uploaded:
                col_u1, col_u2 = st.columns([3, 1])
                with col_u1:
                    st.caption(f"{len(uploaded)} file(s) selected for ingestion.")
                with col_u2:
                    if st.button("Index Now", type="primary", use_container_width=True):
                        _ingest_from_chat(uploaded, pipeline, active_conv_id, store, config)

        st.markdown('<div class="shadcn-prompt-input">', unsafe_allow_html=True)
        user_text = st.text_area(
            "Query Input",
            value=st.session_state.get("chat_query_buffer", ""),
            placeholder="Ask a question or request fact-checking across documents...",
            height=75,
            label_visibility="collapsed",
            key="chat_input_textarea",
        )
        st.markdown('</div>', unsafe_allow_html=True)

        selected_scope_docs: list[str] = []
        if len(active_docs) >= 2:
            selected_scope_docs = st.multiselect(
                "Scope to PDF(s) (leave empty for Smart Auto-Scope across all PDFs)",
                options=active_docs,
                default=[],
                key="chat_doc_scope_select",
            )

        t_plus, t_model, t_effort, t_method, t_send = st.columns(
            [0.45, 1.35, 1.15, 1.25, 0.55],
            vertical_alignment="center",
        )

        with t_plus:
            st.markdown('<div class="shadcn-plus-btn">', unsafe_allow_html=True)
            if st.button("＋", help="Toggle document upload drawer", key="chat_attach_toggle"):
                st.session_state["show_chat_attach"] = not st.session_state["show_chat_attach"]
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

        with t_model:
            labels = [lbl for lbl, _ in _MODEL_OPTIONS]
            default_cfg_model = st.session_state.get("cfg_llm_model", config.llm.model_name)
            if default_cfg_model in DEPRECATED_GEMINI_MODELS:
                default_cfg_model = config.llm.model_name
                st.session_state["cfg_llm_model"] = default_cfg_model
            default_label = _MODEL_TO_LABEL.get(default_cfg_model, labels[0])
            selected_model_label = st.selectbox(
                "Model",
                labels,
                index=labels.index(default_label),
                label_visibility="collapsed",
                key="chat_model_select",
            )

        with t_effort:
            selected_effort = st.selectbox(
                "Effort",
                ["Effort: Medium", "Effort: High", "Effort: Low"],
                index=0,
                label_visibility="collapsed",
                key="chat_effort_select",
            )

        with t_method:
            ret_opts = ["Dense (FAISS)", "Hybrid (RRF)", "BM25 (Lexical)"]
            cfg_ret = str(st.session_state.get("cfg_retrieval_method", config.retrieval.method)).lower()
            def_ret_idx = 0 if cfg_ret == "dense" else (2 if cfg_ret == "bm25" else 1)
            selected_method = st.selectbox(
                "Method",
                ret_opts,
                index=def_ret_idx,
                label_visibility="collapsed",
                key="chat_method_select",
            )

        with t_send:
            st.markdown('<div class="shadcn-send-btn">', unsafe_allow_html=True)
            send_clicked = st.button("↑", type="primary", help="Execute Grounded Query", key="chat_send_btn")
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    if send_clicked:
        q = user_text.strip()
        if q:
            st.session_state["chat_query_buffer"] = ""
            selected_model_id = _LABEL_TO_MODEL.get(selected_model_label, config.llm.model_name)
            _run_chat_query(
                q, active_conv_id, pipeline, store, config,
                selected_method, selected_effort, selected_model_id,
                source_filter=selected_scope_docs or None,
            )
        else:
            st.warning("Please enter a query to run.")


def _sanitize_upload_filename(raw_name: str) -> str:
    """Validate and sanitize an uploaded filename against path traversal and invalid chars."""
    if not raw_name or "\x00" in raw_name:
        raise ValueError("Invalid filename.")
    if "/" in raw_name or "\\" in raw_name:
        raise ValueError("Filename must not contain directory separators.")
    name = Path(raw_name).name.strip()
    if not name or name in (".", "..") or ".." in name:
        raise ValueError("Invalid filename path.")
    return name


def _ingest_from_chat(files, pipeline, conv_id, store, config):
    """Validate, save, and ingest uploaded files with per-file error reporting."""
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    max_bytes = config.max_file_size_mb * 1024 * 1024
    upload_errors: list[str] = []
    saved_count = 0

    with st.spinner("Validating, parsing, and indexing uploaded documents..."):
        for f in files:
            try:
                safe_name = _sanitize_upload_filename(f.name)
            except ValueError as ve:
                upload_errors.append(f"{f.name}: {ve}")
                continue
            ext = Path(safe_name).suffix.lower()
            raw_bytes = f.getvalue()
            if ext not in config.supported_formats:
                upload_errors.append(f"{safe_name}: unsupported format '{ext}'.")
                continue
            if len(raw_bytes) == 0:
                upload_errors.append(f"{safe_name}: file is empty (0 bytes).")
                continue
            if len(raw_bytes) > max_bytes:
                size_mb = len(raw_bytes) / (1024 * 1024)
                upload_errors.append(
                    f"{safe_name}: size {size_mb:.1f} MB exceeds {config.max_file_size_mb} MB limit."
                )
                continue
            try:
                validate_file_content(raw_bytes, ext, safe_name)
            except ValueError as ve:
                upload_errors.append(str(ve))
                continue
            try:
                dest = DOCUMENTS_DIR / safe_name
                dest.write_bytes(raw_bytes)
                saved_count += 1
            except Exception as e:
                upload_errors.append(f"{safe_name}: write failed ({sanitize_error_message(e)}).")

        if upload_errors:
            for err in upload_errors:
                st.error(sanitize_error_message(err))

        if saved_count == 0 and not [f for f in DOCUMENTS_DIR.iterdir() if f.is_file()]:
            store.add_message(
                conv_id,
                "system",
                "❌ Upload failed: " + " | ".join(upload_errors or ["No valid files uploaded."]),
            )
            return

        cs = int(st.session_state.get("cfg_chunk_size", config.retrieval.chunk_size))
        co = int(st.session_state.get("cfg_chunk_overlap", config.retrieval.chunk_overlap))
        try:
            pipe = RAGPipeline(config=config)
            stats = pipe.ingest_documents(
                DOCUMENTS_DIR,
                chunk_size=cs,
                chunk_overlap=co,
                index_dir=INDEXES_DIR,
                persist_index=True,
            )
        except Exception as e:
            err_msg = f"Ingestion failed: {sanitize_error_message(e)}"
            st.error(err_msg)
            store.add_message(conv_id, "system", f"❌ {err_msg}")
            return

        st.session_state.ingestion_stats = stats
        file_errors = [f"{fe['file']}: {fe['error']}" for fe in stats.get("file_errors", [])]
        all_errors = upload_errors + file_errors

        if stats.get("status") == "error":
            st.session_state.pipeline = None
            err_summary = stats.get("message") or "; ".join(all_errors) or "Document ingestion failed."
            st.error(f"Indexing failed: {err_summary}")
            store.add_message(conv_id, "system", f"❌ Indexing failed: {err_summary}")
            return

        st.session_state.pipeline = pipe
        st.session_state["show_chat_attach"] = False
        loaded_files = stats.get("files_loaded", [])

        if all_errors:
            warn_msg = (
                f"⚠️ Indexed {len(loaded_files)} file(s) ({stats.get('total_chunks', 0)} chunks, "
                f"size={cs}, overlap={co}), with errors: {'; '.join(all_errors)}"
            )
            st.warning(warn_msg)
            store.add_message(conv_id, "system", warn_msg)
        else:
            ok_msg = (
                f"✅ Ingested {len(loaded_files)} document(s): {stats.get('total_chunks', 0)} chunks "
                f"indexed into FAISS & BM25 (chunk_size={cs}, overlap={co})."
            )
            st.success("Documents indexed successfully!")
            store.add_message(conv_id, "system", ok_msg)
        st.rerun()


def _run_chat_query(
    query: str,
    conv_id: str,
    pipeline,
    store,
    config,
    method_label: str,
    effort_label: str,
    selected_model_id: str,
    source_filter: list[str] | None = None,
):
    """Execute pipeline query with selected model/settings and persist results to SQLite."""
    if not pipeline or not pipeline.is_ready:
        st.error("Cannot query: No documents are indexed. Please attach and index a document first.")
        return

    # Sync latest .env / config LLM credentials onto cached session pipeline
    if getattr(pipeline, "config", None) and getattr(pipeline.config, "llm", None):
        pipeline.config.llm.api_key = config.llm.api_key
        pipeline.config.llm.groq_api_key = getattr(config.llm, "groq_api_key", None)

    if "Dense" in method_label:
        retrieval_method = "dense"
        alpha = 1.0
    elif "BM25" in method_label:
        retrieval_method = "bm25"
        alpha = 0.0
    else:
        retrieval_method = "hybrid"
        alpha = float(st.session_state.get("cfg_alpha", config.retrieval.hybrid_alpha))

    base_top_k = int(st.session_state.get("cfg_top_k", config.retrieval.top_k))
    cfg_strategy = st.session_state.get("cfg_strategy", config.correction.strategy)
    if "High" in effort_label:
        top_k = max(base_top_k, 8)
        run_correction = True
        strategy = cfg_strategy
    elif "Low" in effort_label:
        top_k = min(base_top_k, 3)
        run_correction = False
        strategy = "removal"
    else:
        top_k = base_top_k
        run_correction = True
        strategy = cfg_strategy

    temperature = float(st.session_state.get("cfg_temperature", config.llm.temperature))
    max_tokens = int(st.session_state.get("cfg_max_tokens", config.llm.max_tokens))
    allow_fb = bool(st.session_state.get("cfg_allow_nli_fallback", config.verification.allow_nli_fallback))
    ent_thresh = float(st.session_state.get("cfg_entailment_threshold", config.verification.entailment_threshold))
    con_thresh = float(st.session_state.get("cfg_contradiction_threshold", config.verification.contradiction_threshold))

    # Retrieval + Phase 5 & Phase 6 overrides from Model Settings
    rrf_k = int(st.session_state.get("cfg_rrf_k", config.retrieval.rrf_k))
    enable_reranker = bool(st.session_state.get("cfg_enable_reranker", config.retrieval.enable_reranker))
    int_enabled = bool(st.session_state.get("cfg_enable_internal_signals", config.internal_signals.enabled))
    int_model = st.session_state.get("cfg_internal_model", config.internal_signals.model_name)
    int_ppl = bool(st.session_state.get("cfg_enable_perplexity", config.internal_signals.enable_perplexity))
    int_ent = bool(st.session_state.get("cfg_enable_entropy", config.internal_signals.enable_token_entropy))
    int_hs = bool(st.session_state.get("cfg_enable_hidden_states", config.internal_signals.enable_hidden_states))
    int_attn = bool(st.session_state.get("cfg_enable_attention", config.internal_signals.enable_attention_analysis))

    risk_enabled = bool(st.session_state.get("cfg_enable_risk", config.risk.enabled))
    exp_ml_enabled = bool(st.session_state.get("cfg_enable_experimental_ml", config.risk.experimental_ml_enabled))
    risk_model_path = (st.session_state.get("cfg_risk_model_path") or config.risk.model_path) if exp_ml_enabled else None
    risk_cal_path = (st.session_state.get("cfg_risk_calibrator_path") or config.risk.calibrator_path) if exp_ml_enabled else None

    store.add_message(conv_id, "user", query)

    conv = store.get_conversation(conv_id)
    if conv and conv["title"] == "New Chat":
        store.auto_title(conv_id)

    with st.spinner("Retrieving evidence, verifying claims, and running risk assessment..."):
        try:
            result = pipeline.run_query(
                query=query,
                retrieval_method=retrieval_method,
                top_k=top_k,
                alpha=alpha,
                rrf_k=rrf_k,
                enable_reranker=enable_reranker,
                correction_strategy=strategy,
                run_correction=run_correction,
                llm_model=selected_model_id,
                temperature=temperature,
                max_tokens=max_tokens,
                allow_nli_fallback=allow_fb,
                entailment_threshold=ent_thresh,
                contradiction_threshold=con_thresh,
                enable_internal_signals=int_enabled,
                internal_signal_model=int_model,
                enable_perplexity=int_ppl,
                enable_entropy=int_ent,
                enable_hidden_states=int_hs,
                enable_attention=int_attn,
                enable_risk_assessment=risk_enabled,
                enable_experimental_ml=exp_ml_enabled,
                risk_model_path=risk_model_path,
                risk_calibrator_path=risk_cal_path,
                source_filter=source_filter,
            )
            if "error" in result:
                st.error(sanitize_error_message(result["error"]))
                return

            st.session_state.last_result = result
            if "experiment_history" in st.session_state:
                st.session_state.experiment_history.append(result)

            if result.get("correction") and result["correction"].get("corrected_answer"):
                ans = result["correction"]["corrected_answer"].strip()
            else:
                ans = result.get("generation", {}).get("answer", "").strip()

            store.add_message(conv_id, "assistant", ans, metadata=result)
            st.rerun()
        except Exception as e:
            st.error(f"Query execution failed: {sanitize_error_message(e)}")
