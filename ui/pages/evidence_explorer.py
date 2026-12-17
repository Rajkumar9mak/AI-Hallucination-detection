"""
Evidence Explorer Page (Phase 7) — inspects Phase 3 retrieval evidence,
confidence classifications, BM25/FAISS/RRF/Reranker scores, and provides a
standalone retrieval testing interface independent of LLM generation.
"""

import html
from typing import Any

import pandas as pd
import streamlit as st  # type: ignore

from config.settings import get_config
from ui.conversation_store import ConversationStore
from ui.state import get_active_analysis
from ui.styles import clean_html, get_theme_palette

_CONF_STYLE = {
    "RELEVANT": ("verdict-supported", "RELEVANT"),
    "WEAKLY RELEVANT": ("verdict-partial", "WEAKLY RELEVANT"),
    "CONFLICTING": ("verdict-contradicted", "CONFLICTING"),
    "MISSING": ("verdict-insufficient", "MISSING"),
    "FAILED": ("verdict-contradicted", "FAILED"),
}


def _esc(val: Any) -> str:
    return html.escape(str(val)) if val is not None else ""


def _render_retrieval_report_view(ret: dict[str, Any], empty_msg: str) -> None:
    p = get_theme_palette()
    if not ret:
        st.info(empty_msg)
        return

    cls_name = str(ret.get("classification") or "MISSING").upper()
    badge_cls, badge_lbl = _CONF_STYLE.get(cls_name, ("verdict-insufficient", cls_name))

    passages = ret.get("evidence") or ret.get("chunks") or []
    sources = ret.get("source_documents") or sorted({e.get("source_name", "Unknown") for e in passages if isinstance(e, dict)})

    st.markdown(clean_html(f"""
    <div class="cg-card">
        <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;">
            <div>
                <span class="verdict-badge {badge_cls}">Retrieval Confidence: {_esc(badge_lbl)}</span>
                <span style="margin-left: 10px; font-size: 13px; color: {p['text_secondary']};">
                    Method: <code>{_esc(ret.get('method', ret.get('retrieval_method', 'N/A')))}</code> |
                    Passages: <b>{len(passages)}</b> |
                    Documents: <b>{len(sources)}</b>
                </span>
            </div>
        </div>
    </div>
    """), unsafe_allow_html=True)

    for reason in ret.get("confidence_reasons") or []:
        st.caption(f"Confidence assessment note: {reason}")
    for warn in ret.get("missing_evidence_warnings") or []:
        st.warning(warn)
    for conf in ret.get("conflicts_detected") or []:
        st.error(f"Conflicting retrieved passages detected: {conf}")

    if not passages:
        st.warning("No passages were returned for this retrieval query.")
        return

    # Score summary table
    rows = []
    for rank, ev in enumerate(passages, 1):
        bm25_s = ev.get("bm25_score")
        dense_s = ev.get("dense_score")
        rrf_s = ev.get("rrf_score", ev.get("score"))
        rerank_s = ev.get("reranker_score")
        rows.append({
            "Rank": rank,
            "Document": str(ev.get("source_name", "Unknown")),
            "Page": str(ev.get("page_number")) if ev.get("page_number") is not None else "N/A",
            "Section": str(ev.get("section") or "N/A"),
            "Chunk ID": str(ev.get("chunk_id", "?")),
            "BM25 Score": f"{float(bm25_s):.4f}" if isinstance(bm25_s, (int, float)) else "N/A",
            "FAISS / Dense": f"{float(dense_s):.4f}" if isinstance(dense_s, (int, float)) else "N/A",
            "RRF / Combined": f"{float(rrf_s):.4f}" if isinstance(rrf_s, (int, float)) else "N/A",
            "Reranker Score": f"{float(rerank_s):.4f}" if isinstance(rerank_s, (int, float)) else "N/A",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.subheader("Retrieved Passages & Provenance")
    for rank, ev in enumerate(passages, 1):
        src = ev.get("source_name", "Unknown")
        page = ev.get("page_number", "N/A")
        sec = ev.get("section") or "General"
        cid = ev.get("chunk_id", "?")
        via = ev.get("retrieved_via", ret.get("method", "retrieval"))
        st.markdown(clean_html(f"""
        <div class="evidence-box">
            <span class="evidence-citation">#{rank} • {_esc(src)} • Page {_esc(page)} • Section: {_esc(sec)} • Chunk: {_esc(cid)} • Via: {_esc(via)}</span>
            <div>{_esc(ev.get('text', '')).replace(chr(10), '<br>')}</div>
        </div>
        """), unsafe_allow_html=True)


def render_evidence_explorer(store: ConversationStore | None = None) -> None:
    """Render Evidence Explorer with active analysis inspection + standalone search sandbox."""
    store = store or ConversationStore()
    config = get_config()
    pipeline = st.session_state.get("pipeline")

    st.header("🔍 Evidence Explorer")
    st.caption("Inspect retrieved documents, BM25/FAISS/RRF/Reranker scores, passage confidence, and test retrieval independently.")

    tab_active, tab_sandbox = st.tabs([
        "📄 Active Analysis Evidence",
        "🧪 Standalone Retrieval Search",
    ])

    with tab_active:
        active_res, src_label = get_active_analysis(store)
        if not active_res:
            st.info("No analysis result available yet. Run a query in AI Chat or use the Standalone Retrieval Search tab.")
        else:
            st.caption(f"**Source:** {src_label} | **Query:** `{active_res.get('query', 'N/A')}`")
            _render_retrieval_report_view(
                active_res.get("retrieval") or {},
                "No retrieval report stored for the active analysis.",
            )

    with tab_sandbox:
        if not pipeline or not pipeline.is_ready or not getattr(pipeline, "_retriever", None):
            st.warning("No documents are indexed yet. Upload and index documents in **Document Management** first.")
            return

        c_q, c_m, c_k = st.columns([2.4, 1.0, 0.8])
        with c_q:
            sandbox_query = st.text_input("Retrieval Query (no LLM call)", placeholder="Enter search terms or factual query...", key="ev_sandbox_query")
        with c_m:
            method = st.selectbox("Method", ["hybrid", "dense", "bm25"], key="ev_sandbox_method")
        with c_k:
            top_k = st.number_input("Top-K", min_value=1, max_value=20, value=config.retrieval.top_k, key="ev_sandbox_k")

        use_rerank = st.checkbox("Enable Cross-Encoder Reranker (if available locally)", value=False, key="ev_sandbox_rerank")

        if st.button("🔎 Run Retrieval Search", type="primary", key="ev_sandbox_run"):
            if not sandbox_query.strip():
                st.warning("Enter a search query.")
            else:
                with st.spinner("Searching BM25 & FAISS indexes..."):
                    report = pipeline._retriever.retrieve_with_report(
                        query=sandbox_query.strip(),
                        method=method,
                        top_k=top_k,
                        alpha=float(st.session_state.get("cfg_alpha", config.retrieval.hybrid_alpha)),
                        use_reranker=use_rerank,
                    )
                    # Normalize keys from RetrieverManager.retrieve_with_report
                    report["evidence"] = report.get("retrieved_chunks", [])
                    report["method"] = report.get("retrieval_method", method)
                    st.session_state["ev_sandbox_last_report"] = report

        if st.session_state.get("ev_sandbox_last_report"):
            _render_retrieval_report_view(
                st.session_state["ev_sandbox_last_report"],
                "Run a search query above.",
            )
