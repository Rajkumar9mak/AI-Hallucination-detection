"""
Overview Dashboard for ClaimGuard AI (Phase 7).

Displays strictly real computed statistics from SQLite conversation history and
indexed corpora, clean empty states when no history exists, recent analysis
activity, and quick navigation actions.
"""

import html
import pandas as pd
import streamlit as st  # type: ignore

from config.settings import DOCUMENTS_DIR
from ui.conversation_store import ConversationStore
from ui.styles import clean_html, get_theme_palette


def render_overview(store: ConversationStore | None = None) -> None:
    """Render the Overview landing dashboard."""
    store = store or ConversationStore()
    pipeline = st.session_state.get("pipeline")
    p = get_theme_palette()

    if st.session_state.get("startup_ingestion_error"):
        st.error(f"Startup document indexing error: {st.session_state['startup_ingestion_error']}")
    for warn in st.session_state.get("startup_ingestion_warnings", []):
        st.warning(warn)

    # Header / Hero
    status_label = "PIPELINE READY" if (pipeline and pipeline.is_ready) else "AWAITING DOCUMENTS"
    chunks_count = len(pipeline.chunks) if (pipeline and pipeline.is_ready) else 0
    doc_files = (
        [f for f in DOCUMENTS_DIR.iterdir() if f.is_file()]
        if DOCUMENTS_DIR.exists()
        else []
    )

    st.markdown(clean_html(f"""
    <div class="brand-hero">
        <div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 8px;">
            <span class="status-badge status-online"><span class="pulse-dot"></span> {status_label}</span>
            <span style="font-size: 11px; font-weight: 700; color: {p['accent_bright']}; background: rgba(230, 57, 50, 0.14); border: 1px solid rgba(230, 57, 50, 0.35); padding: 3px 10px; border-radius: 6px;">
                PHASES 1–9 PRODUCTION & RESEARCH PLATFORM
            </span>
        </div>
        <div class="brand-title">ClaimGuard AI — Overview</div>
        <div class="brand-subtitle">
            Evidence-first RAG hallucination detection combining Dense FAISS / Hybrid RRF retrieval, 5-level claim verification,
            optional surrogate uncertainty diagnostics, and strict 4-score separation ({len(doc_files)} document(s), {chunks_count} chunk(s) indexed).
        </div>
    </div>
    """), unsafe_allow_html=True)

    # Real aggregated metrics from SQLite
    stats = store.aggregate_claim_stats()
    total_analyses = stats["total_analyses"]
    total_claims = stats["total_claims_verified"]
    supported = stats["supported"]
    contradicted = stats["contradicted"]
    high_risk = stats["high_risk_claims"]
    avg_cov = stats["avg_evidence_coverage"]
    avg_cov_str = f"{avg_cov * 100:.1f}%" if avg_cov is not None else "N/A"

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        st.metric("Total Analyses", total_analyses)
    with c2:
        st.metric("Claims Analyzed", total_claims)
    with c3:
        st.metric("Supported Claims", supported)
    with c4:
        st.metric("Contradicted Claims", contradicted)
    with c5:
        st.metric("High-Risk Claims", high_risk)
    with c6:
        st.metric("Avg Evidence Coverage", avg_cov_str)

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    # Quick Actions
    st.subheader("Quick Actions")
    qa1, qa2, qa3, qa4 = st.columns(4)
    with qa1:
        if st.button("💬 Start New Analysis", type="primary", use_container_width=True, key="ov_btn_new_chat"):
            new_id = store.create_conversation("New Chat")
            st.session_state.active_conversation_id = new_id
            st.session_state.current_page = "chat"
            st.rerun()
    with qa2:
        if st.button("📁 Upload Documents", use_container_width=True, key="ov_btn_docs"):
            st.session_state.current_page = "document_management"
            st.rerun()
    with qa3:
        if st.button("📊 Open Research Dashboard", use_container_width=True, key="ov_btn_research"):
            st.session_state.current_page = "research_dashboard"
            st.rerun()
    with qa4:
        if st.button("⚙️ Configure Models", use_container_width=True, key="ov_btn_settings"):
            st.session_state.current_page = "model_settings"
            st.rerun()

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

    # Recent Activity (real DB rows only)
    st.subheader("Recent Analysis Activity")
    recent = store.get_recent_analyses(limit=12)
    if not recent:
        st.info(
            "No stored analysis history yet. Upload documents and ask a question in AI Chat "
            "to inspect claim-level verification, internal signals, and risk reports here."
        )
    else:
        rows = []
        for item in recent:
            q = item["query"]
            rows.append({
                "Timestamp": item["created_at"],
                "Query": q[:65] + ("..." if len(q) > 65 else ""),
                "Verification Status": item["verification_status"],
                "Risk Category": item["risk_category"],
                "Document Sources": ", ".join(item["sources"]) if item["sources"] else "None",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    # Five-Level Operational Verdict Legend
    with st.expander("Five-Level Evidence-Based Operational Verdicts", expanded=False):
        st.markdown(clean_html("""
        - <span class="verdict-badge verdict-supported">SUPPORTED</span> Retrieved evidence directly entails the full claim.
        - <span class="verdict-badge verdict-contradicted">CONTRADICTED</span> Retrieved evidence or deterministic factual checks directly conflict with the claim.
        - <span class="verdict-badge verdict-partial">PARTIALLY SUPPORTED</span> Some factual components are supported while others lack support or conflict.
        - <span class="verdict-badge verdict-insufficient">INSUFFICIENT EVIDENCE</span> Available passages neither prove nor refute the claim (**does not mean false**).
        - <span class="verdict-badge verdict-not-verifiable">NOT VERIFIABLE</span> Subjective or non-factual statement unsuitable for factual verification.
        """), unsafe_allow_html=True)
