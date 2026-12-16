"""
ClaimGuard AI — Multi-Signal AI Hallucination Detection Research Platform (Phase 7).

Nine-page research interface integrating:
  1. Overview
  2. AI Chat
  3. Claim Analysis
  4. Evidence Explorer
  5. Internal Signals
  6. Risk Assessment
  7. Research Dashboard
  8. Document Management
  9. Model Settings
"""

import streamlit as st  # type: ignore

from ui.conversation_store import ConversationStore
from ui.navigation import render_sidebar
from ui.state import (
    get_active_analysis,
    get_shared_retriever_config_note,
    get_theme,
    init_session_state,
    sync_pipeline_with_documents,
)
from ui.styles import apply_styles

st.set_page_config(
    page_title="ClaimGuard AI | Research Hallucination Detection Platform",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    """Application entrypoint and 9-page router."""
    init_session_state()
    apply_styles(get_theme())
    _ = get_shared_retriever_config_note()

    store = ConversationStore()
    sync_pipeline_with_documents(force_reindex=False)

    render_sidebar(store)

    if st.session_state.get("show_share_modal"):
        from ui.sharing import render_share_panel
        with st.expander("📤 Research Report Export (JSON / CSV / PDF / Markdown)", expanded=True):
            active_id = st.session_state.get("active_conversation_id")
            conv = store.get_conversation(active_id) if active_id else None
            title = conv["title"] if conv else "ClaimGuard_Analysis"
            msgs = store.get_messages(active_id) if active_id else []
            active_res, _ = get_active_analysis(store)
            render_share_panel(title, msgs, active_analysis=active_res)
            if st.button("Close Export Panel", key="close_share_btn"):
                st.session_state.show_share_modal = False
                st.rerun()

    page = st.session_state.get("current_page", "overview")
    if page in ("overview", "mission_control"):
        from ui.pages.overview import render_overview
        render_overview(store)
    elif page == "chat":
        from ui.pages.ai_chat import render_ai_chat
        render_ai_chat(store)
    elif page == "claim_analysis":
        from ui.pages.claim_analysis import render_claim_analysis
        render_claim_analysis(store)
    elif page == "evidence_explorer":
        from ui.pages.evidence_explorer import render_evidence_explorer
        render_evidence_explorer(store)
    elif page == "internal_signals":
        from ui.pages.internal_signals import render_internal_signals
        render_internal_signals(store)
    elif page == "risk_assessment":
        from ui.pages.risk_assessment import render_risk_assessment
        render_risk_assessment(store)
    elif page == "research_dashboard":
        from ui.pages.research_dashboard import render_research_dashboard
        render_research_dashboard()
    elif page == "document_management":
        from ui.pages.document_management import render_document_management
        render_document_management()
    elif page == "model_settings":
        from ui.pages.model_settings import render_model_settings
        render_model_settings()
    else:
        from ui.pages.overview import render_overview
        render_overview(store)


if __name__ == "__main__":
    main()
