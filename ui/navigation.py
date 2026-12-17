"""
Reusable sidebar navigation component for ClaimGuard AI (Phase 7).

Provides:
- Branding header & Dark/Light theme toggle
- 9-page research platform navigation
- "+ New Chat" action
- SQLite Conversation History (Today / Yesterday / Previous) with rename/delete
- Export trigger and live index status badge
"""

import streamlit as st  # type: ignore

from ui.conversation_store import ConversationStore
from ui.state import NAV_PAGES
from ui.styles import clean_html, get_theme_palette


def render_sidebar(store: ConversationStore) -> None:
    """Render the collapsible sidebar with navigation, chat history, theme toggle, and status."""
    p = get_theme_palette()
    curr_page = st.session_state.get("current_page", "overview")
    if curr_page == "mission_control":
        curr_page = "overview"

    with st.sidebar:
        # 1. Branding + Theme Toggle
        col_logo, col_theme = st.columns([3.2, 1.0], vertical_alignment="center")
        with col_logo:
            st.markdown(clean_html(f"""
            <div style="padding: 4px 0 8px 0;">
                <div style="display: flex; align-items: center; gap: 10px;">
                    <div style="background: linear-gradient(135deg, #E63932, #FF554D); width: 34px; height: 34px; border-radius: 10px; display: flex; align-items: center; justify-content: center; color: white; font-size: 18px; font-weight: 800;">
                        ⚡
                    </div>
                    <div>
                        <div style="font-size: 17px; font-weight: 800; color: {p['text_primary']}; letter-spacing: -0.02em;">ClaimGuard <span style="color: {p['accent_bright']};">AI</span></div>
                        <div style="font-size: 10px; font-weight: 600; color: {p['text_secondary']}; text-transform: uppercase; letter-spacing: 0.05em;">Research Platform</div>
                    </div>
                </div>
            </div>
            """), unsafe_allow_html=True)
        with col_theme:
            curr_theme = st.session_state.get("ui_theme", "dark")
            theme_icon = "☀️" if curr_theme == "dark" else "🌙"
            if st.button(theme_icon, key="sidebar_theme_toggle", help="Toggle Dark / Light Theme", use_container_width=True):
                st.session_state["ui_theme"] = "light" if curr_theme == "dark" else "dark"
                st.rerun()

        # 2. Primary Action: New Chat
        if st.button("＋ New Chat", use_container_width=True, type="primary", key="nav_new_chat_btn"):
            new_id = store.create_conversation("New Chat")
            st.session_state.active_conversation_id = new_id
            st.session_state.current_page = "chat"
            st.rerun()

        st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)

        # 3. Platform Navigation (9 Pages)
        st.markdown(
            f"<div style='font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: {p['text_secondary']}; margin-bottom: 4px;'>Navigation</div>",
            unsafe_allow_html=True,
        )
        for page_id, icon, label in NAV_PAGES:
            is_selected = curr_page == page_id
            btn_type = "primary" if is_selected else "secondary"
            if st.button(f"{icon} {label}", key=f"nav_btn_{page_id}", use_container_width=True, type=btn_type):
                st.session_state.current_page = page_id
                st.rerun()

        st.markdown("---")

        # 4. Persistent SQLite Conversation History
        st.markdown(
            f"<div style='font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: {p['text_secondary']}; margin-bottom: 4px;'>Conversation History</div>",
            unsafe_allow_html=True,
        )

        groups = store.get_conversations_grouped()
        active_id = st.session_state.get("active_conversation_id")

        for group_name, convs in groups.items():
            if convs:
                st.caption(f"**{group_name}**")
                for c in convs:
                    cid = c["id"]
                    title = c["title"]
                    is_active = (cid == active_id and curr_page == "chat")

                    col_btn, col_act = st.columns([4, 1])
                    with col_btn:
                        prefix = "▸ " if is_active else ""
                        btn_type = "primary" if is_active else "secondary"
                        if st.button(f"{prefix}{title}", key=f"conv_select_{cid}", use_container_width=True, type=btn_type):
                            st.session_state.active_conversation_id = cid
                            st.session_state.current_page = "chat"
                            st.rerun()

                    with col_act:
                        with st.popover("⋯", help="Chat options"):
                            new_name = st.text_input("Rename", value=title, key=f"rename_input_{cid}")
                            if st.button("Save", key=f"save_rename_{cid}"):
                                if new_name.strip():
                                    store.rename_conversation(cid, new_name.strip())
                                    st.rerun()
                            if st.button("Delete", type="primary", key=f"delete_btn_{cid}"):
                                store.delete_conversation(cid)
                                if st.session_state.active_conversation_id == cid:
                                    st.session_state.active_conversation_id = None
                                st.rerun()

        st.markdown("---")

        # 5. Export Trigger & System Index Badge
        if st.button("📤 Export Report", use_container_width=True, key="sidebar_export_btn"):
            st.session_state.show_share_modal = not st.session_state.get("show_share_modal", False)
            st.rerun()

        pipeline = st.session_state.get("pipeline")
        if pipeline is not None and pipeline.is_ready:
            chunks_count = len(pipeline.chunks)
            st.markdown(clean_html(f"""
            <div class="status-badge status-online" style="margin-top: 8px; width: 100%; justify-content: center;">
                <span class="pulse-dot"></span>
                <span>READY ({chunks_count} CHUNKS)</span>
            </div>
            """), unsafe_allow_html=True)
        else:
            st.markdown(clean_html("""
            <div style="display: flex; align-items: center; justify-content: center; gap: 8px; background: rgba(245, 158, 11, 0.15); color: #F2B94B; padding: 6px 12px; border-radius: 8px; font-size: 11px; font-weight: 600; margin-top: 8px;">
                <span>⚠️ INDEX EMPTY</span>
            </div>
            """), unsafe_allow_html=True)
