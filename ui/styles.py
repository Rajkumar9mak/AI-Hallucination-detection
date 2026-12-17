"""
Design system and dual-theme CSS styling for ClaimGuard AI (Phase 7).

Supports Dark Mode (OLED Charcoal & Crimson, preserving the established visual
identity) and clean Light Mode for research workflows, with consistent semantic
tokens across cards, charts, inputs, 5-level operational verdict badges, and
Phase 6 risk badges.
"""

import base64
from pathlib import Path
from typing import Optional

import streamlit as st  # type: ignore

ASSETS_DIR = Path(__file__).parent / "assets"
BG_IMAGE_PATH = ASSETS_DIR / "background.png"

_PALETTES: dict[str, dict[str, str]] = {
    "dark": {
        "bg_main": "#080808",
        "bg_sidebar": "#0C0C0E",
        "bg_card": "#111114",
        "bg_secondary": "#171215",
        "bg_elevated": "#1C1719",
        "text_primary": "#FFFFFF",
        "text_secondary": "#A1A1AA",
        "text_muted": "#D4D4D8",
        "border": "#303035",
        "border_hover": "#4A4A52",
        "accent": "#E63932",
        "accent_bright": "#FF554D",
        "success": "#55C991",
        "warning": "#F2B94B",
        "error": "#F16B6B",
        "info": "#60A5FA",
        "shadow": "rgba(0, 0, 0, 0.45)",
    },
    "light": {
        "bg_main": "#F8FAFC",
        "bg_sidebar": "#F1F5F9",
        "bg_card": "#FFFFFF",
        "bg_secondary": "#F8FAFC",
        "bg_elevated": "#F1F5F9",
        "text_primary": "#0F172A",
        "text_secondary": "#475569",
        "text_muted": "#334155",
        "border": "#CBD5E1",
        "border_hover": "#94A3B8",
        "accent": "#DC2626",
        "accent_bright": "#EF4444",
        "success": "#15803D",
        "warning": "#B45309",
        "error": "#B91C1C",
        "info": "#1D4ED8",
        "shadow": "rgba(15, 23, 42, 0.08)",
    },
}


def get_theme_palette(theme: Optional[str] = None) -> dict[str, str]:
    """Return semantic color tokens for the active UI theme ('dark' or 'light')."""
    active = (theme or st.session_state.get("ui_theme", "dark")).lower()
    return _PALETTES["light"] if active == "light" else _PALETTES["dark"]


def _get_bg_base64() -> str:
    """Read background image if available."""
    if BG_IMAGE_PATH.exists():
        try:
            return base64.b64encode(BG_IMAGE_PATH.read_bytes()).decode()
        except Exception:
            return ""
    return ""


def apply_styles(theme: Optional[str] = None):
    """Apply responsive dark or light theme CSS across Streamlit containers."""
    active = (theme or st.session_state.get("ui_theme", "dark")).lower()
    p = get_theme_palette(active)

    bg_css = ""
    if active == "dark":
        bg_b64 = _get_bg_base64()
        if bg_b64:
            bg_css = f"""
            [data-testid="stAppViewContainer"] {{
                background: linear-gradient(135deg, rgba(8, 8, 8, 0.72) 0%, rgba(12, 12, 15, 0.90) 100%),
                            url("data:image/png;base64,{bg_b64}") no-repeat center center fixed !important;
                background-size: cover !important;
            }}
            """
        else:
            bg_css = f"""
            [data-testid="stAppViewContainer"] {{
                background-color: {p['bg_main']} !important;
            }}
            """
    else:
        bg_css = f"""
        [data-testid="stAppViewContainer"] {{
            background-color: {p['bg_main']} !important;
        }}
        """

    title_grad = (
        "linear-gradient(90deg, #FFFFFF 0%, #FFB4B4 50%, #FF554D 100%)"
        if active == "dark"
        else "linear-gradient(90deg, #0F172A 0%, #B91C1C 65%, #DC2626 100%)"
    )

    css = f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: {p['text_primary']} !important;
        }}

        [data-testid="stApp"] {{
            background-color: {p['bg_main']} !important;
            color: {p['text_primary']} !important;
        }}

        code, pre, .mono {{
            font-family: 'JetBrains Mono', monospace !important;
        }}

        {bg_css}

        [data-testid="stHeader"] {{
            background: transparent !important;
        }}

        [data-testid="stSidebar"] {{
            background: {p['bg_sidebar']} !important;
            border-right: 1px solid {p['border']} !important;
        }}

        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{
            color: {p['text_secondary']} !important;
        }}

        .main .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1320px;
        }}

        /* Hero & Section Containers */
        .brand-hero, .cg-card {{
            background: {p['bg_card']} !important;
            border: 1px solid {p['border']} !important;
            border-radius: 16px !important;
            padding: 22px 24px !important;
            margin-bottom: 18px !important;
            box-shadow: 0 6px 20px {p['shadow']} !important;
            transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
        }}

        .brand-hero:hover {{
            border-color: {p['accent']} !important;
        }}

        .brand-title {{
            font-size: 28px;
            font-weight: 800;
            background: {title_grad} !important;
            -webkit-background-clip: text !important;
            -webkit-text-fill-color: transparent !important;
            margin-bottom: 6px;
            letter-spacing: -0.02em;
        }}

        .brand-subtitle {{
            font-size: 14.5px;
            color: {p['text_secondary']} !important;
            line-height: 1.55;
        }}

        /* Status Badges */
        .status-badge {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 12px;
            border-radius: 9999px;
            font-size: 11.5px;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }}

        .status-online {{
            background-color: rgba(85, 201, 145, 0.14) !important;
            color: {p['success']} !important;
            border: 1px solid rgba(85, 201, 145, 0.38) !important;
        }}

        .pulse-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: {p['success']};
            box-shadow: 0 0 0 0 rgba(85, 201, 145, 0.7);
            animation: pulse 1.8s infinite cubic-bezier(0.66, 0, 0, 1);
        }}

        @keyframes pulse {{
            to {{ box-shadow: 0 0 0 8px rgba(85, 201, 145, 0); }}
        }}

        /* Metric Cards */
        .metric-card,
        div[data-testid="stMetric"] {{
            background: {p['bg_card']} !important;
            border: 1px solid {p['border']} !important;
            border-radius: 16px !important;
            padding: 16px 18px !important;
            box-shadow: 0 4px 16px {p['shadow']} !important;
            transition: transform 0.18s ease, border-color 0.18s ease !important;
        }}

        .metric-card:hover,
        div[data-testid="stMetric"]:hover {{
            transform: translateY(-2px) !important;
            border-color: {p['accent']} !important;
        }}

        .metric-label,
        div[data-testid="stMetricLabel"] p {{
            font-size: 11.5px !important;
            font-weight: 700 !important;
            text-transform: uppercase !important;
            color: {p['text_secondary']} !important;
            letter-spacing: 0.05em !important;
            margin-bottom: 4px !important;
        }}

        .metric-value,
        div[data-testid="stMetricValue"] div {{
            font-size: 24px !important;
            font-weight: 800 !important;
            color: {p['text_primary']} !important;
            line-height: 1.15 !important;
        }}

        .metric-sub {{
            font-size: 12px !important;
            font-weight: 500 !important;
            color: {p['text_secondary']} !important;
            margin-top: 4px !important;
        }}

        /* Workflow & Quick Action Cards */
        .workflow-card {{
            background: {p['bg_secondary']} !important;
            border-radius: 14px !important;
            padding: 14px 12px !important;
            text-align: center !important;
        }}

        .quick-action-card {{
            background: {p['bg_card']} !important;
            border: 1px solid {p['border']} !important;
            border-radius: 16px !important;
            padding: 18px !important;
            height: 100% !important;
            transition: transform 0.18s ease, border-color 0.18s ease !important;
        }}

        .quick-action-card:hover {{
            transform: translateY(-2px) !important;
            border-color: {p['accent']} !important;
        }}

        /* Verdict & Risk Badges */
        .verdict-badge {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 12px;
            border-radius: 8px;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 0.02em;
        }}

        .verdict-supported {{
            background-color: rgba(85, 201, 145, 0.14) !important;
            color: {p['success']} !important;
            border: 1px solid rgba(85, 201, 145, 0.40) !important;
        }}

        .verdict-contradicted {{
            background-color: rgba(230, 57, 50, 0.14) !important;
            color: {p['error']} !important;
            border: 1px solid rgba(230, 57, 50, 0.45) !important;
        }}

        .verdict-insufficient {{
            background-color: rgba(242, 185, 75, 0.14) !important;
            color: {p['warning']} !important;
            border: 1px solid rgba(242, 185, 75, 0.40) !important;
        }}

        .verdict-partial {{
            background-color: rgba(59, 130, 246, 0.14) !important;
            color: {p['info']} !important;
            border: 1px solid rgba(59, 130, 246, 0.40) !important;
        }}

        .verdict-not-verifiable {{
            background-color: rgba(148, 163, 184, 0.16) !important;
            color: {p['text_secondary']} !important;
            border: 1px solid rgba(148, 163, 184, 0.40) !important;
        }}

        /* Claim & Evidence Containers */
        .claim-card-container {{
            background: {p['bg_card']} !important;
            border: 1px solid {p['border']} !important;
            border-radius: 14px !important;
            padding: 16px 18px !important;
            margin-bottom: 10px !important;
        }}

        .claim-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 8px;
        }}

        .claim-id-pill {{
            background: {p['bg_elevated']} !important;
            color: {p['text_primary']} !important;
            border: 1px solid {p['border']} !important;
            font-size: 11px;
            font-weight: 700;
            padding: 3px 10px;
            border-radius: 6px;
            letter-spacing: 0.05em;
        }}

        .claim-text {{
            font-size: 14.5px;
            font-weight: 600;
            color: {p['text_primary']} !important;
            line-height: 1.5;
            margin-bottom: 8px;
        }}

        .evidence-box {{
            background-color: {p['bg_secondary']} !important;
            border: 1px solid {p['border']} !important;
            border-left: 3px solid {p['accent']} !important;
            border-radius: 0 10px 10px 0 !important;
            padding: 12px 14px !important;
            margin-top: 8px !important;
            font-size: 13px !important;
            color: {p['text_primary']} !important;
            line-height: 1.5 !important;
        }}

        .evidence-citation {{
            display: inline-block;
            font-size: 11.5px;
            font-weight: 600;
            color: {p['accent_bright']} !important;
            background: rgba(230, 57, 50, 0.14) !important;
            border: 1px solid rgba(230, 57, 50, 0.30) !important;
            padding: 2px 8px;
            border-radius: 4px;
            margin-bottom: 6px;
        }}

        /* Notice Banner (Internal Signals Limitation) */
        .cg-notice-banner {{
            background: rgba(242, 185, 75, 0.10) !important;
            border: 1px solid rgba(242, 185, 75, 0.42) !important;
            border-left: 4px solid {p['warning']} !important;
            border-radius: 10px !important;
            padding: 12px 16px !important;
            color: {p['text_primary']} !important;
            font-size: 13px !important;
            margin-bottom: 16px !important;
        }}

        /* Streamlit Native Elements */
        [data-testid="stChatMessage"] {{
            background: {p['bg_card']} !important;
            border: 1px solid {p['border']} !important;
            border-radius: 16px !important;
            padding: 16px 20px !important;
            margin-bottom: 12px !important;
            color: {p['text_primary']} !important;
        }}

        [data-testid="stExpander"], details {{
            background: {p['bg_card']} !important;
            border: 1px solid {p['border']} !important;
            border-radius: 14px !important;
            overflow: hidden !important;
            margin-bottom: 10px !important;
        }}

        summary[data-testid="stExpanderSummary"], summary {{
            background: {p['bg_card']} !important;
            color: {p['text_primary']} !important;
            padding: 12px 16px !important;
        }}

        [data-testid="stExpanderDetails"] {{
            background: {p['bg_secondary']} !important;
            border-top: 1px solid {p['border']} !important;
            padding: 14px 16px !important;
            color: {p['text_muted']} !important;
        }}

        [data-testid="stTabs"] [data-baseweb="tab-list"] {{
            background: transparent !important;
            border-bottom: 1px solid {p['border']} !important;
        }}

        [data-testid="stTabs"] [data-baseweb="tab"] {{
            background: transparent !important;
            color: {p['text_secondary']} !important;
            font-weight: 600 !important;
        }}

        [data-testid="stTabs"] [aria-selected="true"] {{
            color: {p['accent_bright']} !important;
            border-bottom: 2px solid {p['accent']} !important;
        }}

        [data-testid="stDataFrame"],
        [data-testid="stTable"],
        div[data-testid="stDataEditor"] {{
            background: {p['bg_card']} !important;
            border: 1px solid {p['border']} !important;
            border-radius: 12px !important;
        }}

        [data-testid="stFileUploader"] {{
            background: {p['bg_card']} !important;
            border: 1px solid {p['border']} !important;
            border-radius: 14px !important;
            padding: 12px 16px !important;
        }}

        [data-testid="stFileUploaderDropzone"] {{
            background: {p['bg_secondary']} !important;
            border: 1px dashed {p['border']} !important;
            border-radius: 10px !important;
        }}

        [data-testid="stPopoverBody"],
        div[data-baseweb="popover"],
        div[data-baseweb="menu"] {{
            background: {p['bg_card']} !important;
            border: 1px solid {p['border']} !important;
            border-radius: 12px !important;
            color: {p['text_primary']} !important;
        }}

        div[data-baseweb="input"],
        div[data-baseweb="textarea"],
        div[data-baseweb="base-input"],
        div[data-baseweb="select"] > div {{
            background: {p['bg_card']} !important;
            border: 1px solid {p['border']} !important;
            border-radius: 10px !important;
            color: {p['text_primary']} !important;
        }}

        div[data-baseweb="input"] input,
        div[data-baseweb="textarea"] textarea {{
            background: transparent !important;
            color: {p['text_primary']} !important;
        }}

        div.stButton > button,
        div.stDownloadButton > button,
        div.stFormSubmitButton > button,
        button[data-testid="baseButton-secondary"] {{
            border-radius: 10px !important;
            font-size: 13.5px !important;
            font-weight: 500 !important;
            min-height: 38px !important;
            background: transparent !important;
            color: {p['text_primary']} !important;
            border: 1px solid {p['border']} !important;
            transition: all 0.15s ease !important;
        }}

        div.stButton > button:hover,
        div.stDownloadButton > button:hover,
        button[data-testid="baseButton-secondary"]:hover {{
            background: rgba(230, 57, 50, 0.08) !important;
            border-color: {p['accent']} !important;
            color: {p['text_primary']} !important;
        }}

        div.stButton > button[kind="primary"],
        button[data-testid="baseButton-primary"] {{
            border-radius: 10px !important;
            font-size: 13.5px !important;
            font-weight: 600 !important;
            min-height: 38px !important;
            background: rgba(230, 57, 50, 0.16) !important;
            color: {p['text_primary']} !important;
            border: 1.5px solid {p['accent']} !important;
        }}

        div.stButton > button[kind="primary"]:hover,
        button[data-testid="baseButton-primary"]:hover {{
            background: {p['accent']} !important;
            color: #FFFFFF !important;
            border-color: {p['accent_bright']} !important;
        }}

        .shadcn-prompt-card {{
            background: {p['bg_card']} !important;
            border: 1px solid {p['border']} !important;
            border-radius: 16px !important;
            padding: 16px 18px 12px 18px !important;
            box-shadow: 0 8px 24px {p['shadow']} !important;
            margin-bottom: 18px !important;
        }}

        .shadcn-attachment-chip {{
            display: inline-flex !important;
            align-items: center !important;
            gap: 6px !important;
            background: {p['bg_secondary']} !important;
            border: 1px solid {p['border']} !important;
            border-radius: 8px !important;
            padding: 4px 10px !important;
            font-size: 12px !important;
            font-weight: 500 !important;
            color: {p['text_primary']} !important;
        }}

        div[data-testid="stTextArea"].shadcn-prompt-input textarea {{
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            color: {p['text_primary']} !important;
        }}

        div.shadcn-send-btn > div.stButton > button {{
            width: 38px !important;
            height: 38px !important;
            min-height: 38px !important;
            border-radius: 9999px !important;
            padding: 0 !important;
            background: {p['accent']} !important;
            border: 1px solid {p['accent_bright']} !important;
            color: #FFFFFF !important;
            font-weight: 700 !important;
        }}

        div.shadcn-plus-btn > div.stButton > button {{
            width: 36px !important;
            height: 36px !important;
            min-height: 36px !important;
            border-radius: 9999px !important;
            padding: 0 !important;
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def clean_html(raw_html: str) -> str:
    """
    Strip per-line leading indentation from HTML fragments so CommonMark /
    Streamlit Markdown never converts indented HTML tags into <pre><code> blocks.
    """
    return "\n".join(ln.strip() for ln in (raw_html or "").splitlines() if ln.strip())
