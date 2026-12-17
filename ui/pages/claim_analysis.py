"""
Claim Analysis Page (Phase 7) — detailed per-claim inspection interface.

Displays every extracted claim with its ID, character span, claim type, 5-level
operational verdict badge, NLI scores, evidence coverage, supporting/contradicting
passages, factual consistency checks, semantic flags, and exact document citations.
"""

import html
from typing import Any

import streamlit as st  # type: ignore

from config.settings import Verdict
from generation.gemini_client import sanitize_error_message
from ui.conversation_store import ConversationStore
from ui.state import get_active_analysis
from ui.styles import clean_html, get_theme_palette

_VERDICT_BADGE_MAP = {
    Verdict.SUPPORTED: ("verdict-supported", "SUPPORTED"),
    Verdict.CONTRADICTED: ("verdict-contradicted", "CONTRADICTED"),
    Verdict.PARTIALLY_SUPPORTED: ("verdict-partial", "PARTIALLY SUPPORTED"),
    Verdict.INSUFFICIENT: ("verdict-insufficient", "INSUFFICIENT EVIDENCE"),
    Verdict.NOT_VERIFIABLE: ("verdict-not-verifiable", "NOT VERIFIABLE"),
}


def _esc(val: Any) -> str:
    return html.escape(str(val)) if val is not None else ""


def render_claim_analysis(store: ConversationStore | None = None) -> None:
    """Render the dedicated claim-level verification explorer."""
    store = store or ConversationStore()
    p = get_theme_palette()

    st.header("🛡️ Claim-Level Analysis")
    st.caption("Inspect atomic extracted claims, exact answer spans, NLI probabilities, consistency checks, and source passages.")

    active_res, source_label = get_active_analysis(store)
    if not active_res:
        st.info("No verified response selected yet. Run a query in **AI Chat** to inspect claim verification details.")
        return

    st.caption(f"**Analysis Source:** {source_label} | **Query:** `{active_res.get('query', 'N/A')}`")

    verif = active_res.get("final_verification") or active_res.get("verification") or {}
    verdicts = verif.get("verdicts") or []
    summary = verif.get("summary") or {}

    if not verdicts:
        st.warning("No atomic factual claims were extracted for this response.")
        return

    # Summary strip
    s1, s2, s3, s4, s5, s6 = st.columns(6)
    with s1:
        st.metric("Total Claims", summary.get("total_claims", len(verdicts)))
    with s2:
        st.metric("Supported", summary.get("supported", 0))
    with s3:
        st.metric("Contradicted", summary.get("contradicted", 0))
    with s4:
        st.metric("Partial", summary.get("partially_supported", 0))
    with s5:
        st.metric("Insufficient", summary.get("insufficient", 0))
    with s6:
        st.metric("Not Verifiable", summary.get("not_verifiable", 0))

    # Filter bar
    all_labels = [
        Verdict.SUPPORTED,
        Verdict.CONTRADICTED,
        Verdict.PARTIALLY_SUPPORTED,
        Verdict.INSUFFICIENT,
        Verdict.NOT_VERIFIABLE,
    ]
    selected_verdicts = st.multiselect(
        "Filter by Operational Verdict",
        options=all_labels,
        default=all_labels,
        key="claim_analysis_filter",
    )

    filtered = [v for v in verdicts if v.get("verdict") in selected_verdicts]
    st.caption(f"Showing {len(filtered)} of {len(verdicts)} claim(s). Verifier used: `{verif.get('verifier_used', 'unknown')}`")

    for idx, item in enumerate(filtered, 1):
        claim_id = item.get("claim_id", f"claim_{idx:03d}")
        claim_text = item.get("claim_text", "")
        verdict = item.get("verdict", Verdict.INSUFFICIENT)
        unverified = bool(item.get("unverified", False)) or item.get("verification_status") == "error"
        is_fallback = bool(item.get("is_fallback", False))

        badge_cls, badge_text = _VERDICT_BADGE_MAP.get(verdict, ("verdict-insufficient", str(verdict).upper()))
        if unverified:
            badge_cls, badge_text = ("verdict-contradicted", "UNVERIFIED / ERROR")

        span_start = item.get("span_start")
        span_end = item.get("span_end")
        span_str = f"chars {span_start}–{span_end}" if isinstance(span_start, int) and isinstance(span_end, int) else "N/A"
        ctypes = ", ".join(item.get("claim_types") or ["general"])

        nli_scores = item.get("nli_scores") or {}
        if unverified or is_fallback or not nli_scores:
            nli_str = "N/A"
        else:
            nli_str = (
                f"Ent={nli_scores.get('entailment', 0):.3f} | "
                f"Con={nli_scores.get('contradiction', 0):.3f} | "
                f"Neu={nli_scores.get('neutral', 0):.3f}"
            )

        cov_val = item.get("evidence_coverage")
        cov_str = f"{cov_val * 100:.1f}%" if isinstance(cov_val, (int, float)) else "N/A"

        st.markdown(clean_html(f"""
        <div class="claim-card-container">
            <div class="claim-header">
                <div>
                    <span class="claim-id-pill">{_esc(claim_id.upper())}</span>
                    <span style="font-size: 12px; color: {p['text_secondary']}; margin-left: 8px;">Span: <code>{_esc(span_str)}</code></span>
                    <span style="font-size: 12px; color: {p['text_secondary']}; margin-left: 8px;">Type: <code>{_esc(ctypes)}</code></span>
                    <span style="font-size: 12px; color: {p['text_secondary']}; margin-left: 8px;">3-Label: <code>{_esc(item.get('external_status', 'N/A'))} ({_esc(item.get('internal_status', 'N/A'))})</code></span>
                </div>
                <span class="verdict-badge {badge_cls}">{_esc(badge_text)}</span>
            </div>
            <div class="claim-text">"{_esc(claim_text)}"</div>
            <div style="font-size: 12px; color: {p['text_secondary']}; display: flex; flex-wrap: wrap; gap: 16px;">
                <span><b>NLI Confidence:</b> {_esc(nli_str)}</span>
                <span><b>Evidence Coverage:</b> {_esc(cov_str)}</span>
                <span><b>Supporting:</b> {len(item.get('supporting_evidence') or [])} | <b>Contradicting:</b> {len(item.get('contradicting_evidence') or [])}</span>
            </div>
        </div>
        """), unsafe_allow_html=True)

        with st.expander(f"Inspect Evidence & Consistency Checks — {claim_id.upper()}", expanded=False):
            if unverified and item.get("error"):
                st.error(sanitize_error_message(item["error"]))
            if item.get("explanation"):
                st.caption(f"Explanation: {item['explanation']}")

            sup_list = item.get("supporting_evidence") or []
            con_list = item.get("contradicting_evidence") or []
            all_ev = item.get("evidence") or []

            c_ev1, c_ev2 = st.columns(2)
            with c_ev1:
                st.markdown("**Supporting Passages**")
                if not sup_list:
                    st.caption("None identified above entailment threshold.")
                for ev in sup_list:
                    st.markdown(clean_html(f"""
                    <div class="evidence-box">
                        <span class="evidence-citation">{_esc(ev.get('source_name', 'Unknown'))} • Page {_esc(ev.get('page_number', 'N/A'))} • Chunk {_esc(ev.get('chunk_id', '?'))}</span>
                        <div>{_esc(ev.get('text', '')).replace(chr(10), '<br>')}</div>
                    </div>
                    """), unsafe_allow_html=True)

            with c_ev2:
                st.markdown("**Contradicting Passages**")
                if not con_list:
                    st.caption("None identified above contradiction threshold.")
                for ev in con_list:
                    st.markdown(clean_html(f"""
                    <div class="evidence-box">
                        <span class="evidence-citation">{_esc(ev.get('source_name', 'Unknown'))} • Page {_esc(ev.get('page_number', 'N/A'))} • Chunk {_esc(ev.get('chunk_id', '?'))}</span>
                        <div>{_esc(ev.get('text', '')).replace(chr(10), '<br>')}</div>
                    </div>
                    """), unsafe_allow_html=True)

            if all_ev and not sup_list and not con_list:
                st.markdown("**Retrieved Neutral / Candidate Passages Considered**")
                for ev in all_ev[:5]:
                    st.markdown(clean_html(f"""
                    <div class="evidence-box">
                        <span class="evidence-citation">{_esc(ev.get('source_name', 'Unknown'))} • Page {_esc(ev.get('page_number', 'N/A'))} • Chunk {_esc(ev.get('chunk_id', '?'))}</span>
                        <div>{_esc(ev.get('text', '')).replace(chr(10), '<br>')}</div>
                    </div>
                    """), unsafe_allow_html=True)

            # Consistency sub-checks
            num_c = item.get("numerical_checks") or []
            ent_c = item.get("entity_checks") or []
            sem_c = item.get("semantic_consistency_flags") or []
            cc1, cc2, cc3 = st.columns(3)
            with cc1:
                st.markdown("**Numerical / Date / Unit Checks**")
                st.json(num_c if num_c else [{"status": "none_extracted"}])
            with cc2:
                st.markdown("**Entity Checks**")
                st.json(ent_c if ent_c else [{"status": "none_extracted"}])
            with cc3:
                st.markdown("**Semantic Consistency**")
                st.json(sem_c if sem_c else [{"status": "no_conflicts_detected"}])
