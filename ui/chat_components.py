"""
Chat message sub-components for ClaimGuard AI.
Renders claim cards, evidence accordions, verification badges, and correction deltas
matching the dark OLED theme (#080808 + #111114 + #303035 + #E63932).
"""

import html
import streamlit as st  # type: ignore
from config.settings import Verdict
from generation.gemini_client import sanitize_error_message


def _esc(val: object) -> str:
    """Safely HTML-escape text for custom dark cards."""
    return html.escape(str(val)) if val is not None else ""


def _html_block(raw_html: str) -> str:
    """Strip per-line indentation so CommonMark never renders HTML tags as <pre><code> blocks."""
    return "\n".join(ln.strip() for ln in raw_html.splitlines() if ln.strip())


def render_verification_summary(
    summary: dict,
    latency_ms: float = 0,
    overall_assessment: dict | None = None,
    verifier_used: str | None = None,
    is_fallback: bool = False,
    errors: list[str] | None = None,
    verification_status: str = "verified",
):
    """Render verification summary bar with explicit aggregation rule, verifier, and error state."""
    total_claims = summary.get("total_claims", 0)
    supported = summary.get("supported", 0)
    contradicted = summary.get("contradicted", 0)
    insufficient = summary.get("insufficient", 0)
    unverified_err = summary.get("unverified_error", 0)
    grounding_rate = summary.get("grounding_rate", 0.0) * 100

    label = overall_assessment.get("label") if overall_assessment else "Verification Summary"
    severity = overall_assessment.get("severity", "neutral") if overall_assessment else "neutral"
    detail = overall_assessment.get("detail", "") if overall_assessment else ""
    rule_doc = overall_assessment.get("aggregation_rule", "") if overall_assessment else ""

    if severity == "success":
        badge_cls = "verdict-badge verdict-supported"
    elif severity == "error":
        badge_cls = "verdict-badge verdict-contradicted"
    else:
        badge_cls = "verdict-badge verdict-insufficient"

    verifier_label = _esc(verifier_used or "Unknown")
    if is_fallback:
        verifier_tag = f'<span style="color: #F2B94B; font-weight: 600;">⚠️ {_esc(verifier_label)} (Heuristic Fallback — Not NLI)</span>'
    elif verification_status == "error":
        verifier_tag = f'<span style="color: #F16B6B; font-weight: 600;">❌ {_esc(verifier_label)} (Verifier Error)</span>'
    else:
        verifier_tag = f'<span style="color: #55C991; font-weight: 600;">🛡️ {_esc(verifier_label)}</span>'

    gr_text = f"{grounding_rate:.0f}%" if total_claims > 0 and verification_status != "error" else "N/A"

    ext_3 = (overall_assessment or {}).get("external_3label_summary") or {}
    ext_3_html = ""
    if ext_3:
        ext_3_html = (
            f'<div style="margin-top: 4px; font-size: 11.5px; color: #D4D4D8;">'
            f'3-Label Classification: <b>{_esc(ext_3.get("overall_label", "N/A"))}</b> '
            f'(Supported: {ext_3.get("supported", 0)} • '
            f'Unsupported: {ext_3.get("unsupported", 0)} '
            f'[Contradicted: {ext_3.get("unsupported_breakdown", {}).get("contradicted", 0)}, '
            f'Not Established: {ext_3.get("unsupported_breakdown", {}).get("not_established", 0)}] • '
            f'Neutral: {ext_3.get("neutral", 0)})</div>'
        )
    unver_html = (
        f'<span style="font-size: 12.5px; color: #F16B6B; font-weight: 600;">⛔ {unverified_err} Error</span>'
        if unverified_err
        else ""
    )

    st.markdown(_html_block(f"""
    <div style="background: #111114; border: 1px solid #303035; border-radius: 14px; padding: 14px 18px; margin: 10px 0 14px 0; box-shadow: 0 4px 16px rgba(0, 0, 0, 0.35);">
        <div style="display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;">
            <div style="display: flex; align-items: center; gap: 12px; flex-wrap: wrap;">
                <span class="{badge_cls}">{_esc(label)}</span>
                <span style="font-size: 12.5px; color: #A1A1AA;">Latency: <b style="color: #FFFFFF;">{latency_ms:.0f}ms</b></span>
                <span style="font-size: 12.5px; color: #A1A1AA;">Claims: <b style="color: #FFFFFF;">{total_claims}</b></span>
                <span style="font-size: 12.5px; color: #55C991; font-weight: 600;">✅ {supported}</span>
                <span style="font-size: 12.5px; color: #F16B6B; font-weight: 600;">❌ {contradicted}</span>
                <span style="font-size: 12.5px; color: #F2B94B; font-weight: 600;">⚠️ {insufficient}</span>
                {unver_html}
            </div>
            <div style="font-size: 12.5px; color: #A1A1AA;">
                Grounding: <b style="color: #FFFFFF;">{gr_text}</b>
            </div>
        </div>
        <div style="margin-top: 8px; font-size: 12.5px; color: #D4D4D8;">{_esc(detail)}</div>
        {ext_3_html}
        <div style="margin-top: 6px; font-size: 11.5px; color: #A1A1AA; display: flex; flex-wrap: wrap; gap: 12px;">
            <span>Verifier: {verifier_tag}</span>
        </div>
    </div>
    """), unsafe_allow_html=True)

    if errors:
        st.error("Verification Error: " + " | ".join(sanitize_error_message(e) for e in errors))
    if rule_doc:
        st.caption(f"Aggregation Rule: {rule_doc}")


def render_claim_card(item: dict, display_num: int):
    """Render a single atomic claim card with span, verifier provenance, error state, and evidence."""
    verdict = item.get("verdict", Verdict.INSUFFICIENT)
    claim_text = item.get("claim_text", "")
    claim_id = item.get("claim_id", f"claim_{display_num:03d}")
    evidence = item.get("evidence", [])
    confidence = item.get("confidence")
    verifier = item.get("verifier", "unknown")
    is_fallback = bool(item.get("is_fallback", False))
    unverified = bool(item.get("unverified", False)) or item.get("verification_status") == "error"
    error_msg = item.get("error")
    span_start = item.get("span_start")
    span_end = item.get("span_end")
    matched_text = item.get("matched_text")

    if unverified:
        badge_html = '<span class="verdict-badge verdict-contradicted">⛔ Unverified (Verifier Error)</span>'
        border_color = "#F16B6B"
    elif verdict == Verdict.SUPPORTED:
        badge_html = '<span class="verdict-badge verdict-supported">✅ Supported</span>'
        border_color = "#55C991"
    elif verdict == Verdict.CONTRADICTED:
        badge_html = '<span class="verdict-badge verdict-contradicted">❌ Contradicted</span>'
        border_color = "#E63932"
    elif verdict == Verdict.PARTIALLY_SUPPORTED:
        badge_html = '<span class="verdict-badge verdict-insufficient" style="border-color: #3B82F6; color: #93C5FD;">🌓 Partially Supported</span>'
        border_color = "#3B82F6"
    elif verdict == Verdict.NOT_VERIFIABLE:
        badge_html = '<span class="verdict-badge verdict-insufficient" style="border-color: #9CA3AF; color: #D1D5DB;">❔ Not Verifiable</span>'
        border_color = "#9CA3AF"
    else:
        badge_html = '<span class="verdict-badge verdict-insufficient">⚠️ Insufficient Evidence</span>'
        border_color = "#F2B94B"

    if unverified or is_fallback or confidence is None:
        conf_str = "Confidence: N/A (not calibrated)"
    else:
        conf_str = f"NLI Score: {confidence * 100:.1f}%"

    span_str = (
        f"Span: chars {span_start}–{span_end}"
        if isinstance(span_start, int) and isinstance(span_end, int)
        else "Span: not mapped"
    )
    verifier_str = f"Verifier: {_esc(verifier)}" + (" [Heuristic Fallback]" if is_fallback else "")

    note_html = ""
    if unverified:
        safe_err = _esc(sanitize_error_message(error_msg or "Verification failed; not marked Supported."))
        note_html = f'<div style="font-size: 12px; color: #F16B6B; margin-top: 6px;">Verifier error: {safe_err}</div>'
    elif verdict == Verdict.INSUFFICIENT:
        note_html = '<div style="font-size: 12px; color: #F2B94B; margin-top: 6px;">Insufficient evidence in retrieved passages — this does not mean the claim is false.</div>'

    span_preview_html = (
        f'<div style="font-size: 11.5px; color: #A1A1AA; margin-top: 4px;">Matched answer slice: <code>{_esc(matched_text)}</code></div>'
        if matched_text and matched_text != claim_text
        else ""
    )

    ext_cls = item.get("external_status")
    int_cls = item.get("internal_status")
    tax_str = (
        f" • 3-Label: {ext_cls} ({int_cls})"
        if ext_cls and int_cls and ext_cls != int_cls
        else (f" • 3-Label: {ext_cls}" if ext_cls else "")
    )
    top_ev_cite = ""
    if evidence:
        ev0 = evidence[0]
        top_ev_cite = (
            f" • Source: {_esc(ev0.get('source_name', 'Unknown'))} "
            f"(p.{_esc(ev0.get('page_number', '?'))}, <code>{_esc(ev0.get('chunk_id', '?'))}</code>)"
        )

    st.markdown(_html_block(f"""
    <div class="claim-card-container" style="border-left: 4px solid {border_color}; margin-bottom: 10px;">
        <div class="claim-header">
            <div>
                <span class="claim-id-pill">{_esc(claim_id.upper())}</span>
                <span style="font-size: 12px; color: #A1A1AA; margin-left: 8px;">{_esc(conf_str)}</span>
                <span style="font-size: 12px; color: #A1A1AA; margin-left: 8px;">• {_esc(span_str)}{_esc(tax_str)}</span>
            </div>
            <div>
                {badge_html}
            </div>
        </div>
        <div class="claim-text">"{_esc(claim_text)}"</div>
        {span_preview_html}
        <div style="font-size: 11.5px; color: #A1A1AA; margin-top: 6px;">{verifier_str}{top_ev_cite}</div>
        {note_html}
    </div>
    """), unsafe_allow_html=True)

    if evidence:
        with st.expander(f"🔍 Evidence Considered for {claim_id.upper()} ({len(evidence)} chunk(s))", expanded=False):
            for ev in evidence:
                src = ev.get("source_name", "Document")
                page = ev.get("page_number", "?")
                cid = ev.get("chunk_id", "?")
                via = ev.get("retrieved_via", "initial")
                nli_label = ev.get("nli_label", "neutral")
                scores = ev.get("nli_scores", {})

                decision_txt = "Fallback Overlap" if is_fallback else f"NLI: {nli_label.upper()}"
                st.markdown(_html_block(f"""
                <div class="evidence-box">
                    <span class="evidence-citation">Source: {_esc(src)} (Page {_esc(page)}) • Chunk: {_esc(cid)} • Via: {_esc(via)} • {_esc(decision_txt)}</span>
                    <div style="font-size: 13px; color: #FFFFFF; line-height: 1.5;">{_esc(ev.get('text', ''))}</div>
                </div>
                """), unsafe_allow_html=True)
                if scores and not is_fallback and not unverified:
                    entail = scores.get("entailment", 0.0) * 100
                    contrad = scores.get("contradiction", 0.0) * 100
                    st.caption(f"NLI raw scores — Entailment: {entail:.1f}% | Contradiction: {contrad:.1f}%")


def render_correction_delta(
    correction: dict,
    final_verification: dict | None = None,
    initial_summary: dict | None = None,
    correction_comparison: dict | None = None,
):
    """Render correction comparison, actions, and honest final verification outcome."""
    if not correction:
        return

    init_gr = (initial_summary.get("grounding_rate", 0.0) if initial_summary else 0.0) * 100
    final_summary = final_verification.get("summary", {}) if final_verification else {}
    final_total = final_summary.get("total_claims", 0)
    final_gr = final_summary.get("grounding_rate", 0.0) * 100 if final_summary else 0.0
    delta_gr = final_gr - init_gr

    outcome = (correction_comparison or {}).get("outcome", "unknown")
    outcome_reason = (correction_comparison or {}).get("outcome_reason", "")

    if outcome == "improved":
        outcome_badge = '<span class="verdict-badge verdict-supported">✅ Verified Improvement</span>'
    elif outcome == "regressed":
        outcome_badge = '<span class="verdict-badge verdict-contradicted">⬇️ Grounding Regressed</span>'
    elif outcome == "verification_error":
        outcome_badge = '<span class="verdict-badge verdict-contradicted">⛔ Verification Incomplete (Error)</span>'
    elif outcome == "abstained":
        outcome_badge = '<span class="verdict-badge verdict-insufficient">⚠️ Abstained (Insufficient Evidence)</span>'
    else:
        outcome_badge = '<span class="verdict-badge verdict-insufficient">➖ Unchanged After Correction</span>'

    ev_used = correction.get("evidence_used") or []
    add_ev = correction.get("additional_evidence") or []

    st.markdown(_html_block(f"""
    <div style="background: #111114; border: 1px solid #303035; border-radius: 14px; padding: 16px 20px; margin: 14px 0; box-shadow: 0 4px 16px rgba(0, 0, 0, 0.35);">
        <div style="display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 8px;">
            <div style="display: flex; align-items: center; gap: 8px;">
                <span style="font-size: 16px;">🔧</span>
                <span style="font-weight: 700; font-size: 14px; color: #FFFFFF;">Correction Attempted: <span style="color: #FF554D;">{_esc(correction.get('strategy', 'hybrid').upper())}</span></span>
            </div>
            {outcome_badge}
        </div>
        <div style="font-size: 12.5px; color: #D4D4D8; margin-bottom: 8px;">{_esc(outcome_reason)}</div>
        <div style="font-size: 12px; color: #A1A1AA; margin-bottom: 10px;">
            Grounding: <b>{init_gr:.0f}%</b> → <b>{f"{final_gr:.0f}%" if final_total > 0 else "N/A (0 factual claims)"}</b>
            ({delta_gr:+.0f}% when factual claims remain) • Evidence pool: <b>{len(ev_used)}</b> chunk(s) ({len(add_ev)} from re-retrieval)
        </div>
    </div>
    """), unsafe_allow_html=True)

    with st.expander("📄 Compare Initial vs Corrected Answer", expanded=False):
        col_orig, col_corr = st.columns(2)
        with col_orig:
            st.markdown("**Initial Answer**")
            st.info(correction.get("original_answer", ""))
        with col_corr:
            st.markdown("**Corrected Answer**")
            st.success(correction.get("corrected_answer", ""))

    actions = correction.get("correction_actions", [])
    if actions:
        with st.expander(f"🛠️ Correction Actions ({len(actions)})", expanded=False):
            for act in actions:
                action_type = act.get("action", "modified")
                verdict = act.get("verdict", "problematic")
                claim = act.get("claim_text", "")
                reason = act.get("reason", "")
                st.markdown(_html_block(f"""
                <div style="background: #171215; border: 1px solid #303035; border-radius: 10px; padding: 12px 16px; margin-bottom: 8px;">
                    <span style="background: rgba(230, 57, 50, 0.15); color: #FFAAA8; border: 1px solid rgba(230, 57, 50, 0.35); font-weight: 700; font-size: 11px; padding: 2px 6px; border-radius: 4px;">{_esc(action_type.upper())}</span>
                    <span style="font-size: 12px; color: #A1A1AA; margin-left: 6px;">Triggered by: <b style="color: #FFFFFF;">{_esc(verdict)}</b></span>
                    <div style="font-size: 13px; font-weight: 600; color: #FFFFFF; margin-top: 6px;">"{_esc(claim)}"</div>
                    <div style="font-size: 12px; color: #A1A1AA; margin-top: 2px;">Reason: {_esc(reason)}</div>
                </div>
                """), unsafe_allow_html=True)

    if final_verification:
        fv_verdicts = final_verification.get("verdicts", [])
        with st.expander(f"🛡️ Final Verification Claims ({len(fv_verdicts)})", expanded=False):
            render_verification_summary(
                summary=final_verification.get("summary", {}),
                latency_ms=final_verification.get("latency_ms", 0),
                overall_assessment=final_verification.get("overall_assessment"),
                verifier_used=final_verification.get("verifier_used"),
                is_fallback=bool(final_verification.get("is_fallback", False)),
                errors=final_verification.get("errors"),
                verification_status=final_verification.get("verification_status", "verified"),
            )
            for idx, fv in enumerate(fv_verdicts, 1):
                render_claim_card(fv, idx)
