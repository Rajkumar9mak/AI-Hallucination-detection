"""
Research-grade share and export utilities for ClaimGuard AI (Phase 7).

Supports:
- Structured JSON report (full answer, claims, evidence, internal signals, risk, limitations)
- Claim-level CSV audit export (including 4-score separation fields)
- Multi-page PDF analysis report via PyMuPDF (exact citations only; never fabricated)
- Markdown audit export (backward-compatible)
"""

import csv
import io
import json
from typing import Any, Optional

import streamlit as st  # type: ignore

from generation.gemini_client import sanitize_error_message

_DEFAULT_LIMITATIONS = [
    "Claim verdicts are strictly grounded in retrieved evidence and NLI scores.",
    "Model-internal uncertainty signals (perplexity, entropy, hidden states) do not establish factual incorrectness.",
    "Uncalibrated heuristic or ML scores are operational decision aids, not calibrated probabilities.",
]


def _sanitize_export_obj(obj: Any) -> Any:
    """Recursively redact API keys or credential-like keys before serialization."""
    if isinstance(obj, dict):
        clean: dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if any(s in kl for s in ("api_key", "secret", "password", "token")) and "tokens" not in kl:
                clean[k] = "[REDACTED]" if v else None
            else:
                clean[k] = _sanitize_export_obj(v)
        return clean
    if isinstance(obj, list):
        return [_sanitize_export_obj(x) for x in obj]
    if isinstance(obj, str):
        return sanitize_error_message(obj)
    return obj


def export_conversation_markdown(conv_title: str, messages: list[dict]) -> str:
    """Generate Markdown export of a conversation with verification audit data."""
    lines = [
        "# ClaimGuard AI — Conversation Export",
        f"**Topic:** {conv_title}",
        f"**Date:** {messages[0]['created_at'] if messages else 'N/A'}",
        "",
        "---",
        "",
    ]

    for msg in messages:
        role = msg.get("role", "user").capitalize()
        content = msg.get("content", "")
        lines.append(f"### {role}:")
        lines.append(content)
        lines.append("")

        meta = msg.get("metadata")
        if meta and role == "Assistant":
            eff_verif = meta.get("final_verification") or meta.get("verification", {})
            verif = eff_verif.get("summary", {})
            if verif:
                gr = verif.get("grounding_rate", 0.0) * 100 if verif.get("total_claims", 0) > 0 else 0.0
                lines.append(
                    f"> **Verification ({eff_verif.get('verifier_used', 'unknown')}, "
                    f"status={eff_verif.get('verification_status', 'unknown')}):** "
                    f"{verif.get('total_claims', 0)} claims | "
                    f"Supported: {verif.get('supported', 0)} | "
                    f"Contradicted: {verif.get('contradicted', 0)} | "
                    f"Partial: {verif.get('partially_supported', 0)} | "
                    f"Insufficient: {verif.get('insufficient', 0)} | "
                    f"Not Verifiable: {verif.get('not_verifiable', 0)} | "
                    f"Error: {verif.get('unverified_error', 0)} | "
                    f"Grounding: {gr:.0f}%"
                )
                lines.append("")

            comp = meta.get("correction_comparison")
            if comp:
                lines.append(f"> **Correction Outcome:** `{comp.get('outcome')}` — {comp.get('outcome_reason', '')}")
                lines.append("")

            risk_ans = ((meta.get("risk_assessment") or {}).get("answer_risk") or {})
            if risk_ans:
                lines.append(
                    f"> **Risk Assessment:** Category `{risk_ans.get('risk_category', 'N/A')}` | "
                    f"Heuristic={risk_ans.get('heuristic_risk_score', 'N/A')} | "
                    f"ML Raw={risk_ans.get('ml_raw_risk_score', 'N/A')} | "
                    f"Calibrated Prob={risk_ans.get('calibrated_hallucination_probability', 'N/A')}"
                )
                lines.append("")

            claims = eff_verif.get("verdicts", [])
            if claims:
                lines.append("**Claim Audit Trail:**")
                for c in claims:
                    verdict = c.get("verdict", "")
                    claim_text = c.get("claim_text", "")
                    status_flag = " [UNVERIFIED/ERROR]" if c.get("unverified") else ""
                    lines.append(f"- `[{verdict.upper()}{status_flag}]` ({c.get('verifier', '?')}) {claim_text}")
                lines.append("")

        lines.append("---")
        lines.append("")

    return "\n".join(lines)


def export_claims_csv(messages: list[dict]) -> str:
    """Generate CSV of all verified claims and risk breakdown across the conversation."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Message ID", "Phase", "Claim ID", "Claim Text", "Span Start", "Span End",
        "Verdict", "Unverified Error", "Verifier Used", "Is Fallback", "Confidence",
        "Evidence Count", "Primary Source", "Primary Page",
        "Risk Category", "Heuristic Risk", "ML Raw Score", "Calibrated Probability", "Error"
    ])

    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        meta = msg.get("metadata")
        if not meta:
            continue
        phase = "final" if meta.get("final_verification") else "initial"
        eff_verif = meta.get("final_verification") or meta.get("verification", {})
        verdicts = eff_verif.get("verdicts", [])
        risk_by_cid = {
            cr.get("claim_id"): cr
            for cr in ((meta.get("risk_assessment") or {}).get("claim_reports") or [])
        }
        for c in verdicts:
            evidence = c.get("evidence", [])
            primary_src = evidence[0].get("source_name", "N/A") if evidence else "None"
            primary_page = evidence[0].get("page_number", "N/A") if evidence else "N/A"
            cr = risk_by_cid.get(c.get("claim_id"), {})
            writer.writerow([
                msg.get("id", ""),
                phase,
                c.get("claim_id", ""),
                c.get("claim_text", ""),
                c.get("span_start", ""),
                c.get("span_end", ""),
                c.get("verdict", ""),
                bool(c.get("unverified", False)),
                c.get("verifier", ""),
                bool(c.get("is_fallback", False)),
                f"{c.get('confidence', 0):.3f}" if c.get("confidence") is not None else "N/A",
                len(evidence),
                primary_src,
                primary_page,
                cr.get("risk_category", "N/A"),
                cr.get("heuristic_risk_score", "N/A"),
                cr.get("ml_raw_risk_score", "N/A"),
                cr.get("calibrated_hallucination_probability", "N/A"),
                c.get("error") or "",
            ])

    return output.getvalue()


def export_analysis_json(
    conv_title: str,
    messages: list[dict],
    active_analysis: Optional[dict[str, Any]] = None,
) -> str:
    """Build a complete structured research JSON report from the active analysis or conversation."""
    target = active_analysis
    if target is None:
        for msg in reversed(messages):
            if msg.get("role") == "assistant" and isinstance(msg.get("metadata"), dict):
                target = msg["metadata"]
                break

    if target is None:
        payload = {
            "report_title": conv_title,
            "status": "no_analysis_available",
            "messages": [{"role": m.get("role"), "content": m.get("content"), "created_at": m.get("created_at")} for m in messages],
            "limitations": list(_DEFAULT_LIMITATIONS),
        }
        return json.dumps(payload, indent=2, default=str)

    verif = target.get("final_verification") or target.get("verification") or {}
    verdicts = verif.get("verdicts", [])
    contradicted_claims = [v for v in verdicts if v.get("verdict") == "Contradicted"]
    unsupported_claims = [
        v for v in verdicts if v.get("verdict") in ("Insufficient Evidence", "Not Verifiable", "Partially Supported")
    ]
    payload = _sanitize_export_obj({
        "report_title": conv_title,
        "query": target.get("query"),
        "timestamp": target.get("timestamp"),
        "original_answer": (target.get("generation") or {}).get("answer"),
        "corrected_answer": (target.get("correction") or {}).get("corrected_answer"),
        "extracted_claims": (target.get("claims") or {}).get("claims", []),
        "evidence_references": target.get("evidence_pool") or (target.get("retrieval") or {}).get("evidence", []),
        "verification_verdicts": verdicts,
        "contradicted_claims": contradicted_claims,
        "unsupported_claims": unsupported_claims,
        "verification_summary": verif.get("summary", {}),
        "overall_assessment": verif.get("overall_assessment", {}),
        "internal_signals": target.get("internal_signals"),
        "risk_assessment": target.get("risk_assessment"),
        "architecture_layers": target.get("architecture_layers", {}),
        "pipeline_config": target.get("pipeline_config", {}),
        "limitations": list(_DEFAULT_LIMITATIONS),
    })
    return json.dumps(payload, indent=2, default=str)


def export_analysis_pdf(
    conv_title: str,
    messages: list[dict],
    active_analysis: Optional[dict[str, Any]] = None,
) -> bytes:
    """
    Generate a clean, multi-page PDF research report using PyMuPDF (fitz) containing
    original answer, claim verdicts, exact citations, internal signals, risk scores,
    model metadata, and limitations. Never invents missing values or citations.
    """
    import pymupdf  # type: ignore

    target = active_analysis
    if target is None:
        for msg in reversed(messages):
            if msg.get("role") == "assistant" and isinstance(msg.get("metadata"), dict):
                target = msg["metadata"]
                break

    lines: list[str] = [
        "ClaimGuard AI - Research Analysis Report",
        "=" * 54,
        f"Conversation: {conv_title}",
    ]

    if target is None:
        lines.append("Status: No verified RAG analysis metadata recorded yet.")
        lines.append("")
        for msg in messages:
            lines.append(f"[{msg.get('role', 'user').upper()}] {msg.get('content', '')}")
    else:
        gen = target.get("generation") or {}
        verif = target.get("final_verification") or target.get("verification") or {}
        verdicts = verif.get("verdicts", [])
        int_sig = target.get("internal_signals") or {}
        risk = target.get("risk_assessment") or {}
        p_cfg = target.get("pipeline_config") or {}

        lines.extend([
            f"Timestamp: {target.get('timestamp', 'N/A')}",
            f"Query: {target.get('query', 'N/A')}",
            "",
            "1. ORIGINAL GENERATED ANSWER",
            "-" * 35,
            str(gen.get("answer") or "N/A"),
            "",
        ])

        corr = target.get("correction") or {}
        if corr.get("corrected_answer"):
            lines.extend([
                "CORRECTED ANSWER",
                "-" * 35,
                str(corr.get("corrected_answer")),
                "",
            ])

        lines.extend([
            f"2. CLAIM-LEVEL VERIFICATION ({len(verdicts)} claim(s))",
            "-" * 35,
        ])
        if not verdicts:
            lines.append("No atomic factual claims extracted.")
        for i, v in enumerate(verdicts, 1):
            ev_list = v.get("evidence") or []
            src_info = (
                "; ".join(f"{e.get('source_name', '?')} (p.{e.get('page_number', '?')})" for e in ev_list[:3])
                if ev_list
                else "No retrieved evidence"
            )
            lines.extend([
                f"Claim {i} [{v.get('claim_id', '')}]: {v.get('claim_text', '')}",
                f"  Verdict: {v.get('verdict')} | Verifier: {v.get('verifier', 'N/A')} | Span: {v.get('span_start')}-{v.get('span_end')}",
                f"  Evidence Sources: {src_info}",
            ])
        lines.append("")

        lines.extend([
            "3. MODEL-INTERNAL SIGNALS (EXPERIMENTAL - NOT PROOF OF FALSEHOOD)",
            "-" * 35,
            f"Status: {int_sig.get('status', 'unavailable')} | Model: {int_sig.get('model', 'N/A')} | Device: {int_sig.get('device', 'N/A')}",
        ])
        sigs = int_sig.get("signals") or {}
        ppl = sigs.get("perplexity") or {}
        ent = sigs.get("entropy") or {}
        lines.append(
            f"Perplexity: status={ppl.get('status', 'unavailable')}, seq={ppl.get('sequence_perplexity', 'N/A')}"
        )
        lines.append(
            f"Token Entropy: status={ent.get('status', 'unavailable')}, mean={ent.get('mean_entropy', 'N/A')}, max={ent.get('max_entropy', 'N/A')}"
        )
        lines.append("")

        ans_risk = risk.get("answer_risk") or {}
        lines.extend([
            "4. MULTI-SIGNAL RISK ASSESSMENT (4-SCORE SEPARATION)",
            "-" * 35,
            f"Answer Risk Category: {ans_risk.get('risk_category', 'N/A')}",
            f"Heuristic Risk Score (uncalibrated): {ans_risk.get('heuristic_risk_score', 'N/A')}",
            f"ML Raw Risk Score (uncalibrated): {ans_risk.get('ml_raw_risk_score', 'N/A')}",
            f"Calibrated Hallucination Probability: {ans_risk.get('calibrated_hallucination_probability', 'N/A')} (is_calibrated={ans_risk.get('is_calibrated', False)})",
            "",
            "5. MODEL METADATA",
            "-" * 35,
            f"Generator: {p_cfg.get('llm_model', 'N/A')} | Retrieval: {p_cfg.get('retrieval_method', 'N/A')} (top_k={p_cfg.get('top_k', 'N/A')})",
            f"NLI Verifier: {p_cfg.get('nli_model', 'N/A')} | Chunking: size={p_cfg.get('chunk_size', '?')}, overlap={p_cfg.get('chunk_overlap', '?')}",
            "",
        ])

    lines.append("6. SCIENTIFIC LIMITATIONS")
    lines.append("-" * 35)
    for lim in _DEFAULT_LIMITATIONS:
        lines.append(f"- {lim}")

    doc = pymupdf.open()
    page_w, page_h = 595, 842  # A4 points
    margin = 44
    line_h = 14
    max_chars = 86

    wrapped: list[str] = []
    for raw_line in lines:
        safe_line = sanitize_error_message(raw_line)
        if not safe_line:
            wrapped.append("")
            continue
        cur = safe_line
        while len(cur) > max_chars:
            split_at = cur.rfind(" ", 0, max_chars)
            if split_at <= 0:
                split_at = max_chars
            wrapped.append(cur[:split_at])
            cur = cur[split_at:].lstrip()
        wrapped.append(cur)

    while wrapped and not wrapped[-1].strip():
        wrapped.pop()

    if not wrapped:
        wrapped = ["ClaimGuard AI - No export content available."]

    page = doc.new_page(width=page_w, height=page_h)
    y = margin
    for wline in wrapped:
        if y > page_h - margin and wline.strip():
            page = doc.new_page(width=page_w, height=page_h)
            y = margin
        if y <= page_h - margin:
            page.insert_text((margin, y), wline, fontsize=9.5, fontname="helv")
            y += line_h

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def render_share_panel(
    conv_title: str,
    messages: list[dict],
    active_analysis: Optional[dict[str, Any]] = None,
):
    """Render share / export buttons for JSON, CSV, PDF, and Markdown."""
    st.markdown("### 📤 Research Export & Reporting")
    if not messages and active_analysis is None:
        st.info("No analysis or conversation data available to export yet.")
        return

    safe_prefix = (conv_title or "ClaimGuard_Report").replace(" ", "_")[:30]
    json_str = export_analysis_json(conv_title, messages, active_analysis=active_analysis)
    csv_str = export_claims_csv(messages)
    md_str = export_conversation_markdown(conv_title, messages)

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "📦 Export JSON Report",
            data=json_str,
            file_name=f"{safe_prefix}_report.json",
            mime="application/json",
            use_container_width=True,
        )
        st.download_button(
            "📄 Export Markdown Audit",
            data=md_str,
            file_name=f"{safe_prefix}_audit.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with c2:
        st.download_button(
            "📊 Export Claims CSV",
            data=csv_str,
            file_name=f"{safe_prefix}_claims.csv",
            mime="text/csv",
            use_container_width=True,
        )
        try:
            pdf_bytes = export_analysis_pdf(conv_title, messages, active_analysis=active_analysis)
            st.download_button(
                "📑 Export PDF Report",
                data=pdf_bytes,
                file_name=f"{safe_prefix}_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        except Exception as e:
            st.warning(f"PDF export unavailable: {e}")
