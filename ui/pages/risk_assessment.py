"""
Risk Assessment Dashboard (Phase 7 / Phase 6 exposure).

Strictly displays all four distinct diagnostic quantities separately:
  1. Evidence-based verdict
  2. Heuristic risk score
  3. ML raw risk score
  4. Calibrated hallucination probability

Never fabricates missing probabilities and explicitly states when an ML
classifier or calibrator is absent.
"""

from typing import Any

import pandas as pd
import streamlit as st  # type: ignore

from ui.charts import (
    plot_claim_risk_bars,
    plot_evidence_coverage_chart,
    plot_feature_contributions,
    plot_risk_category_distribution,
    plot_risk_score_distribution,
)
from ui.conversation_store import ConversationStore
from ui.state import get_active_analysis, get_theme

_RISK_COLORS = {
    "LOW": "verdict-supported",
    "MODERATE": "verdict-insufficient",
    "HIGH": "verdict-contradicted",
    "CRITICAL": "verdict-contradicted",
    "INSUFFICIENT DATA": "verdict-not-verifiable",
}


def _fmt_score(val: Any) -> str:
    if val is None or isinstance(val, bool):
        return "Unavailable"
    if isinstance(val, (int, float)):
        return f"{val:.3f}"
    return str(val)


def render_risk_assessment(store: ConversationStore | None = None) -> None:
    """Render the dedicated Phase 6 Risk Assessment & Calibration dashboard."""
    store = store or ConversationStore()
    theme = get_theme()

    st.header("⚠️ Multi-Signal Risk Assessment")
    st.caption("Transparent separation between operational evidence verdicts, uncalibrated risk scores, and calibrated probabilities.")

    active_res, src_label = get_active_analysis(store)
    if not active_res:
        st.info("No analysis available yet. Ask a question in **AI Chat** to inspect claim and answer risk estimates.")
        return

    st.caption(f"**Analysis Source:** {src_label} | **Query:** `{active_res.get('query', 'N/A')}`")

    risk = active_res.get("risk_assessment") or {}
    if not risk or risk.get("status") == "disabled":
        st.warning("Risk assessment was disabled or unavailable for this analysis.")
        return

    ans_risk = risk.get("answer_risk") or {}
    claim_reports = risk.get("claim_reports") or []
    meta = risk.get("metadata") or {}

    verif = active_res.get("final_verification") or active_res.get("verification") or {}
    overall_ev_verdict = (verif.get("overall_assessment") or {}).get("label", verif.get("verification_status", "N/A"))

    # Required explicit notices when ML model or calibrator is missing
    ml_used = meta.get("meta_classifier_used", "heuristic_baseline")
    has_ml = ans_risk.get("ml_raw_risk_score") is not None or any(
        c.get("ml_raw_risk_score") is not None for c in claim_reports
    )
    is_cal = bool(ans_risk.get("is_calibrated", False))

    if not has_ml or ml_used == "heuristic_baseline":
        st.info("ML risk classifier not configured — showing heuristic assessment.")
    if not is_cal:
        st.warning("Calibrated probability unavailable.")
    for warn in meta.get("artifact_warnings") or []:
        st.warning(f"Artifact load note: {warn}")

    # 1. Explicit 4-Score Separation Cards at Answer Level
    st.subheader("Answer-Level Four-Signal Summary")
    s1, s2, s3, s4, s5 = st.columns(5)
    with s1:
        st.metric("1. Evidence Verdict", str(overall_ev_verdict))
    with s2:
        st.metric("2. Heuristic Risk (Uncal.)", _fmt_score(ans_risk.get("heuristic_risk_score")))
    with s3:
        st.metric("3. ML Raw Score (Uncal.)", _fmt_score(ans_risk.get("ml_raw_risk_score")))
    with s4:
        cal_val = ans_risk.get("calibrated_hallucination_probability")
        st.metric("4. Calibrated Probability", f"{cal_val * 100:.1f}%" if cal_val is not None else "Unavailable")
    with s5:
        st.metric("Operational Category", str(ans_risk.get("risk_category", "INSUFFICIENT DATA")))

    st.caption(
        f"Schema: `{risk.get('schema_version', 'phase6_v1')}` | "
        f"Classifier Status: `{meta.get('model_load_status', 'unknown')}` (`{ml_used}`) | "
        f"Calibration Status: `{meta.get('calibrator_load_status', 'unknown')}`"
    )

    # 2. Visualizations
    if claim_reports:
        ch1, ch2 = st.columns(2)
        with ch1:
            fig_bars = plot_claim_risk_bars(claim_reports, theme=theme)
            if fig_bars:
                st.plotly_chart(fig_bars, use_container_width=True)
        with ch2:
            fig_cat = plot_risk_category_distribution(claim_reports, theme=theme)
            if fig_cat:
                st.plotly_chart(fig_cat, use_container_width=True)

        ch3, ch4 = st.columns(2)
        with ch3:
            fig_dist = plot_risk_score_distribution(claim_reports, theme=theme)
            if fig_dist:
                st.plotly_chart(fig_dist, use_container_width=True)
        with ch4:
            fig_cov = plot_evidence_coverage_chart(claim_reports, theme=theme)
            if fig_cov:
                st.plotly_chart(fig_cov, use_container_width=True)

    # 3. Claim-Level Table & Per-Claim Explanations
    st.subheader("Per-Claim Risk Breakdown")
    if not claim_reports:
        st.info("No claim-level risk records available.")
        return

    rows = []
    for cr in claim_reports:
        rows.append({
            "Claim ID": str(cr.get("claim_id", "")).upper(),
            "Evidence Verdict": cr.get("evidence_verdict", "N/A"),
            "Risk Category": cr.get("risk_category", "INSUFFICIENT DATA"),
            "Heuristic Risk": _fmt_score(cr.get("heuristic_risk_score")),
            "ML Raw Score": _fmt_score(cr.get("ml_raw_risk_score")),
            "Calibrated Prob": (
                f"{cr['calibrated_hallucination_probability']:.3f}"
                if cr.get("calibrated_hallucination_probability") is not None
                else "Unavailable"
            ),
            "Missing Signals": ", ".join(cr.get("missing_signals") or []) or "None",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    for idx, cr in enumerate(claim_reports):
        cid = str(cr.get("claim_id", f"c{idx+1}")).upper()
        cat = str(cr.get("risk_category", "INSUFFICIENT DATA"))
        exp = cr.get("explanation") or {}
        with st.expander(f"Explain {cid} — Category: {cat} | Verdict: {cr.get('evidence_verdict')}", expanded=False):
            st.write(f"**Claim:** {cr.get('claim_text', '')}")
            st.caption(
                f"Model: `{cr.get('model_used', 'heuristic_baseline')}` | "
                f"Calibrated: `{cr.get('is_calibrated', False)}` | "
                f"Calibration Method: `{cr.get('calibration_method') or 'None'}`"
            )
            e1, e2, e3 = st.columns(3)
            with e1:
                st.markdown("**Risk-Increasing Signals**")
                for s in exp.get("contributing_signals") or []:
                    st.write(f"- {s}")
                if not exp.get("contributing_signals"):
                    st.caption("None")
            with e2:
                st.markdown("**Risk-Reducing Signals**")
                for s in exp.get("reducing_signals") or []:
                    st.write(f"- {s}")
                if not exp.get("reducing_signals"):
                    st.caption("None")
            with e3:
                st.markdown("**Missing / Unavailable Signals**")
                for s in exp.get("unavailable_signals") or cr.get("missing_signals") or []:
                    st.write(f"- {s}")
                if not (exp.get("unavailable_signals") or cr.get("missing_signals")):
                    st.caption("None")

            attributions = exp.get("model_attributions")
            if attributions and attributions.get("available"):
                fig_attr = plot_feature_contributions(attributions, theme=theme)
                if fig_attr:
                    st.plotly_chart(fig_attr, use_container_width=True, key=f"ra_attr_{idx}_{cid}")

    with st.expander("Scientific Risk Limitations", expanded=False):
        for lim in risk.get("limitations") or []:
            st.write(f"- {lim}")
