"""
Internal Signals Dashboard (Phase 7 / Phase 5 exposure).

Displays experimental causal-LM perplexity, token entropy, hidden-state statistics,
and optional attention patterns with explicit claim-level vs answer-level scope,
local model/device metadata, and honest unavailable states (zero fake plots).
"""

from typing import Any

import pandas as pd
import streamlit as st  # type: ignore

from config.settings import get_config
from ui.charts import plot_attention_heatmap, plot_token_uncertainty_series
from ui.conversation_store import ConversationStore
from ui.state import get_active_analysis, get_theme

_PERMANENT_NOTICE = (
    "Model-internal uncertainty signals do not independently establish factual incorrectness."
)


def _fmt(val: Any, decimals: int = 4) -> str:
    if val is None or isinstance(val, bool):
        return "Unavailable"
    if isinstance(val, (int, float)):
        return f"{val:.{decimals}f}"
    return str(val)


def render_internal_signals(store: ConversationStore | None = None) -> None:
    """Render the dedicated Phase 5 Model-Internal Signal Analysis page."""
    store = store or ConversationStore()
    config = get_config()
    theme = get_theme()

    st.header("🧠 Model-Internal Signal Analysis (Experimental)")
    st.markdown(
        f'<div class="cg-notice-banner">⚠️ <b>Scientific Boundary:</b> {_PERMANENT_NOTICE}</div>',
        unsafe_allow_html=True,
    )

    active_res, source_label = get_active_analysis(store)
    int_sig = (active_res or {}).get("internal_signals") or {}

    if not active_res:
        st.info(
            "No analysis selected yet. Enable internal signals in **Model Settings** and run a query in **AI Chat**, "
            "or run a standalone local signal inspection below."
        )
    else:
        st.caption(f"**Analysis Source:** {source_label} | **Query:** `{active_res.get('query', 'N/A')}`")

    # Standalone optional on-demand local signal inspection
    with st.expander("🔬 Run On-Demand Local Causal-LM Signal Check (CPU-only, offline cache safe)", expanded=not bool(int_sig)):
        default_text = ""
        if active_res:
            default_text = (
                (active_res.get("correction") or {}).get("corrected_answer")
                or (active_res.get("generation") or {}).get("answer", "")
            )
        sample_txt = st.text_area(
            "Text to Inspect",
            value=default_text,
            placeholder="Enter AI-generated text to analyze with a cached local causal LM...",
            height=100,
            key="int_sig_manual_text",
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            local_model = st.text_input(
                "Local Causal LM",
                value=st.session_state.get("cfg_internal_model", config.internal_signals.model_name),
                key="int_sig_manual_model",
            )
        with c2:
            run_hs = st.checkbox("Extract Hidden States", value=True, key="int_sig_manual_hs")
        with c3:
            run_attn = st.checkbox("Extract Attention (optional)", value=False, key="int_sig_manual_attn")

        if st.button("▶ Compute Local Model Signals", key="int_sig_run_manual"):
            if not sample_txt.strip():
                st.warning("Enter text above before running analysis.")
            else:
                from verification.internal_signals.analyzer import analyze_internal_signals
                with st.spinner(f"Analyzing with {local_model} (CPU, offline cache only)..."):
                    claims_list = ((active_res or {}).get("claims") or {}).get("claims", [])
                    manual_res = analyze_internal_signals(
                        text=sample_txt.strip(),
                        claims=claims_list,
                        enabled=True,
                        enable_perplexity=True,
                        enable_entropy=True,
                        enable_hidden_states=run_hs,
                        enable_attention=run_attn,
                        model_name=local_model.strip() or config.internal_signals.model_name,
                        device="cpu",
                        allow_download=False,
                    )
                    st.session_state["manual_internal_signals"] = manual_res

    display_sig = st.session_state.get("manual_internal_signals") or int_sig
    if not display_sig:
        return

    status = display_sig.get("status", "unavailable")
    model_used = display_sig.get("model", "N/A")
    device_used = display_sig.get("device", "cpu")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Signal Engine Status", str(status).upper())
    with m2:
        st.metric("Surrogate Causal LM", str(model_used))
    with m3:
        st.metric("Inference Device", str(device_used).upper())
    with m4:
        scope_lbl = "Answer-Level Fallback" if display_sig.get("answer_level_fallback", True) else "Claim-Span Mapped"
        st.metric("Measurement Scope", scope_lbl)

    if status in ("disabled", "unavailable", "error"):
        err_note = display_sig.get("error") or (
            "Internal signals were disabled during this run or local model weights are unavailable offline."
        )
        st.warning(f"No internal-signal measurements available (`status={status}`): {err_note}")
        return

    signals = display_sig.get("signals") or {}
    ppl = signals.get("perplexity") or {}
    ent = signals.get("entropy") or {}
    hs = signals.get("hidden_states") or {}
    attn = signals.get("attention") or {}

    tab_ppl, tab_ent, tab_hs, tab_attn = st.tabs([
        "📉 Perplexity",
        "📊 Token Entropy",
        "🧬 Hidden States",
        "👁️ Attention (Exploratory)",
    ])

    with tab_ppl:
        if ppl.get("status") != "success":
            st.info(f"Perplexity unavailable (`status={ppl.get('status', 'unavailable')}`): {ppl.get('error') or ppl.get('reason', 'No measurements.')}")
        else:
            per_tok_ppl = ppl.get("per_token") or []
            tok_ppl_vals = [t["perplexity"] for t in per_tok_ppl if isinstance(t.get("perplexity"), (int, float))]
            max_tok_ppl = max(tok_ppl_vals) if tok_ppl_vals else None
            p1, p2, p3, p4 = st.columns(4)
            with p1:
                st.metric("Sequence Perplexity", _fmt(ppl.get("sequence_perplexity"), 2))
            with p2:
                st.metric("Mean Token Perplexity", _fmt(ppl.get("mean_token_perplexity"), 2))
            with p3:
                st.metric("Max Token Perplexity", _fmt(max_tok_ppl, 2))
            with p4:
                st.metric("Mean NLL / Tokens", f"{_fmt(ppl.get('mean_nll'), 3)} ({ppl.get('token_count', 0)})")

            fig_ppl = plot_token_uncertainty_series(
                per_tok_ppl,
                metric_key="perplexity",
                title="Token-Level Perplexity Across Response",
                y_label="Token Perplexity",
                color="#E63932",
                theme=theme,
            )
            if fig_ppl:
                st.plotly_chart(fig_ppl, use_container_width=True)

    with tab_ent:
        if ent.get("status") != "success":
            st.info(f"Token entropy unavailable (`status={ent.get('status', 'unavailable')}`): {ent.get('error') or ent.get('reason', 'No measurements.')}")
        else:
            e1, e2, e3 = st.columns(3)
            with e1:
                st.metric("Mean Entropy (nats)", _fmt(ent.get("mean_entropy"), 4))
            with e2:
                st.metric("Median Entropy (nats)", _fmt(ent.get("median_entropy"), 4))
            with e3:
                st.metric("Max Entropy (nats)", _fmt(ent.get("max_entropy"), 4))

            fig_ent = plot_token_uncertainty_series(
                ent.get("per_token") or [],
                metric_key="entropy",
                title="Token-Level Shannon Entropy Across Response",
                y_label="Entropy (nats)",
                color="#F2B94B",
                theme=theme,
            )
            if fig_ent:
                st.plotly_chart(fig_ent, use_container_width=True)

    with tab_hs:
        if hs.get("status") != "success":
            st.info(f"Hidden-state analysis unavailable (`status={hs.get('status', 'unavailable')}`): {hs.get('error') or hs.get('reason', 'Disabled or unsupported.')}")
        else:
            layer_stats = hs.get("layer_statistics") or (hs.get("statistics") or {}).get("layer_statistics")
            layer_rows = list(layer_stats.values()) if isinstance(layer_stats, dict) else (layer_stats or [])
            norm_vals = [r.get("mean_l2_norm") for r in layer_rows if isinstance(r, dict) and isinstance(r.get("mean_l2_norm"), (int, float))]
            avg_l2 = sum(norm_vals) / len(norm_vals) if norm_vals else None

            h1, h2, h3, h4 = st.columns(4)
            with h1:
                st.metric("Max |Z-Score| (Norm)", _fmt(hs.get("max_abs_z_score"), 3))
            with h2:
                st.metric("Mean L2 Norm", _fmt(avg_l2, 3))
            with h3:
                st.metric("Anomaly Tokens", str(hs.get("anomaly_count", 0)))
            with h4:
                st.metric("Inter-Layer Cosine", _fmt(hs.get("final_two_layers_cosine_mean"), 4))

            if layer_rows:
                st.markdown("**Layer-Wise Representation Statistics (Mean Cosine Similarity & Norms)**")
                st.dataframe(pd.DataFrame(layer_rows), use_container_width=True, hide_index=True)

    with tab_attn:
        attn_status = attn.get("status", "disabled")
        if attn_status != "success":
            st.info(
                f"Attention analysis is `{attn_status}` "
                f"({attn.get('error') or attn.get('reason') or 'Disabled by default or unsupported by selected model architecture'})."
            )
        else:
            st.caption("Exploratory attention statistics only — attention weights are NOT causal proof of factual reasoning.")
            attn_stats = attn.get("statistics") or {}
            a1, a2, a3 = st.columns(3)
            with a1:
                st.metric("Mean Attention Entropy", _fmt(attn_stats.get("overall_mean_entropy"), 4))
            with a2:
                st.metric("Mean Max Weight", _fmt(attn_stats.get("overall_mean_max_weight"), 4))
            with a3:
                st.metric("Layers Inspected", str(attn.get("num_layers", "N/A")))
            per_layer_attn = attn_stats.get("per_layer") or []
            if per_layer_attn:
                st.dataframe(pd.DataFrame(per_layer_attn), use_container_width=True, hide_index=True)
            matrix = attn.get("mean_attention_matrix")
            if matrix:
                fig_attn = plot_attention_heatmap(matrix, attn.get("tokens"), theme=theme)
                if fig_attn:
                    st.plotly_chart(fig_attn, use_container_width=True)

    # Claim-Level vs Answer-Level Attribution Table
    claim_sigs = display_sig.get("claim_level_signals") or []
    if claim_sigs:
        st.subheader("Claim-Level vs Answer-Level Signal Mapping")
        c_rows = []
        for cs in claim_sigs:
            c_rows.append({
                "Claim ID": cs.get("claim_id", ""),
                "Mapping Status": cs.get("mapping_status", "unmapped"),
                "Measurement Scope": cs.get("scope", "answer_level_fallback"),
                "Perplexity": _fmt(cs.get("perplexity"), 2),
                "Mean Entropy": _fmt(cs.get("mean_entropy"), 3),
                "Hidden-State |Z|": _fmt(cs.get("hidden_state_mean_abs_z"), 3),
            })
        st.dataframe(pd.DataFrame(c_rows), use_container_width=True, hide_index=True)

    with st.expander("Scientific Limitations & Scope Notes", expanded=False):
        for lim in display_sig.get("limitations") or [_PERMANENT_NOTICE]:
            st.write(f"- {lim}")
