"""
Research Dashboard (Phase 7) — unified empirical benchmark & ablation workbench.

Preserves strict separation between:
  - FEVER benchmark subset
  - RAGTruth benchmark subset
  - Phase 6 Synthetic Stress Ablation Cohort (explicitly labeled synthetic)
  - Live session query comparison

Reports "N/A" cleanly whenever a metric is unavailable rather than zero.
"""

import pandas as pd
import streamlit as st  # type: ignore

from config.settings import get_config
from evaluation.benchmark_runner import run_fever_benchmark, run_ragtruth_benchmark
from evaluation.research.phase8_2_report import (
    _compute_architecture_decision_rows,
    build_phase8_2_markdown,
    build_phase8_2_pdf_bytes,
    export_phase8_2_csv,
)
from evaluation.research.research_report import (
    build_research_markdown,
    build_research_pdf_bytes,
)
from evaluation.research.result_store import (
    export_experiment_metrics_csv,
    list_saved_experiments,
)
import json
from ui.charts import (
    plot_ablation_comparison,
    plot_confusion_matrix,
    plot_reliability_diagram,
    plot_roc_or_pr_curve,
    plot_verdict_distribution,
)
from ui.state import get_theme, load_phase6_ablation_json
from ui.styles import clean_html


def _na_pct(val) -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    if isinstance(val, (int, float)):
        return f"{val * 100:.1f}%"
    return str(val)


def _na_num(val, decimals: int = 4) -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    if isinstance(val, (int, float)):
        return f"{val:.{decimals}f}"
    return str(val)


def _render_fever_tab(theme: str) -> None:
    config = get_config()
    st.markdown(clean_html("""
    <div class="cg-card">
        <b>FEVER (Fact Extraction and VERification) Diagnostic Subset</b><br>
        <span style="font-size: 13px;">Evaluates the claim verifier separately against FEVER ground-truth labels (SUPPORTS, REFUTES, NOT ENOUGH INFO).</span>
    </div>
    """), unsafe_allow_html=True)

    allow_fb = st.checkbox(
        "Allow heuristic lexical fallback if NLI Cross-Encoder is unavailable (labeled explicitly, not NLI)",
        value=bool(st.session_state.get("cfg_allow_nli_fallback", config.verification.allow_nli_fallback)),
        key="rd_fever_fb",
    )
    if st.button("🚀 Run FEVER Benchmark", type="primary", key="rd_btn_fever"):
        with st.spinner("Running FEVER verification evaluation..."):
            st.session_state.fever_results = run_fever_benchmark(
                nli_model_name=config.verification.nli_model,
                nli_device=config.verification.device,
                entailment_threshold=float(st.session_state.get("cfg_entailment_threshold", config.verification.entailment_threshold)),
                contradiction_threshold=float(st.session_state.get("cfg_contradiction_threshold", config.verification.contradiction_threshold)),
                allow_fallback=allow_fb,
            )

    res = st.session_state.get("fever_results")
    if not res:
        st.info("Click **Run FEVER Benchmark** above to evaluate FEVER claims.")
        return

    if res.get("status") != "completed":
        st.error(f"FEVER status `{res.get('status')}`: {res.get('error', 'Failed.')}")
        return

    if res.get("is_fallback"):
        st.warning(f"Fallback Verifier `{res.get('verifier_used')}` ran instead of `{res.get('verifier_requested')}`.")

    st.caption(
        f"Dataset: `{res.get('dataset')}` | Version: `{res.get('dataset_version')}` | "
        f"Samples: **{res.get('total_samples')}** | Status: `{res.get('status')}` | "
        f"Last Evaluated: `{res.get('timestamp')}`"
    )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Accuracy", _na_pct(res.get("accuracy")))
    with m2:
        st.metric("Macro Precision", _na_pct(res.get("macro_precision")))
    with m3:
        st.metric("Macro Recall", _na_pct(res.get("macro_recall")))
    with m4:
        st.metric("Macro F1", _na_pct(res.get("macro_f1")))

    labels = res.get("labels_order") or []
    cm = res.get("confusion_matrix") or {}
    if labels and cm:
        matrix = [[cm.get(actual, {}).get(pred, 0) for pred in labels] for actual in labels]
        c_cm, c_tbl = st.columns([1.4, 2.0])
        with c_cm:
            st.plotly_chart(
                plot_confusion_matrix(labels, matrix, title="FEVER Confusion Matrix", theme=theme),
                use_container_width=True,
                key="rd_fever_cm",
            )
        with c_tbl:
            pc_rows = []
            for lbl, metrics in (res.get("per_class_metrics") or {}).items():
                pc_rows.append({
                    "Class": lbl,
                    "Precision": _na_pct(metrics.get("precision")),
                    "Recall": _na_pct(metrics.get("recall")),
                    "F1": _na_pct(metrics.get("f1")),
                    "TP": metrics.get("tp", 0),
                    "FP": metrics.get("fp", 0),
                    "FN": metrics.get("fn", 0),
                })
            st.dataframe(pd.DataFrame(pc_rows), use_container_width=True, hide_index=True)

            # Dataset class distribution bar
            dist_df = pd.DataFrame([
                {"Label": lbl, "Actual Samples": sum(cm.get(lbl, {}).values())}
                for lbl in labels
            ])
            st.markdown("**FEVER Subset Label Distribution**")
            st.dataframe(dist_df, use_container_width=True, hide_index=True)


def _render_ragtruth_tab(theme: str) -> None:
    config = get_config()
    st.markdown(clean_html("""
    <div class="cg-card">
        <b>RAGTruth Hallucination Detection Diagnostic Subset</b><br>
        <span style="font-size: 13px;">Evaluates response-level hallucination detection separately while preserving Contradicted vs Insufficient Evidence distinction.</span>
    </div>
    """), unsafe_allow_html=True)

    c1, c2 = st.columns([1.4, 1.6])
    with c1:
        rule = st.selectbox(
            "Response Aggregation Policy",
            ["contradicted_only", "contradicted_or_insufficient"],
            key="rd_rag_rule",
        )
    with c2:
        allow_fb = st.checkbox(
            "Allow heuristic fallback if NLI unavailable (NOT NLI)",
            value=bool(st.session_state.get("cfg_allow_nli_fallback", config.verification.allow_nli_fallback)),
            key="rd_rag_fb",
        )

    if st.button("🚀 Run RAGTruth Benchmark", type="primary", key="rd_btn_rag"):
        with st.spinner("Running RAGTruth benchmark..."):
            st.session_state.ragtruth_results = run_ragtruth_benchmark(
                nli_model_name=config.verification.nli_model,
                nli_device=config.verification.device,
                entailment_threshold=float(st.session_state.get("cfg_entailment_threshold", config.verification.entailment_threshold)),
                contradiction_threshold=float(st.session_state.get("cfg_contradiction_threshold", config.verification.contradiction_threshold)),
                allow_fallback=allow_fb,
                hallucination_rule=rule,
            )

    res = st.session_state.get("ragtruth_results")
    if not res:
        st.info("Click **Run RAGTruth Benchmark** above to evaluate the local RAGTruth diagnostic subset.")
        return

    if res.get("status") != "completed":
        st.error(f"RAGTruth status `{res.get('status')}`: {res.get('error', 'Failed.')}")
        return

    st.caption(
        f"Dataset: `{res.get('dataset')}` | Version: `{res.get('dataset_version')}` | "
        f"Samples: **{res.get('total_samples')}** | Claims: **{res.get('total_claims_evaluated')}** | "
        f"Last Evaluated: `{res.get('timestamp')}`"
    )
    st.info(res.get("aggregation_justification", ""))

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        st.metric("Accuracy", _na_pct(res.get("detection_accuracy")))
    with r2:
        st.metric("Precision", _na_pct(res.get("detection_precision")))
    with r3:
        st.metric("Recall", _na_pct(res.get("detection_recall")))
    with r4:
        st.metric("F1 Score", _na_pct(res.get("detection_f1")))

    policies = res.get("policy_comparison") or {}
    if policies:
        p_rows = [
            {
                "Policy": pname,
                "Accuracy": _na_pct(pm.get("accuracy")),
                "Precision": _na_pct(pm.get("precision")),
                "Recall": _na_pct(pm.get("recall")),
                "F1": _na_pct(pm.get("f1")),
            }
            for pname, pm in policies.items()
        ]
        st.dataframe(pd.DataFrame(p_rows), use_container_width=True, hide_index=True)


def _render_ablation_tab(theme: str) -> None:
    if st.button("🔬 Refresh / Run Phase 6 Ablation Study", key="rd_run_ablation"):
        with st.spinner("Running Phase 6 ablation study (Experiments A–F)..."):
            from scripts.phase6_ablation import run_ablation_study
            st.session_state["rd_ablation_cache"] = run_ablation_study()
            load_phase6_ablation_json.clear()

    data = st.session_state.get("rd_ablation_cache") or load_phase6_ablation_json()
    if not data:
        st.info("No saved Phase 6 ablation file found (`data/results/phase6_ablation_latest.json`). Click above to run.")
        return

    # 1. Real small diagnostic subsets (kept strictly separate from synthetic)
    st.subheader("Real Dataset Heuristic Diagnostics (Small Diagnostic Subsets)")
    real_diag = data.get("real_datasets_diagnostics") or {}
    for ds_key, ds_info in real_diag.items():
        ev = ds_info.get("heuristic_baseline_eval") or {}
        cal = ev.get("calibration") or {}
        st.markdown(f"**{ds_key}** — Version: `{ds_info.get('dataset_version', 'N/A')}`, Loaded Samples: `{ds_info.get('total_loaded', 0)}`, Verifier: `{ds_info.get('verifier_used', 'N/A')}`")
        st.caption(ds_info.get("limitation", ""))

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        with k1:
            st.metric("Accuracy", _na_pct(ev.get("accuracy")))
        with k2:
            st.metric("F1 Score", _na_pct(ev.get("f1")))
        with k3:
            st.metric("ROC-AUC", _na_num(ev.get("roc_auc"), 3))
        with k4:
            st.metric("PR-AUC", _na_num(ev.get("pr_auc"), 3))
        with k5:
            st.metric("Brier Score", _na_num(cal.get("brier_score"), 4))
        with k6:
            st.metric("ECE", _na_num(cal.get("ece"), 4))

        c_l, c_r = st.columns(2)
        with c_l:
            cm_dict = ev.get("confusion_matrix") or {}
            if cm_dict:
                mat = [[cm_dict.get("tn", 0), cm_dict.get("fp", 0)], [cm_dict.get("fn", 0), cm_dict.get("tp", 0)]]
                st.plotly_chart(
                    plot_confusion_matrix(["Faithful (0)", "Hallucinated (1)"], mat, title=f"{ds_key} Confusion Matrix", theme=theme),
                    use_container_width=True,
                    key=f"rd_ab_cm_{ds_key}",
                )
        with c_r:
            rel_bins = cal.get("reliability_diagram") or []
            fig_rel = plot_reliability_diagram(rel_bins, title=f"{ds_key} Reliability Diagram", theme=theme)
            if fig_rel:
                st.plotly_chart(fig_rel, use_container_width=True, key=f"rd_ab_rel_{ds_key}")

    # 2. Synthetic Stress Ablation (explicitly labeled synthetic)
    st.markdown("---")
    st.subheader("Experiments A–F Feature Ablation (Synthetic Stress Test)")
    syn = data.get("synthetic_stress_ablation") or {}
    st.warning(
        f"SYNTHETIC STRESS EVALUATION ONLY — {syn.get('note', 'Not real-world benchmark accuracy.')}"
    )
    exps = syn.get("experiments") or {}
    if exps:
        rows = []
        for name, m in exps.items():
            rows.append({
                "Experiment": name,
                "Features": m.get("feature_count", "N/A"),
                "Calibrated": bool(m.get("is_calibrated", False)),
                "Accuracy": _na_num(m.get("accuracy"), 3),
                "F1": _na_num(m.get("f1"), 3),
                "ROC-AUC": _na_num(m.get("roc_auc"), 3),
                "PR-AUC": _na_num(m.get("pr_auc"), 3),
                "Brier Score": _na_num(m.get("brier_score"), 4),
                "ECE": _na_num(m.get("ece"), 4),
                "FPR": _na_num(m.get("fpr"), 3),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        fig_ab = plot_ablation_comparison(exps, theme=theme)
        if fig_ab:
            st.plotly_chart(fig_ab, use_container_width=True, key="rd_ab_comparison")

        # Synthetic demo ROC & PR curves from Experiment F if binary predictions exist cleanly
        s_meta = syn.get("split_metadata") or {}
        st.caption(
            f"Leakage-free split metadata: method=`{s_meta.get('split_method', 'N/A')}`, "
            f"train={s_meta.get('train_count', 0)}, val={s_meta.get('val_count', 0)}, test={s_meta.get('test_count', 0)}, "
            f"seed={data.get('random_state', 42)}"
        )


def _render_session_tab(theme: str) -> None:
    history = st.session_state.get("experiment_history", [])
    if not history:
        st.info("No live queries recorded in this session yet. Execute queries in AI Chat to compare retrieval paradigms and verdict distributions.")
        return

    all_verdicts = []
    rows = []
    for i, res in enumerate(history, 1):
        cfg = res.get("pipeline_config") or {}
        verif = res.get("final_verification") or res.get("verification") or {}
        all_verdicts.extend(verif.get("verdicts") or [])
        summ = verif.get("summary") or {}
        gr = summ.get("grounding_rate")
        rows.append({
            "Run": i,
            "Query": (res.get("query") or "")[:45],
            "Method": cfg.get("retrieval_method", "N/A"),
            "Top-K": cfg.get("top_k", "N/A"),
            "Claims": summ.get("total_claims", 0),
            "Supported": summ.get("supported", 0),
            "Contradicted": summ.get("contradicted", 0),
            "Grounding": _na_pct(gr),
            "Latency (ms)": round(res.get("pipeline_latency_ms", 0), 1),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    fig_v = plot_verdict_distribution(all_verdicts, theme=theme)
    if fig_v:
        st.plotly_chart(fig_v, use_container_width=True)


def _render_phase8_tab(theme: str) -> None:
    st.markdown(clean_html("""
    <div class="cg-card">
        <b>Phase 8 Research Validation, Baselines, Ablations (A–G), Cross-Dataset & Statistical Reliability</b><br>
        <span style="font-size: 13px;">Strictly separates Real Benchmarks, Small Diagnostic Subsets, Synthetic Stress Tests, and Experimental/Production results. Displays N/A whenever metrics are unsupported.</span>
    </div>
    """), unsafe_allow_html=True)

    c_btn1, c_btn2 = st.columns(2)
    with c_btn1:
        if st.button("🧪 Run Phase 8 Evaluation (Available Datasets + Smoke)", type="primary", key="rd_run_p8_all"):
            with st.spinner("Running Phase 8 baselines, ablations A-G, statistical tests, and error analysis..."):
                from evaluation.research.benchmark_runner import run_phase8_experiment
                st.session_state["rd_p8_active"] = run_phase8_experiment(save_results=True)
    with c_btn2:
        if st.button("🔬 Run Synthetic Smoke Cohort Only (Fast CPU)", key="rd_run_p8_smoke"):
            with st.spinner("Running Phase 8 CPU synthetic smoke evaluation..."):
                from evaluation.research.benchmark_runner import run_phase8_experiment
                st.session_state["rd_p8_active"] = run_phase8_experiment(
                    dataset_keys=(),
                    include_synthetic_smoke=True,
                    save_results=True,
                )

    saved = list_saved_experiments()
    active = st.session_state.get("rd_p8_active")
    if not active and saved:
        active = saved[0]

    if not active:
        st.info("No saved Phase 8 experiments found yet in `data/results/research/`. Click a run button above or execute `python scripts/phase8_evaluate.py`.")
        return

    if saved:
        options = {f"{r['experiment_id']} [{r.get('experiment_category', 'unknown')}]": r for r in saved}
        selected_lbl = st.selectbox("Saved Experiment Run", list(options.keys()), key="rd_p8_select")
        if selected_lbl in options:
            active = options[selected_lbl]

    cat = active.get("experiment_category", "unknown")
    is_p82 = active.get("phase") == "phase8_2" or "independent_ragtruth_retrieval" in active
    dur_val = active.get("total_wall_seconds", active.get("duration_seconds", "N/A"))
    seed_val = (active.get("config") or {}).get("random_state", active.get("random_seed", 42))
    badge_msg = f"Experiment `{active.get('experiment_id')}` | Category: **{cat.upper()}** | Duration: `{dur_val}s` | Seed: `{seed_val}`"
    if cat == "synthetic_stress_test":
        st.warning(f"SYNTHETIC STRESS EVALUATION ONLY — {badge_msg}")
    elif cat == "diagnostic_subset":
        st.info(f"SMALL DIAGNOSTIC SUBSET — {badge_msg} (Insufficient sample size for generalization claims.)")
    else:
        st.success(badge_msg)

    if is_p82:
        _render_phase8_2_sections(active)
        return

    # Real datasets / missing dataset reporting
    datasets = active.get("datasets") or {}
    if datasets:
        st.subheader("1. Real Dataset / Diagnostic Subset Evaluations")
        ds_summary_rows = []
        for dkey, dres in datasets.items():
            if dres.get("status") != "completed":
                ds_summary_rows.append({
                    "Dataset": dres.get("dataset_name", dkey),
                    "Status": dres.get("status", "missing_dataset"),
                    "Usable": 0,
                    "Excluded": dres.get("excluded_records", 0),
                    "Heuristic Acc": "N/A",
                    "Macro F1": "N/A",
                    "Notes": dres.get("error", "Unavailable"),
                })
            else:
                dm = dres.get("dataset_metadata") or {}
                fh = dres.get("full_dataset_heuristic_eval") or {}
                ds_summary_rows.append({
                    "Dataset": dm.get("dataset_name", dkey),
                    "Status": "diagnostic_subset" if dm.get("is_diagnostic_subset") else "real_benchmark",
                    "Usable": dm.get("usable_records", 0),
                    "Excluded": dm.get("excluded_records", 0),
                    "Heuristic Acc": _na_pct(fh.get("accuracy")),
                    "Macro F1": _na_num(fh.get("macro_f1"), 3),
                    "Notes": f"Verifier: {dres.get('telemetry', {}).get('verifier_used', 'N/A')}",
                })
        st.dataframe(pd.DataFrame(ds_summary_rows), use_container_width=True, hide_index=True)

        for dkey, dres in datasets.items():
            if dres.get("status") != "completed":
                continue
            with st.expander(f"Inspect {dkey.upper()} — Baselines, Ablations (A–G), Stats & Errors", expanded=False):
                bmodels = (dres.get("baselines") or {}).get("models") or {}
                if bmodels:
                    st.markdown("**Baselines & Classifiers**")
                    b_rows = [{
                        "Model": m.get("model_name", mk),
                        "Status": m.get("status"),
                        "Acc": _na_num(m.get("accuracy"), 3),
                        "Macro F1": _na_num(m.get("macro_f1"), 3),
                        "MCC": _na_num(m.get("mcc"), 3),
                        "ROC-AUC": _na_num(m.get("roc_auc"), 3),
                        "Brier": _na_num(m.get("brier_score"), 4),
                        "ECE": _na_num(m.get("ece"), 4),
                    } for mk, m in bmodels.items()]
                    st.dataframe(pd.DataFrame(b_rows), use_container_width=True, hide_index=True)

                ab = (dres.get("ablation") or {}).get("experiments") or {}
                if ab:
                    st.markdown("**Ablation Configurations (A–G)**")
                    a_rows = [{
                        "Config": a.get("label", ak),
                        "Status": a.get("status"),
                        "Acc": _na_num(a.get("accuracy"), 3),
                        "Macro F1": _na_num(a.get("macro_f1"), 3),
                        "Runtime (ms)": _na_num(a.get("runtime_ms"), 2),
                        "Peak RAM (MB)": _na_num(a.get("peak_memory_mb"), 3),
                    } for ak, a in ab.items()]
                    st.dataframe(pd.DataFrame(a_rows), use_container_width=True, hide_index=True)

                inc = (dres.get("ablation") or {}).get("incremental_gains") or {}
                if inc:
                    st.caption(f"Ablation Incremental Gains (`F - E` & `G - E`): `{inc}`")

                int_dist = dres.get("internal_signal_distributions") or {}
                if int_dist.get("status") == "completed":
                    st.markdown("**DistilGPT2 Surrogate Internal-Signal Distributions (NOT Gemini Internals)**")
                    st.caption(
                        f"High-Uncertainty Faithful Rate: `{_na_pct(int_dist.get('faithful_high_uncertainty_rate'))}` | "
                        f"Low-Uncertainty Hallucinated Rate: `{_na_pct(int_dist.get('hallucinated_low_uncertainty_rate'))}`"
                    )
                    by_c = int_dist.get("by_class") or {}
                    dist_rows = []
                    for cname in ("faithful_0", "hallucinated_1"):
                        cb = by_c.get(cname) or {}
                        dist_rows.append({
                            "Class": cname,
                            "Count": cb.get("count", 0),
                            "Mean PPL": _na_num((cb.get("raw_sequence_perplexity") or {}).get("mean"), 2),
                            "Mean Entropy": _na_num((cb.get("raw_mean_entropy") or {}).get("mean"), 3),
                            "Hidden |Z| Mean": _na_num((cb.get("raw_hidden_state_max_abs_z") or {}).get("mean"), 3),
                        })
                    st.dataframe(pd.DataFrame(dist_rows), use_container_width=True, hide_index=True)

                rgt = dres.get("retrieval_ground_truth_eval") or {}
                ev_map = dres.get("evidence_mapping") or {}
                if rgt:
                    st.caption(
                        f"Retrieval Ground-Truth Eval ({rgt.get('retrieval_method')}): status=`{rgt.get('status')}`, "
                        f"eligible=`{rgt.get('eligible_count', 0)}/{rgt.get('total_records_checked', 0)}` ({rgt.get('eligible_pct', 0)}%), "
                        f"metrics=`{rgt.get('metrics', {})}`"
                    )
                elif ev_map:
                    st.caption(
                        f"FEVER Evidence Mapping: eligible=`{ev_map.get('eligible_count', 0)}/{ev_map.get('total_records', 0)}` "
                        f"({ev_map.get('eligible_pct', 0)}%), notes={ev_map.get('reason')}"
                    )

                fn_inv = dres.get("ragtruth_fn_investigation") or {}
                if fn_inv.get("status") == "completed":
                    st.markdown("**RAGTruth False-Negative Investigation**")
                    st.caption(
                        f"FN: `{fn_inv.get('false_negatives_count')}/{fn_inv.get('total_positives')}` | "
                        f"Root Causes: `{fn_inv.get('root_cause_counts')}`"
                    )

                tel = dres.get("telemetry") or {}
                ea = (dres.get("error_analysis_heuristic_full") or {}).get("category_counts") or {}
                st.caption(
                    f"CPU Telemetry — Total: `{tel.get('total_elapsed_ms')}ms`, Throughput: `{tel.get('throughput_records_per_sec', 'N/A')} rec/s`, "
                    f"NLI: `{tel.get('nli_inference_ms')}ms`, Internal: `{tel.get('internal_signals_ms')}ms`, "
                    f"Peak Memory: `{tel.get('peak_tracemalloc_mb')} MB` | Error Counts: `{ea}`"
                )

    # Cross-dataset transfer
    cross = active.get("cross_dataset_transfer") or {}
    if cross.get("transfers"):
        st.subheader("2. Cross-Dataset Generalization")
        c_rows = [{
            "Source": t.get("source"),
            "Target": t.get("target"),
            "Within Dataset": bool(t.get("is_within_dataset", False)),
            "Status": t.get("status"),
            "Accuracy": _na_num(t.get("accuracy"), 3),
            "Macro F1": _na_num(t.get("macro_f1"), 3),
            "Domain Shift Note": t.get("domain_shift_note") or t.get("reason", ""),
        } for t in cross["transfers"]]
        st.dataframe(pd.DataFrame(c_rows), use_container_width=True, hide_index=True)

    # Synthetic smoke cohort (strictly separated)
    syn = active.get("synthetic_stress_smoke")
    if syn:
        st.subheader("3. Synthetic Smoke Test Cohort (Strictly Separated From Real Benchmarks)")
        st.warning("SYNTHETIC STRESS TEST ONLY — Demonstrates pipeline, split integrity, and calibration mechanics on synthetic fixtures.")
        syn_ab = (syn.get("ablation") or {}).get("experiments") or {}
        if syn_ab:
            s_rows = [{
                "Config": a.get("label", ak),
                "Status": a.get("status"),
                "Acc": _na_num(a.get("accuracy"), 3),
                "Macro F1": _na_num(a.get("macro_f1"), 3),
                "ROC-AUC": _na_num(a.get("roc_auc"), 3),
                "Brier": _na_num(a.get("brier_score"), 4),
                "ECE": _na_num(a.get("ece"), 4),
            } for ak, a in syn_ab.items()]
            st.dataframe(pd.DataFrame(s_rows), use_container_width=True, hide_index=True)

    # Export reproducible Phase 8 research reports
    st.subheader("4. Export Reproducible Phase 8 Reports")
    exp_id = str(active.get("experiment_id", "phase8"))
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.download_button("📦 JSON", data=json.dumps(active, indent=2, default=str), file_name=f"{exp_id}.json", mime="application/json", key="rd_p8_dl_json")
    with d2:
        st.download_button("📊 CSV Metrics", data=export_experiment_metrics_csv(active), file_name=f"{exp_id}_metrics.csv", mime="text/csv", key="rd_p8_dl_csv")
    with d3:
        st.download_button("📄 Markdown", data=build_research_markdown(active), file_name=f"{exp_id}_report.md", mime="text/markdown", key="rd_p8_dl_md")
    with d4:
        try:
            st.download_button("📑 PDF Report", data=build_research_pdf_bytes(active), file_name=f"{exp_id}_report.pdf", mime="application/pdf", key="rd_p8_dl_pdf")
        except Exception as exc:
            st.warning(f"PDF export unavailable: {exc}")


def _render_phase8_2_sections(active: dict) -> None:
    """Render Phase 8.2 retrieval leakage audit, independent retrieval, Architecture A/B/C, FN, calibration & CIs."""
    leak = active.get("retrieval_leakage_audit") or {}
    if leak.get("checks"):
        st.subheader("1. Retrieval Leakage Audit (Legacy Phase 8.1 vs Phase 8.2 Independent QA)")
        l_rows = [{
            "Check": c.get("check"),
            "Legacy 8.1": c.get("legacy_phase8_1_status"),
            "Clean 8.2": c.get("phase8_2_clean_status"),
            "Evidence": c.get("evidence"),
        } for c in leak["checks"]]
        st.dataframe(pd.DataFrame(l_rows), use_container_width=True, hide_index=True)

    ret = active.get("independent_ragtruth_retrieval") or {}
    if ret.get("methods"):
        st.subheader("2. Independent RAGTruth QA Retrieval Benchmark")
        cs = ret.get("corpus_stats") or {}
        st.caption(
            f"Unique QA Sources: `{cs.get('unique_sources')}` | Chunks: `{cs.get('total_chunks')}` | "
            f"Embedding: `{ret.get('embedding_backend', 'N/A')}`"
        )
        r_rows = []
        for mname, m in ret["methods"].items():
            met = m.get("metrics") or {}
            r_rows.append({
                "Method": mname,
                "Recall@1": _na_num(met.get("recall@1")),
                "Recall@3": _na_num(met.get("recall@3")),
                "Recall@5": _na_num(met.get("recall@5")),
                "Precision@1": _na_num(met.get("precision@1")),
                "MRR": _na_num(met.get("mrr")),
                "MAP": _na_num(met.get("map")),
                "nDCG@5": _na_num(met.get("ndcg@5")),
                "Reranker": m.get("reranker_status"),
                "Latency (ms)": _na_num(m.get("mean_latency_ms"), 2),
                "Peak RAM (MB)": _na_num(m.get("peak_tracemalloc_mb"), 2),
            })
        st.dataframe(pd.DataFrame(r_rows), use_container_width=True, hide_index=True)

    fever = active.get("fever_audit_and_grounded") or {}
    if fever:
        st.subheader("3. FEVER Corpus Audit & Diagnostic Inline Subset")
        ca = fever.get("corpus_audit") or {}
        ins = fever.get("inline_diagnostic_subset") or {}
        st.info(
            f"Official FEVER `paper_dev.jsonl`: **{ca.get('official_paper_dev_records', 0)}** rows | "
            f"Wikipedia `wiki-pages.zip` acquired: **{ca.get('corpus_acquired')}** ({ca.get('justification', '')})"
        )
        if ins.get("status") == "completed":
            st.caption(
                f"Inline Diagnostic Subset (`n={ins.get('raw_records', 0)}` — NOT Full FEVER): "
                f"3-class exact mapping Acc = `{_na_pct(ins.get('three_class_exact_mapping_accuracy'))}`, "
                f"Binary (n=7) Acc = `{_na_pct((ins.get('binary_subset_metrics') or {}).get('accuracy'))}`"
            )

    datasets = active.get("datasets") or {}
    if datasets:
        st.subheader("4. Architecture Comparison (A: Evidence-First vs B: Heuristic vs C: ML+Calibration)")
        for dname, db in datasets.items():
            if not isinstance(db, dict):
                continue
            sp = db.get("split_sizes") or {}
            title = f"{dname} (Train={sp.get('train', 0)}, Val={sp.get('val', 0)}, Test={sp.get('test', 0)})"
            if dname == "TruthfulQA_EvidenceFree":
                title += " [EVIDENCE-FREE]"
            with st.expander(title, expanded=(dname == "RAGTruth")):
                if dname == "TruthfulQA_EvidenceFree":
                    st.warning("Evidence-Free Evaluation: No retrieved passages exist; Phase 4 NLI skipped intentionally.")
                if dname == "FAVA" and db.get("raw_dataset_disposition"):
                    fd = db["raw_dataset_disposition"]
                    st.caption(f"FAVA Disposition: raw={fd.get('total_raw_records')}, factual_binary={fd.get('usable_binary_factual')}, excluded={fd.get('exclusion_reasons')}")

                ac = (db.get("architecture_comparison") or {}).get("architectures") or {}
                if ac:
                    a_rows = [{
                        "Architecture": av.get("architecture", ak),
                        "Status": av.get("status"),
                        "Acc": _na_num(av.get("accuracy"), 3),
                        "Macro F1": _na_num(av.get("macro_f1"), 3),
                        "Bal Acc": _na_num(av.get("balanced_accuracy"), 3),
                        "FPR": _na_num(av.get("fpr"), 3),
                        "FNR": _na_num(av.get("fnr"), 3),
                        "ROC-AUC": _na_num(av.get("roc_auc"), 3),
                        "Brier": _na_num(av.get("brier_score"), 4),
                        "ECE": _na_num(av.get("ece"), 4),
                        "Lat (ms)": _na_num(av.get("predict_latency_ms"), 2),
                    } for ak, av in ac.items()]
                    st.dataframe(pd.DataFrame(a_rows), use_container_width=True, hide_index=True)

                cal = (db.get("architecture_comparison") or {}).get("calibration_comparison") or {}
                if cal:
                    st.markdown("**Calibration Validation (Val & Untouched Test)**")
                    c_rows = []
                    for cname, cv in cal.items():
                        c_rows.append({
                            "Method": cname,
                            "Status / Slope Guard": cv.get("reason") or f"status={cv.get('status', 'completed')} (slope={cv.get('slope', 'N/A')})",
                            "Val Brier": _na_num((cv.get("val") or {}).get("brier_score"), 4),
                            "Test Brier": _na_num((cv.get("test") or {}).get("brier_score"), 4),
                            "Test ECE": _na_num((cv.get("test") or {}).get("ece"), 4),
                            "Test ROC-AUC": _na_num((cv.get("test") or {}).get("roc_auc"), 4),
                        })
                    st.dataframe(pd.DataFrame(c_rows), use_container_width=True, hide_index=True)

                fn_st = db.get("false_negative_study") or {}
                if fn_st.get("status") == "completed":
                    st.markdown("**RAGTruth False-Negative Investigation (Val-Only Threshold Selection)**")
                    p1m = (fn_st.get("test_default_strict_p1") or {}).get("metrics") or {}
                    bsm = (fn_st.get("test_validation_selected_policy") or {}).get("metrics") or {}
                    st.caption(
                        f"Val selected `{fn_st.get('selected_policy_from_val')}` (`tau={fn_st.get('selected_tau_from_val')}`) | "
                        f"Test P1 Strict: FNR=`{_na_num(p1m.get('fnr'))}`, FPR=`{_na_num(p1m.get('fpr'))}`, Macro-F1=`{_na_num(p1m.get('macro_f1'))}` | "
                        f"Test Val-Selected: FNR=`{_na_num(bsm.get('fnr'))}`, FPR=`{_na_num(bsm.get('fpr'))}`, Macro-F1=`{_na_num(bsm.get('macro_f1'))}`"
                    )

                ab = (db.get("ablation") or {}).get("experiments") or {}
                if ab:
                    inc = (db.get("ablation") or {}).get("incremental_gains") or {}
                    st.caption(f"Ablation Incremental Gains: `F-E={inc.get('F_minus_E_internal_on_evidence_nli')}`")

                tel = db.get("telemetry") or {}
                st.caption(
                    f"CPU Telemetry: Total=`{tel.get('total_elapsed_ms')}ms`, Warm=`{tel.get('warm_mean_record_ms')}ms/rec`, "
                    f"Peak tracemalloc=`{tel.get('peak_tracemalloc_mb')} MB`"
                )

    st.subheader("5. Architecture Decision Summary")
    dec_rows = _compute_architecture_decision_rows(active)
    st.dataframe(pd.DataFrame(dec_rows), use_container_width=True, hide_index=True)

    st.subheader("6. Export Phase 8.2 Validation Reports")
    exp_id = str(active.get("experiment_id", "phase8_2"))
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.download_button("📦 JSON", data=json.dumps(active, indent=2, default=str), file_name=f"{exp_id}.json", mime="application/json", key="rd_p82_dl_json")
    with d2:
        st.download_button("📊 CSV Tables", data=export_phase8_2_csv(active), file_name=f"{exp_id}_metrics.csv", mime="text/csv", key="rd_p82_dl_csv")
    with d3:
        st.download_button("📄 20-Sec Markdown", data=build_phase8_2_markdown(active), file_name=f"{exp_id}_report.md", mime="text/markdown", key="rd_p82_dl_md")
    with d4:
        try:
            st.download_button("📑 PDF Report", data=build_phase8_2_pdf_bytes(build_phase8_2_markdown(active)), file_name=f"{exp_id}_report.pdf", mime="application/pdf", key="rd_p82_dl_pdf")
        except Exception as exc:
            st.warning(f"PDF export unavailable: {exc}")


def render_research_dashboard() -> None:
    """Render the dedicated Research Analytics Dashboard."""
    theme = get_theme()
    st.header("📊 Research Dashboard")
    st.caption("Evaluate FEVER & RAGTruth subsets separately, inspect Phase 6/8 ablations, and review Phase 8 research reports.")

    t_fever, t_rag, t_ablation, t_session, t_phase8 = st.tabs([
        "🧪 FEVER Benchmark",
        "🔍 RAGTruth Benchmark",
        "📈 Risk Ablation & Calibration",
        "⚡ Session Runs",
        "🔬 Phase 8 Research Suite",
    ])
    with t_fever:
        _render_fever_tab(theme)
    with t_rag:
        _render_ragtruth_tab(theme)
    with t_ablation:
        _render_ablation_tab(theme)
    with t_session:
        _render_session_tab(theme)
    with t_phase8:
        _render_phase8_tab(theme)
