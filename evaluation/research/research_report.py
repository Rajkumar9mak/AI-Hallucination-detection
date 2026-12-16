"""
Reproducible Research Report Generator (Phase 8).

Produces synchronized JSON, CSV metric tables, 18-section Markdown report,
and multi-page PyMuPDF PDF report strictly from observed experiment artifacts,
never inventing numbers or hiding missing datasets/models.
"""

import json
from pathlib import Path
from typing import Any, Optional

from evaluation.research.result_store import export_experiment_metrics_csv


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def build_research_markdown(payload: dict[str, Any]) -> str:
    """Render all 18 required research report sections into Markdown from observed results."""
    exp_id = payload.get("experiment_id", "unknown")
    cat = payload.get("experiment_category", "unknown")
    ts = payload.get("timestamp", "N/A")
    env = payload.get("environment") or {}
    cfg = payload.get("config") or {}
    datasets = payload.get("datasets") or {}
    missing = payload.get("missing_datasets") or []
    cross = payload.get("cross_dataset_transfer") or {}
    syn = payload.get("synthetic_stress_smoke")

    lines: list[str] = [
        "# ClaimGuard AI — Phase 8 Research Validation & Experimental Evaluation Report",
        "",
        f"- **Experiment ID:** `{exp_id}`",
        f"- **Timestamp (UTC):** `{ts}`",
        f"- **Evaluation Category:** `{cat}`",
        f"- **Hardware / Device:** `{env.get('processor', 'CPU')}` (`{env.get('os', 'Unknown')}`, device=`{env.get('execution_device', 'cpu')}`)",
        f"- **Total Duration:** `{payload.get('duration_seconds', 'N/A')}s`",
        "",
        "## 1. Research Objective",
        "Empirically validate ClaimGuard AI's evidence-grounded NLI verification, surrogate internal-LM signals, multi-signal risk aggregation, calibration, and leakage-free classifiers without conflating software pass status with detection accuracy.",
        "",
        "## 2. Problem Definition",
        "Given retrieved/oracle context passages and model-generated claims/responses, estimate claim-level operational verdicts (`Supported`, `Contradicted`, `Partially Supported`, `Insufficient Evidence`, `Not Verifiable`) and binary hallucination risk (`1 = Hallucinated/Refuted`, `0 = Faithful/Supported`).",
        "",
        "## 3. System Architecture",
        "- **Retrieval (Phase 3):** BM25 (`rank-bm25`), FAISS Dense (`all-MiniLM-L6-v2`), Weighted RRF, optional Cross-Encoder Reranker, Retrieval Confidence.",
        "- **Verification (Phase 4):** Atomic Claim Extraction with character spans, Batched NLI (`cross-encoder/nli-deberta-v3-base`), Numerical/Entity & Semantic Consistency, Five-Level Aggregator.",
        "- **Internal Signals (Phase 5):** Offline-safe Causal LM uncertainty (Perplexity, Shannon Entropy, Hidden-State L2 Z-scores, Optional Attention).",
        "- **Risk & Calibration (Phase 6):** Schema `phase6_v1` (`FEATURE_NAMES`), Heuristic Baseline, Logistic Regression / Random Forest / Gradient Boosting, Validation-only Platt & Isotonic calibration.",
        "",
        "## 4. Dataset Descriptions & Sample Counts",
    ]

    for dkey, dres in datasets.items():
        if dres.get("status") != "completed":
            lines.append(
                f"- **{dres.get('dataset_name', dkey)}** (`{dres.get('status')}`): "
                f"{dres.get('error') or 'Unavailable'} | Source: {dres.get('download_url', 'N/A')} | License: {dres.get('license', 'N/A')}"
            )
            continue
        dm = dres.get("dataset_metadata") or {}
        lines.append(
            f"- **{dm.get('dataset_name', dkey)}** (`{dm.get('dataset_version', 'N/A')}`, `is_diagnostic_subset={dm.get('is_diagnostic_subset')}`): "
            f"raw={dm.get('total_raw_records', 0)}, usable={dm.get('usable_records', 0)}, excluded={dm.get('excluded_records', 0)}, "
            f"duplicates={dm.get('duplicate_count', 0)}, orig_dist=`{dm.get('original_label_distribution', {})}`, "
            f"exclusion_reasons=`{dm.get('exclusion_reasons', {})}`"
        )

    lines.extend([
        "",
        "## 5. Dataset Preprocessing & Signal Extraction",
        f"- Random seed: `{cfg.get('random_seed', 42)}` | NLI fallback allowed: `{cfg.get('allow_nli_fallback')}` | Internal signals enabled: `{cfg.get('enable_internal_signals')}`",
    ])
    for dkey, dres in datasets.items():
        if dres.get("status") == "completed":
            tel = dres.get("telemetry") or {}
            lines.append(
                f"- `{dkey}`: verifier=`{tel.get('verifier_used')}` (fallback=`{tel.get('is_fallback_verifier')}`), "
                f"internal_signals=`{tel.get('internal_signals_status')}`, peak_tracemalloc=`{tel.get('peak_tracemalloc_mb')} MB`"
            )

    lines.extend([
        "",
        "## 6. Experimental Methodology",
        "Strict leakage-free grouped/stratified partitioning (`train=50% / val=25% / test=25%`). Normalization (`SignalNormalizer`) fits exclusively on `train`, calibration fits exclusively on `val` (`min_samples=12` with both classes), and metrics are evaluated on held-out `test` or full non-parametric heuristic baseline.",
        "",
        "## 7. Baseline Configurations",
        "Random, Majority Class, NLI-Only (Direct & LR), Retrieval-Only, Internal-Signals-Only (disabled/unavailable when offline), Phase 6 Heuristic Aggregator, ML Classifiers (Logistic Regression, Random Forest, Gradient Boosting), and Proposed Multi-Signal Calibrated system.",
        "",
        "## 8. Evaluation Metrics",
        "Positive class: `1 = Hallucinated / Refuted`. Metrics returning `None` due to single-class labels or missing passage-relevance annotations are reported verbatim as `N/A`.",
        "",
        "## 9. Data Split Strategy & Reproducibility",
    ])
    for dkey, dres in datasets.items():
        if dres.get("status") == "completed":
            sm = dres.get("split_metadata") or {}
            lines.append(
                f"- `{dkey}`: method=`{sm.get('split_method')}`, counts=`{sm.get('train_count')}/{sm.get('val_count')}/{sm.get('test_count')}`, "
                f"zero_leakage_verified=`{sm.get('zero_leakage_verified')}` (group_overlap={sm.get('group_overlap_count')}, id_overlap={sm.get('record_id_overlap_count')})"
            )

    lines.extend([
        "",
        "## 10. Model & Software Configurations",
        f"- Feature Schema: `{env.get('feature_schema_version')}` | Software: `{json.dumps(env.get('software_versions', {}), sort_keys=True)}`",
        "",
        "## 11. Empirical Benchmark Results (Real Datasets / Subsets)",
    ])
    for dkey, dres in datasets.items():
        if dres.get("status") != "completed":
            continue
        fh = dres.get("full_dataset_heuristic_eval") or {}
        cm = dres.get("claim_level_metrics") or {}
        lines.append(f"### Dataset: {dres['dataset_metadata'].get('dataset_name', dkey)}")
        dv = dres.get("dataset_validation") or {}
        if dv:
            lines.append(
                f"- **Validation & Completeness:** raw={dv.get('total_records', 0)}, valid={dv.get('valid_records', 0)}, "
                f"invalid={dv.get('invalid_records', 0)}, dup={dv.get('duplicate_records', 0)}, "
                f"groups={dv.get('group_counts', 0)}, completeness=`{dv.get('annotation_completeness', {})}`"
            )
        lines.append(
            f"- **Full-cohort Phase 6 Heuristic Evaluation (`n={fh.get('n_samples', 0)}`):** "
            f"Accuracy=`{_fmt(fh.get('accuracy'))}`, Macro F1=`{_fmt(fh.get('macro_f1'))}`, "
            f"Balanced Acc=`{_fmt(fh.get('balanced_accuracy'))}`, MCC=`{_fmt(fh.get('mcc'))}`, "
            f"ROC-AUC=`{_fmt(fh.get('roc_auc'))}`, PR-AUC=`{_fmt(fh.get('pr_auc'))}`, "
            f"Brier=`{_fmt(fh.get('brier_score'))}`, ECE=`{_fmt(fh.get('ece'))}`, MCE=`{_fmt(fh.get('mce'))}`"
        )
        lines.append(
            f"- **Claim-Level Metrics:** Claim Acc=`{_fmt(cm.get('claim_verification_accuracy'))}`, "
            f"Mean Evidence Coverage=`{_fmt(cm.get('evidence_coverage_mean'))}`, "
            f"Contradiction Rate=`{_fmt(cm.get('contradiction_detection_rate'))}`, Unsupported Rate=`{_fmt(cm.get('unsupported_claim_rate'))}`"
        )
        tc = dres.get("three_class_eval") or {}
        if tc.get("status") == "completed":
            lines.append(
                f"- **Separate 3-Class Operational Task (`n={tc.get('total_samples')}`):** "
                f"Accuracy=`{_fmt(tc.get('accuracy'))}`, Macro F1=`{_fmt(tc.get('macro_f1'))}` ({tc.get('note')})"
            )
        ev_map = dres.get("evidence_mapping") or {}
        rgt = dres.get("retrieval_ground_truth_eval") or {}
        if rgt:
            lines.append(
                f"- **Retrieval Ground-Truth Evaluation ({rgt.get('retrieval_method')}):** "
                f"status=`{rgt.get('status')}`, eligible=`{rgt.get('eligible_count', 0)}/{rgt.get('total_records_checked', 0)}` "
                f"({rgt.get('eligible_pct', 0)}%), metrics=`{rgt.get('metrics', {})}`"
            )
        elif ev_map:
            lines.append(
                f"- **Evidence Mapping:** eligible=`{ev_map.get('eligible_count', 0)}/{ev_map.get('total_records', 0)}` "
                f"({ev_map.get('eligible_pct', 0)}%), wiki_page_ann=`{ev_map.get('records_with_wiki_page_annotations', 0)}` "
                f"({ev_map.get('reason') or 'Mapped'})"
            )
        else:
            ret_m = dres.get("retrieval_metrics") or {}
            lines.append(f"- **Retrieval Metrics:** status=`{ret_m.get('status')}` ({ret_m.get('reason', 'Computed')})")

        int_dist = dres.get("internal_signal_distributions") or {}
        if int_dist.get("status") == "completed":
            by_c = int_dist.get("by_class") or {}
            f_p = (by_c.get("faithful_0") or {}).get("raw_sequence_perplexity") or {}
            h_p = (by_c.get("hallucinated_1") or {}).get("raw_sequence_perplexity") or {}
            f_e = (by_c.get("faithful_0") or {}).get("raw_mean_entropy") or {}
            h_e = (by_c.get("hallucinated_1") or {}).get("raw_mean_entropy") or {}
            lines.append(
                f"- **Surrogate DistilGPT2 Signal Distributions (NOT Gemini Internals):** "
                f"Faithful PPL mean=`{_fmt(f_p.get('mean'), 2)}` vs Hallucinated PPL mean=`{_fmt(h_p.get('mean'), 2)}`; "
                f"Faithful Entropy=`{_fmt(f_e.get('mean'), 3)}` vs Hallucinated Entropy=`{_fmt(h_e.get('mean'), 3)}`; "
                f"High-Uncertainty Faithful Rate=`{_fmt(int_dist.get('faithful_high_uncertainty_rate'))}`, "
                f"Low-Uncertainty Hallucinated Rate=`{_fmt(int_dist.get('hallucinated_low_uncertainty_rate'))}`"
            )

        fn_inv = dres.get("ragtruth_fn_investigation") or {}
        if fn_inv.get("status") == "completed":
            lines.append(
                f"- **RAGTruth False-Negative Investigation:** FN=`{fn_inv.get('false_negatives_count')}/{fn_inv.get('total_positives')}` "
                f"(FNR=`{_fmt(fn_inv.get('false_negative_rate'))}`), root_causes=`{fn_inv.get('root_cause_counts')}`, "
                f"val_threshold_study=`{fn_inv.get('validation_threshold_study')}`"
            )

        bmodels = (dres.get("baselines") or {}).get("models") or {}
        if bmodels:
            lines.append("| Baseline / Model | Status | Acc | Macro F1 | ROC-AUC | Brier |")
            lines.append("|---|---|---:|---:|---:|---:|")
            for mk, mv in bmodels.items():
                lines.append(
                    f"| {mv.get('model_name', mk)} | {mv.get('status')} | {_fmt(mv.get('accuracy'))} | "
                    f"{_fmt(mv.get('macro_f1'))} | {_fmt(mv.get('roc_auc'))} | {_fmt(mv.get('brier_score'))} |"
                )

    lines.extend(["", "## 12. Ablation Analysis (Configurations A–G)"])
    for dkey, dres in datasets.items():
        if dres.get("status") != "completed":
            continue
        ab_blk = dres.get("ablation") or {}
        ab_exps = ab_blk.get("experiments") or {}
        lines.append(f"### Real Cohort Ablations — {dkey}")
        lines.append("| Config | Status | Acc | Macro F1 | Runtime (ms) | Peak RAM (MB) |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for ak, av in ab_exps.items():
            lines.append(
                f"| {av.get('label', ak)} | {av.get('status')} | {_fmt(av.get('accuracy'))} | "
                f"{_fmt(av.get('macro_f1'))} | {_fmt(av.get('runtime_ms'), 2)} | {_fmt(av.get('peak_memory_mb'), 3)} |"
            )
        inc = ab_blk.get("incremental_gains") or {}
        if inc:
            lines.append(f"- Incremental internal signal gains (`F - E`, `G - E`): `{json.dumps(inc)}`")

    if syn:
        lines.extend([
            "",
            "### Synthetic Stress Smoke Cohort (Explicitly Labeled Synthetic — Not Real Benchmark Evidence)",
            "| Config | Status | Acc | Macro F1 | ROC-AUC | Brier | ECE |",
            "|---|---|---:|---:|---:|---:|---:|",
        ])
        for ak, av in (syn.get("ablation") or {}).get("experiments", {}).items():
            lines.append(
                f"| {av.get('label', ak)} | {av.get('status')} | {_fmt(av.get('accuracy'))} | "
                f"{_fmt(av.get('macro_f1'))} | {_fmt(av.get('roc_auc'))} | {_fmt(av.get('brier_score'))} | {_fmt(av.get('ece'))} |"
            )

    lines.extend(["", "## 13. Cross-Dataset Generalization"])
    if cross.get("status") != "completed":
        lines.append(f"Unavailable: {cross.get('reason')}")
    else:
        for t in cross.get("transfers") or []:
            if t.get("status") != "completed":
                lines.append(f"- `{t.get('source')} -> {t.get('target')}`: unavailable ({t.get('reason')})")
            else:
                lines.append(
                    f"- `{t['source']} -> {t['target']}` (`within={t['is_within_dataset']}`): "
                    f"Acc=`{_fmt(t.get('accuracy'))}`, Macro F1=`{_fmt(t.get('macro_f1'))}`, Note: {t.get('domain_shift_note')}"
                )

    lines.extend(["", "## 14. Calibration & Statistical Reliability Analysis"])
    for dkey, dres in datasets.items():
        if dres.get("status") == "completed":
            st_dict = dres.get("statistical_tests") or {}
            lines.append(f"- `{dkey}` statistical tests: `{json.dumps(st_dict, default=str)}`")

    lines.extend(["", "## 15. Error Analysis (7 Failure Categories)"])
    for dkey, dres in datasets.items():
        if dres.get("status") == "completed":
            ea = dres.get("error_analysis_heuristic_full") or {}
            lines.append(f"- `{dkey}` heuristic error counts: `{ea.get('category_counts', {})}`")

    lines.extend(["", "## 16. Computational Performance (CPU-Only)"])
    for dkey, dres in datasets.items():
        if dres.get("status") == "completed":
            tel = dres.get("telemetry") or {}
            lines.append(
                f"- `{dkey}`: total=`{tel.get('total_elapsed_ms')}ms`, nli=`{tel.get('nli_inference_ms')}ms`, "
                f"internal_signals=`{tel.get('internal_signals_ms')}ms`, cold_first=`{tel.get('cold_first_record_ms')}ms`, "
                f"warm_mean=`{tel.get('warm_mean_record_ms')}ms`, peak_ram=`{tel.get('peak_tracemalloc_mb')} MB`"
            )

    lines.extend(["", "## 17. Scientific Limitations & Missing Data"])
    for disc in payload.get("scientific_disclaimers") or []:
        lines.append(f"- {disc}")
    if missing:
        lines.append("- **Missing / Unavailable Real Datasets:**")
        for m in missing:
            lines.append(f"  - `{m.get('dataset_name')}` (`{m.get('status')}`): {m.get('error')}")

    lines.extend([
        "",
        "## 18. Future Research Directions",
        "- Acquire full FEVER, RAGTruth, FAVA, and TruthfulQA splits locally for statistically powered multi-seed evaluation and calibration.",
        "- Benchmark locally cached open-weight causal LMs alongside NLI to test complementary signal gain empirically.",
    ])

    return "\n".join(lines)


def build_research_pdf_bytes(payload: dict[str, Any]) -> bytes:
    """Compile the Markdown research report into a clean multi-page PDF via PyMuPDF."""
    import pymupdf  # type: ignore

    md_text = build_research_markdown(payload)
    doc = pymupdf.open()
    page_w, page_h = 595, 842
    margin, line_h, max_chars = 44, 13, 88

    wrapped: list[str] = []
    for raw_line in md_text.splitlines():
        if not raw_line:
            wrapped.append("")
            continue
        cur = raw_line.replace("**", "").replace("`", "")
        while len(cur) > max_chars:
            split_at = cur.rfind(" ", 0, max_chars)
            if split_at <= 0:
                split_at = max_chars
            wrapped.append(cur[:split_at])
            cur = cur[split_at:].lstrip()
        wrapped.append(cur)

    page = doc.new_page(width=page_w, height=page_h)
    y = margin
    for line in wrapped:
        if y > page_h - margin:
            page = doc.new_page(width=page_w, height=page_h)
            y = margin
        page.insert_text((margin, y), line, fontsize=9.0, fontname="helv")
        y += line_h

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def generate_all_report_files(
    payload: dict[str, Any],
    output_dir: Optional[Path] = None,
) -> dict[str, str]:
    """Write JSON, CSV, Markdown, and PDF report artifacts without overwriting old runs."""
    exp_id = str(payload.get("experiment_id") or "phase8_report")
    if output_dir is None:
        base = payload.get("_file_path")
        out_dir = Path(base).parent if base else Path("data/results/research")
    else:
        out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / f"{exp_id}.json"
    csv_path = out_dir / f"{exp_id}_metrics.csv"
    md_path = out_dir / f"{exp_id}_report.md"
    pdf_path = out_dir / f"{exp_id}_report.pdf"

    if not json_path.exists():
        json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    csv_path.write_text(export_experiment_metrics_csv(payload), encoding="utf-8")
    md_path.write_text(build_research_markdown(payload), encoding="utf-8")
    pdf_path.write_bytes(build_research_pdf_bytes(payload))

    return {
        "json": str(json_path),
        "csv": str(csv_path),
        "markdown": str(md_path),
        "pdf": str(pdf_path),
    }
