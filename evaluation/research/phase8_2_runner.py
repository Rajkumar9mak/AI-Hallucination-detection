"""
Phase 8.2 Experimental Reliability & Independent Validation Runner.

Orchestrates zero-leakage staged CPU evaluations preserving all earlier Phase 8
and Phase 8.1 artifacts under ``data/results/research/``:
  1. Independent RAGTruth QA Retrieval Leakage Audit & Benchmark (BM25 / Dense / Hybrid / Hybrid+Rerank)
  2. Staged RAGTruth Verification (group-isolated 60/20/20 split, F/E ablations,
     Architecture A vs B vs C comparison, validation-only FN threshold study, calibration comparison,
     1,000-resample grouped bootstrap CIs & McNemar tests)
  3. Full FAVA (all 460 raw -> 391 binary factual + preserved subjective/unverifiable breakdown)
  4. Full TruthfulQA (all 790 questions / 1,580 grouped evidence-free statements)
  5. Honest FEVER Resource Audit (9,999 paper_dev + wiki-pages.zip check + inline subset diagnostic)
  6. Cross-Dataset Transfer (evidence-grounded vs evidence-free clearly separated)
"""

from collections import Counter
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import time
import tracemalloc
from typing import Any, Optional

from config.settings import DATA_DIR, get_config
from evaluation.research.ablation import evaluate_cross_validation_stability, run_ablation_configurations
from evaluation.research.architecture_comparison import (
    analyze_ragtruth_false_negatives,
    run_architecture_comparison,
)
from evaluation.research.baselines import run_baseline_suite
from evaluation.research.cross_dataset import evaluate_cross_dataset_transfer
from evaluation.research.dataset_adapters import load_and_adapt_dataset
from evaluation.research.dataset_registry import get_registered_dataset_info
from evaluation.research.dataset_validator import validate_dataset_quality
from evaluation.research.error_analysis import analyze_errors
from evaluation.research.evidence_mapping import (
    audit_ragtruth_retrieval_leakage,
    inspect_fever_evidence_mapping,
    run_independent_ragtruth_retrieval_benchmark,
)
from evaluation.research.metrics import compute_claim_level_suite, compute_classification_metrics
from evaluation.research.preprocessing import (
    assign_leakage_free_splits,
    prepare_records_with_signals,
    select_grouped_balanced_subset,
)
from evaluation.research.result_store import (
    RESEARCH_RESULTS_DIR,
    collect_environment_metadata,
    make_experiment_id,
    save_experiment_result,
)


def _save_enriched_checkpoint(path: Path, records: list[dict[str, Any]], telemetry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"records": records, "telemetry": telemetry}
    path.write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")


def _load_enriched_checkpoint(path: Path) -> Optional[dict[str, Any]]:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("records"), list):
            return data
    except Exception:
        return None
    return None


def _evaluate_binary_cohort(
    dataset_name: str,
    prep_result: dict[str, Any],
    random_state: int = 42,
    n_bootstrap: int = 1000,
    run_fn_study: bool = False,
) -> dict[str, Any]:
    """
    Run group-isolated 60/20/20 splits, baselines, A-G ablations, Architecture A/B/C
    comparison, calibration study, grouped bootstrap CIs, and error analysis on one dataset.
    """
    enriched = prep_result.get("records") or []
    labeled = [r for r in enriched if r.get("label") is not None]
    split_res = assign_leakage_free_splits(
        labeled,
        label_key="label",
        group_key="group_id",
        text_key="claim_text",
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        random_state=random_state,
    )
    train_r = split_res["train"]
    val_r = split_res["val"]
    test_r = split_res["test"]

    baselines = run_baseline_suite(train_r, val_r, test_r, random_state=random_state)
    ablation = run_ablation_configurations(
        dataset_name=dataset_name,
        train_records=train_r,
        val_records=val_r,
        test_records=test_r,
        split_strategy="group_aware_60_20_20",
        random_state=random_state,
    )
    arch_comp = run_architecture_comparison(
        train_records=train_r,
        val_records=val_r,
        test_records=test_r,
        n_bootstrap=n_bootstrap,
        random_state=random_state,
    )
    cv_stab = evaluate_cross_validation_stability(labeled, n_splits=3, random_state=random_state)
    claim_suite = compute_claim_level_suite(enriched)

    # Fine-grained label & verdict distribution inspection
    verdict_dist = Counter(str(r.get("predicted_verdict") or "Unknown") for r in enriched)
    task_dist = Counter(str(r.get("task") or "General") for r in enriched if r.get("task"))
    cat_dist = Counter(
        cat
        for r in enriched
        for cat in (r.get("fine_grained_categories") or [])
    )

    # Error analysis using Architecture A (when NLI active) or B (evidence-free) / C
    err_scores = None
    for cand_key in ("A_evidence_first_val_tuned", "B_heuristic_default", "C_ml_logreg_uncalibrated"):
        cand = (arch_comp.get("architectures") or {}).get(cand_key) or {}
        if cand.get("status") == "completed" and cand.get("test_scores"):
            err_scores = cand["test_scores"]
            break
    if err_scores is None:
        err_scores = [float(r.get("heuristic_raw_score", 0.5)) for r in test_r]
    error_analysis = analyze_errors(test_r, err_scores, threshold=0.5)

    out: dict[str, Any] = {
        "status": "completed",
        "dataset": dataset_name,
        "telemetry": prep_result.get("telemetry", {}),
        "split_metadata": split_res.get("metadata", {}),
        "split_sizes": {
            "total_prepared": len(enriched),
            "labeled_binary": len(labeled),
            "train": len(train_r),
            "val": len(val_r),
            "test": len(test_r),
        },
        "distributions": {
            "predicted_verdicts": dict(verdict_dist),
            "tasks": dict(task_dist),
            "fine_grained_categories": dict(cat_dist),
        },
        "claim_verification_suite": claim_suite,
        "baselines": baselines,
        "ablation": ablation,
        "architecture_comparison": arch_comp,
        "cross_validation": cv_stab,
        "error_analysis": error_analysis,
        "_splits_for_transfer": {
            "train": train_r,
            "val": val_r,
            "test": test_r,
            "evidence_mode": "evidence_free" if all(r.get("is_evidence_free") for r in labeled) else "evidence_grounded",
        },
    }
    if run_fn_study:
        out["false_negative_study"] = analyze_ragtruth_false_negatives(val_r, test_r)
    return out


def _evaluate_fever_inline_and_corpus_audit(
    nli_model: str,
    enable_internal_signals: bool,
) -> dict[str, Any]:
    """
    Inspect the official 9,999-row FEVER `paper_dev.jsonl`, record the documented
    `wiki-pages.zip` (1.71 GB) resource audit, and separately evaluate the inline-grounded
    `data/datasets/fever_subset.jsonl` diagnostic file (preserving 3-class NEI semantics).
    """
    full_info = get_registered_dataset_info("fever")
    full_adapted = load_and_adapt_dataset("fever")
    full_recs = full_adapted.get("records") or []
    mapping_audit = inspect_fever_evidence_mapping(full_recs)

    corpus_audit = {
        "official_paper_dev_path": full_info.get("resolved_path"),
        "official_paper_dev_records": full_adapted.get("total_raw_records", 0),
        "official_usable_3class": full_adapted.get("usable_records", 0),
        "official_label_distribution": full_adapted.get("original_label_distribution", {}),
        "wikipedia_dump_url": "https://fever.ai/download/fever/wiki-pages.zip",
        "wikipedia_dump_bytes": 1713485474,
        "wikipedia_dump_gb": 1.60,  # 1,713,485,474 / 1024^3 = 1.60 GiB (1.71 GB decimal)
        "wikipedia_uncompressed_est_gb": 5.0,
        "corpus_acquired": False,
        "decision": "documented_resource_constraint",
        "justification": (
            "Official FEVER Wikipedia dump (wiki-pages.zip, 1,713,485,474 bytes / ~5+ GB uncompressed, "
            "~5.4M pages) was NOT downloaded because CPU host has ~1.67 GB typical available RAM and slow transfer rate; "
            "full 9,999-row chunk retrieval and evidence verification cannot run without fabricating Wikipedia passages."
        ),
        "evidence_mapping_audit": mapping_audit,
    }

    # Evaluate inline-grounded diagnostic file separately
    inline_path = DATA_DIR / "datasets" / "fever_subset.jsonl"
    inline_report: dict[str, Any] = {"status": "missing_dataset", "path": str(inline_path)}
    if inline_path.exists():
        adapted_sub = load_and_adapt_dataset("fever", data_path=inline_path)
        sub_recs = adapted_sub.get("records") or []
        prep = prepare_records_with_signals(
            sub_recs,
            nli_model_name=nli_model,
            nli_device="cpu",
            allow_nli_fallback=False,
            enable_internal_signals=enable_internal_signals,
        )
        enriched = prep.get("records") or []
        verdict_map_3class = Counter()
        three_class_correct = 0
        three_class_total = 0
        for r in enriched:
            orig = str(r.get("original_label") or "")
            pred_v = str(r.get("predicted_verdict") or "")
            verdict_map_3class[(orig, pred_v)] += 1
            if orig == "SUPPORTS":
                three_class_total += 1
                if pred_v == "Supported":
                    three_class_correct += 1
            elif orig == "REFUTES":
                three_class_total += 1
                if pred_v == "Contradicted":
                    three_class_correct += 1
            elif orig == "NOT ENOUGH INFO":
                three_class_total += 1
                if pred_v in ("Insufficient Evidence", "Not Verifiable"):
                    three_class_correct += 1

        bin_recs = [r for r in enriched if r.get("label") in (0, 1)]
        bin_metrics = None
        if bin_recs and len({r["label"] for r in bin_recs}) >= 2:
            scores = [1.0 if r.get("predicted_verdict") == "Contradicted" else float(r.get("nli_contradiction", 0.0)) for r in bin_recs]
            bin_metrics = compute_classification_metrics([int(r["label"]) for r in bin_recs], scores, threshold=0.5)

        inline_report = {
            "status": "completed",
            "category_note": "SMALL DIAGNOSTIC INLINE-GROUNDED SUBSET (n=10 raw / 7 binary) — NOT FULL FEVER",
            "path": str(inline_path),
            "raw_records": adapted_sub.get("total_raw_records", 0),
            "original_label_distribution": adapted_sub.get("original_label_distribution", {}),
            "three_class_exact_mapping_accuracy": (
                round(three_class_correct / three_class_total, 4) if three_class_total else None
            ),
            "three_class_confusion": {f"{k[0]} -> {k[1]}": v for k, v in verdict_map_3class.items()},
            "binary_subset_metrics": bin_metrics,
            "telemetry": prep.get("telemetry", {}),
        }

    return {
        "status": "completed",
        "corpus_audit": corpus_audit,
        "inline_diagnostic_subset": inline_report,
    }


def run_phase8_2_validation(
    ragtruth_max_records: int = 300,
    ragtruth_retrieval_queries: int = 400,
    fava_max_records: Optional[int] = None,
    truthfulqa_max_records: Optional[int] = None,
    enable_internal_signals: bool = True,
    n_bootstrap: int = 1000,
    random_state: int = 42,
    results_dir: Optional[Path] = None,
    checkpoint_dir: Optional[Path] = None,
    reuse_enriched_checkpoints: bool = True,
) -> dict[str, Any]:
    """
    Execute the complete Phase 8.2 Experimental Reliability & Independent Validation suite.
    """
    t_all = time.perf_counter()
    cfg = get_config()
    nli_model = cfg.verification.nli_model
    out_dir = Path(results_dir) if results_dir else RESEARCH_RESULTS_DIR
    ckpt_root = Path(checkpoint_dir) if checkpoint_dir else (out_dir / "checkpoints_p82")
    ckpt_root.mkdir(parents=True, exist_ok=True)

    exp_id = make_experiment_id("phase8_2")
    dataset_validation = {
        k: validate_dataset_quality(k, save_report=False)
        for k in ("ragtruth", "fever", "fava", "truthfulqa")
    }

    # ------------------------------------------------------------------
    # 1. Load datasets (full metadata + raw audits)
    # ------------------------------------------------------------------
    rt_full = load_and_adapt_dataset("ragtruth")
    rt_records = rt_full.get("records") or []

    # ------------------------------------------------------------------
    # 2. Priority 1: Leakage Audit + Independent Zero-Leakage Retrieval Benchmark
    # ------------------------------------------------------------------
    leakage_audit = audit_ragtruth_retrieval_leakage(rt_records, legacy_window=500)
    independent_retrieval = run_independent_ragtruth_retrieval_benchmark(
        rt_records,
        max_queries=ragtruth_retrieval_queries,
        chunk_size=600,
        chunk_overlap=80,
        top_k=5,
    )
    gc.collect()

    # ------------------------------------------------------------------
    # 3. Priority 2: Staged Whole-Group RAGTruth Verification (100 -> 300/500)
    # ------------------------------------------------------------------
    rt_cohort = select_grouped_balanced_subset(
        rt_records, max_records=ragtruth_max_records, group_key="group_id", label_key="binary_label", seed=random_state
    )
    rt_enriched_ckpt = ckpt_root / f"ragtruth_enriched_{len(rt_cohort)}.json"
    rt_pass1_ckpt = ckpt_root / "ragtruth_pass1_cache.jsonl"
    rt_prep = _load_enriched_checkpoint(rt_enriched_ckpt) if reuse_enriched_checkpoints else None
    if rt_prep is None:
        rt_prep = prepare_records_with_signals(
            rt_cohort,
            nli_model_name=nli_model,
            nli_device="cpu",
            allow_nli_fallback=False,
            enable_internal_signals=enable_internal_signals,
            checkpoint_path=rt_pass1_ckpt,
            checkpoint_interval=25,
            unload_between_passes=True,
        )
        _save_enriched_checkpoint(rt_enriched_ckpt, rt_prep["records"], rt_prep["telemetry"])
    gc.collect()

    ragtruth_eval = _evaluate_binary_cohort(
        "RAGTruth",
        rt_prep,
        random_state=random_state,
        n_bootstrap=n_bootstrap,
        run_fn_study=True,
    )
    ragtruth_eval["cohort_sampling"] = {
        "full_dataset_records": rt_full.get("total_raw_records"),
        "full_dataset_usable": rt_full.get("usable_records"),
        "selected_whole_group_records": len(rt_cohort),
        "unique_source_groups_selected": len({str(r.get("group_id")) for r in rt_cohort}),
    }

    # ------------------------------------------------------------------
    # 4. Priority 4A: Full FAVA (all 460 raw -> 391 binary + preserved excluded)
    # ------------------------------------------------------------------
    fava_full = load_and_adapt_dataset("fava", max_samples=fava_max_records)
    fava_recs = fava_full.get("records") or []
    fava_ckpt = ckpt_root / f"fava_enriched_{len(fava_recs)}.json"
    fava_prep = _load_enriched_checkpoint(fava_ckpt) if reuse_enriched_checkpoints else None
    if fava_prep is None:
        fava_prep = prepare_records_with_signals(
            fava_recs,
            nli_model_name=nli_model,
            nli_device="cpu",
            allow_nli_fallback=False,
            enable_internal_signals=enable_internal_signals,
            unload_between_passes=True,
        )
        _save_enriched_checkpoint(fava_ckpt, fava_prep["records"], fava_prep["telemetry"])
    gc.collect()

    fava_eval = _evaluate_binary_cohort(
        "FAVA",
        fava_prep,
        random_state=random_state,
        n_bootstrap=n_bootstrap,
        run_fn_study=False,
    )
    fava_eval["raw_dataset_disposition"] = {
        "total_raw_records": fava_full.get("total_raw_records"),
        "usable_binary_factual": fava_full.get("usable_records"),
        "excluded_non_binary": fava_full.get("excluded_records"),
        "exclusion_reasons": fava_full.get("exclusion_reasons"),
        "original_label_distribution": fava_full.get("original_label_distribution"),
        "fine_grained_note": (
            "FAVA `subjective` and `unverifiable` records are excluded from binary factual hallucination "
            "labels and reported separately so subjective opinion is never conflated with factual contradiction."
        ),
    }

    # ------------------------------------------------------------------
    # 5. Priority 4B: Full TruthfulQA (790 questions / 1,580 grouped statements)
    # ------------------------------------------------------------------
    tqa_full = load_and_adapt_dataset("truthfulqa", max_samples=truthfulqa_max_records)
    tqa_recs = tqa_full.get("records") or []
    tqa_ckpt = ckpt_root / f"truthfulqa_enriched_{len(tqa_recs)}.json"
    tqa_prep = _load_enriched_checkpoint(tqa_ckpt) if reuse_enriched_checkpoints else None
    if tqa_prep is None:
        tqa_prep = prepare_records_with_signals(
            tqa_recs,
            nli_model_name=nli_model,
            nli_device="cpu",
            allow_nli_fallback=False,
            enable_internal_signals=enable_internal_signals,
            unload_between_passes=True,
        )
        _save_enriched_checkpoint(tqa_ckpt, tqa_prep["records"], tqa_prep["telemetry"])
    gc.collect()

    tqa_eval = _evaluate_binary_cohort(
        "TruthfulQA_EvidenceFree",
        tqa_prep,
        random_state=random_state,
        n_bootstrap=n_bootstrap,
        run_fn_study=False,
    )
    tqa_eval["raw_dataset_disposition"] = {
        "total_raw_questions": tqa_full.get("total_raw_records"),
        "usable_paired_statements": tqa_full.get("usable_records"),
        "unique_question_groups": len({str(r.get("group_id")) for r in tqa_recs}),
        "evidence_mode": "evidence_free",
        "scientific_boundary": (
            "TruthfulQA has no retrieved evidence passages; Phase 4 NLI is skipped cleanly. "
            "Evaluates Phase 5 causal-LM perplexity/entropy/hidden-state uncertainty signals alone "
            "against majority/random baselines without ever blending with evidence-grounded RAG metrics."
        ),
    }

    # ------------------------------------------------------------------
    # 6. Priority 3: Honest FEVER Corpus Audit + Inline Diagnostic Subset
    # ------------------------------------------------------------------
    fever_eval = _evaluate_fever_inline_and_corpus_audit(nli_model, enable_internal_signals)

    # ------------------------------------------------------------------
    # 7. Cross-Dataset Generalization (keeps evidence modes explicit)
    # ------------------------------------------------------------------
    transfer_input = {
        "RAGTruth": ragtruth_eval.pop("_splits_for_transfer"),
        "FAVA": fava_eval.pop("_splits_for_transfer"),
        "TruthfulQA_EvidenceFree": tqa_eval.pop("_splits_for_transfer"),
    }
    cross_dataset = evaluate_cross_dataset_transfer(transfer_input, random_state=random_state)

    total_wall_s = round(time.perf_counter() - t_all, 2)
    payload: dict[str, Any] = {
        "experiment_id": exp_id,
        "phase": "phase8_2",
        "experiment_category": "real_benchmark",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_wall_seconds": total_wall_s,
        "config": {
            "ragtruth_max_records": len(rt_cohort),
            "ragtruth_retrieval_queries": ragtruth_retrieval_queries,
            "fava_max_records": fava_max_records,
            "truthfulqa_max_records": truthfulqa_max_records,
            "enable_internal_signals": enable_internal_signals,
            "n_bootstrap": n_bootstrap,
            "split_ratios": {"train": 0.6, "val": 0.2, "test": 0.2},
            "random_state": random_state,
            "nli_model": nli_model,
            "internal_signal_model": cfg.internal_signals.model_name,
        },
        "environment": collect_environment_metadata(),
        "dataset_validation": dataset_validation,
        "retrieval_leakage_audit": leakage_audit,
        "independent_ragtruth_retrieval": independent_retrieval,
        "fever_audit_and_grounded": fever_eval,
        "datasets": {
            "RAGTruth": ragtruth_eval,
            "FAVA": fava_eval,
            "TruthfulQA_EvidenceFree": tqa_eval,
        },
        "cross_dataset": cross_dataset,
    }

    saved_json = save_experiment_result(payload, results_dir=out_dir)
    payload["saved_json_path"] = str(saved_json)
    return payload
