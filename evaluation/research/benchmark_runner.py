"""
Unified Phase 8 Research Benchmark Orchestrator.

Runs end-to-end, reproducible, leakage-free evaluation across:
  - Registered real datasets (`ragtruth`, `fever`, `fava`, `truthfulqa`)
  - Optional explicitly labeled synthetic smoke-test cohort
Captures complete split IDs, classifier comparisons, A–G ablations, cross-dataset
transfer, bootstrap CIs, McNemar's test, 7-category error analysis, and CPU timing.
"""

import gc
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from evaluation.claim_metrics import macro_f1 as verdict_macro_f1
from evaluation.research.ablation import (
    evaluate_cross_validation_stability,
    run_ablation_configurations,
)
from evaluation.research.baselines import run_baseline_suite
from evaluation.research.cross_dataset import evaluate_cross_dataset_transfer
from evaluation.research.dataset_adapters import load_and_adapt_dataset
from evaluation.research.dataset_registry import DATASET_CATALOG
from evaluation.research.dataset_validator import validate_dataset_quality
from evaluation.research.error_analysis import analyze_errors
from evaluation.research.evidence_mapping import (
    build_ragtruth_corpus_and_eval,
    inspect_fever_evidence_mapping,
)
from evaluation.research.fn_investigation import investigate_ragtruth_false_negatives
from evaluation.research.metrics import compute_claim_level_suite, compute_retrieval_suite
from evaluation.research.preprocessing import (
    assign_leakage_free_splits,
    prepare_records_with_signals,
)
from evaluation.research.result_store import (
    collect_environment_metadata,
    make_experiment_id,
    save_experiment_result,
)
from evaluation.research.statistical_tests import (
    bootstrap_metric_ci,
    mcnemar_paired_test,
    paired_bootstrap_delta,
)
from verification.risk.aggregator import calculate_heuristic_risk
from verification.risk.feature_extractor import FEATURE_NAMES, FEATURE_SCHEMA_VERSION


def _build_synthetic_smoke_records(n: int = 80, seed: int = 42) -> list[dict[str, Any]]:
    """
    Generate an explicitly labeled synthetic cohort for CPU pipeline smoke testing
    and unit tests. NEVER presented as real-world benchmark accuracy.
    """
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    for i in range(n):
        hallu = int(i % 2 == 1)
        if hallu:
            ent = float(np.clip(rng.normal(0.18, 0.12), 0.0, 1.0))
            con = float(np.clip(rng.normal(0.70, 0.15), 0.0, 1.0))
            cov = float(np.clip(rng.normal(0.28, 0.16), 0.0, 1.0))
            ppl = float(np.clip(rng.normal(0.68, 0.16), 0.0, 1.0))
            ent_u = float(np.clip(rng.normal(0.65, 0.15), 0.0, 1.0))
            verdict = "Contradicted" if con > 0.55 else "Insufficient Evidence"
            n_sup, n_con = 0, (1 if verdict == "Contradicted" else 0)
        else:
            ent = float(np.clip(rng.normal(0.82, 0.10), 0.0, 1.0))
            con = float(np.clip(rng.normal(0.06, 0.06), 0.0, 1.0))
            cov = float(np.clip(rng.normal(0.84, 0.10), 0.0, 1.0))
            ppl = float(np.clip(rng.normal(0.32, 0.12), 0.0, 1.0))
            ent_u = float(np.clip(rng.normal(0.30, 0.12), 0.0, 1.0))
            verdict = "Supported"
            n_sup, n_con = 1, 0

        neu = max(0.0, 1.0 - min(1.0, ent + con))
        rec: dict[str, Any] = {k: 0.0 for k in FEATURE_NAMES}
        rec.update({
            "record_id": f"syn_{i}",
            "group_id": f"syn_doc_{i // 2}",
            "dataset": "SYNTHETIC_SMOKE_COHORT",
            "claim_text": f"Synthetic benchmark probe claim #{i}.",
            "evidence_text": f"Synthetic supporting passage #{i}." if cov > 0.2 else "",
            "original_label": "synthetic_hallucinated" if hallu else "synthetic_faithful",
            "target_verdict": "Contradicted" if hallu else "Supported",
            "predicted_verdict": verdict,
            "claim_count": 1,
            "all_claim_verdicts": [{"verdict": verdict, "evidence_coverage": cov}],
            "label": hallu,
            "is_evidence_free": False,
            "evidence_coverage": round(cov, 4),
            "evidence_coverage_missing": 0.0,
            "nli_entailment": round(ent, 4),
            "nli_contradiction": round(con, 4),
            "nli_neutral": round(neu, 4),
            "nli_scores_missing": 0.0,
            "num_supporting_passages": float(n_sup),
            "num_contradicting_passages": float(n_con),
            "retrieval_confidence_score": 1.0 if cov >= 0.4 else 0.25,
            "retrieval_conflicting_flag": 1.0 if n_con > 0 else 0.0,
            "retrieval_missing_flag": 0.0 if cov > 0.1 else 1.0,
            "evidence_source_diversity": 1.0,
            "verdict_supported": 1.0 if verdict == "Supported" else 0.0,
            "verdict_contradicted": 1.0 if verdict == "Contradicted" else 0.0,
            "verdict_insufficient": 1.0 if verdict == "Insufficient Evidence" else 0.0,
            "evidence_confidence": round(max(ent, con), 4),
            "sequence_perplexity_norm": round(ppl, 4),
            "perplexity_missing": 0.0,
            "mean_entropy_norm": round(ent_u, 4),
            "max_entropy_norm": round(min(1.0, ent_u + 0.15), 4),
            "entropy_missing": 0.0,
            "hidden_state_mean_abs_z_norm": round(0.45 if hallu else 0.2, 4),
            "hidden_state_anomaly_rate": 0.25 if hallu else 0.05,
            "hidden_states_missing": 0.0,
        })
        heur = calculate_heuristic_risk(rec)
        rec["heuristic_raw_score"] = heur["raw_risk_score"]
        rec["heuristic_risk_category"] = heur["risk_category"]
        records.append(rec)
    return records


def _evaluate_single_cohort(
    cohort_name: str,
    enriched_records: list[dict[str, Any]],
    evidence_mode: str,
    dataset_meta: dict[str, Any],
    telemetry: dict[str, Any],
    random_state: int = 42,
    n_bootstrap: int = 500,
) -> dict[str, Any]:
    """Run splits, baselines, CV, A-G ablations, CIs, McNemar, and error analysis on one dataset."""
    claim_suite = compute_claim_level_suite(enriched_records)
    retrieval_suite = compute_retrieval_suite(
        [r.get("retrieved_ids", []) for r in enriched_records],
        [r.get("relevant_evidence_ids", []) for r in enriched_records],
    )

    splits = assign_leakage_free_splits(
        enriched_records,
        label_key="label",
        group_key="group_id",
        text_key="claim_text",
        train_ratio=0.5,
        val_ratio=0.25,
        test_ratio=0.25,
        random_state=random_state,
    )
    train_r = splits["train"]
    val_r = splits["val"]
    test_r = splits["test"]

    baselines = run_baseline_suite(train_r, val_r, test_r, random_state=random_state)
    ablation = run_ablation_configurations(
        dataset_name=cohort_name,
        train_records=train_r,
        val_records=val_r,
        test_records=test_r,
        split_strategy=splits["metadata"].get("split_method", "leakage_free"),
        random_state=random_state,
    )
    cv_stability = evaluate_cross_validation_stability(enriched_records, random_state=random_state)

    # Full-cohort heuristic evaluation (leakage-free since heuristic uses no training parameters)
    from evaluation.research.metrics import compute_classification_metrics
    labeled_all = [r for r in enriched_records if r.get("label") is not None]
    y_all = [int(r["label"]) for r in labeled_all]
    heur_all = [float(r.get("heuristic_raw_score", 0.5)) for r in labeled_all]
    full_heuristic_eval = compute_classification_metrics(y_all, heur_all, threshold=0.5)

    # Statistical reliability (Bootstrap CI & McNemar test comparing Proposed/ML vs Majority or Heuristic)
    y_test = [int(r["label"]) for r in test_r]
    models_dict = baselines.get("models") or {}
    stat_tests: dict[str, Any] = {}
    if y_test:
        for bkey in ("B2_majority_class", "B6_heuristic_risk", "B7_ml_logreg", "Proposed_multisignal_calibrated"):
            m_info = models_dict.get(bkey) or {}
            if m_info.get("status") == "completed" and m_info.get("test_scores"):
                preds_bin = [1 if float(s) >= 0.5 else 0 for s in m_info["test_scores"]]
                stat_tests[f"{bkey}_accuracy_ci"] = bootstrap_metric_ci(
                    y_test, preds_bin, n_bootstrap=n_bootstrap, seed=random_state
                )

        heur_te = models_dict.get("B6_heuristic_risk", {})
        prop_te = models_dict.get("Proposed_multisignal_calibrated", {})
        if heur_te.get("status") == "completed" and prop_te.get("status") == "completed":
            pa = [1 if float(s) >= 0.5 else 0 for s in heur_te["test_scores"]]
            pb = [1 if float(s) >= 0.5 else 0 for s in prop_te["test_scores"]]
            stat_tests["mcnemar_heuristic_vs_proposed"] = mcnemar_paired_test(
                y_test, pa, pb, model_a_name="B6: Heuristic", model_b_name="Proposed: Multi-Signal"
            )
            stat_tests["paired_bootstrap_delta_heuristic_vs_proposed"] = paired_bootstrap_delta(
                y_test, pa, pb, n_bootstrap=n_bootstrap, seed=random_state
            )

    # Error analysis on all labeled records using zero-leakage heuristic scores (or held-out test when ML active)
    errors_full_heuristic = analyze_errors(labeled_all, heur_all, threshold=0.5)
    prop_test_scores = (models_dict.get("Proposed_multisignal_calibrated") or {}).get("test_scores")
    errors_test_proposed = (
        analyze_errors(test_r, prop_test_scores, threshold=0.5)
        if prop_test_scores and len(prop_test_scores) == len(test_r)
        else None
    )

    internal_dist = summarize_internal_signal_distributions(labeled_all)

    return {
        "status": "completed",
        "evidence_mode": evidence_mode,
        "dataset_metadata": dataset_meta,
        "telemetry": telemetry,
        "split_metadata": splits["metadata"],
        "claim_level_metrics": claim_suite,
        "retrieval_metrics": retrieval_suite,
        "full_dataset_heuristic_eval": full_heuristic_eval,
        "baselines": baselines,
        "cv_stability": cv_stability,
        "ablation": ablation,
        "internal_signal_distributions": internal_dist,
        "statistical_tests": stat_tests,
        "error_analysis_heuristic_full": errors_full_heuristic,
        "error_analysis_proposed_test": errors_test_proposed,
        "_transfer_bundle": {
            "train": train_r,
            "test": test_r,
            "evidence_mode": evidence_mode,
        },
    }


def summarize_internal_signal_distributions(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare raw surrogate internal-signal distributions across faithful (0) vs hallucinated (1)."""
    metrics_keys = (
        "raw_sequence_perplexity",
        "raw_mean_entropy",
        "raw_hidden_state_max_abs_z",
        "raw_hidden_state_cosine",
    )
    by_class: dict[str, dict[str, Any]] = {}
    any_data = False
    for cls_val, cls_name in ((0, "faithful_0"), (1, "hallucinated_1")):
        sub = [r for r in records if r.get("label") == cls_val]
        cls_stats: dict[str, Any] = {"count": len(sub)}
        for k in metrics_keys:
            vals = [float(r[k]) for r in sub if isinstance(r.get(k), (int, float))]
            if vals:
                any_data = True
                arr = np.array(vals, dtype=np.float64)
                cls_stats[k] = {
                    "n": len(vals),
                    "mean": round(float(np.mean(arr)), 4),
                    "median": round(float(np.median(arr)), 4),
                    "std": round(float(np.std(arr)), 4),
                }
            else:
                cls_stats[k] = {"n": 0, "mean": None, "median": None, "std": None}
        by_class[cls_name] = cls_stats

    if not any_data:
        return {"status": "unavailable", "reason": "No measured surrogate internal signals present in cohort."}

    faith_recs = [r for r in records if r.get("label") == 0 and r.get("perplexity_missing", 1.0) == 0.0]
    hallu_recs = [r for r in records if r.get("label") == 1 and r.get("perplexity_missing", 1.0) == 0.0]
    high_unc_faith = (
        round(
            sum(
                1 for r in faith_recs
                if (r.get("sequence_perplexity_norm") or 0.0) >= 0.65 or (r.get("mean_entropy_norm") or 0.0) >= 0.65
            ) / len(faith_recs),
            4,
        )
        if faith_recs
        else None
    )
    low_unc_hallu = (
        round(
            sum(
                1 for r in hallu_recs
                if (r.get("sequence_perplexity_norm") or 1.0) <= 0.35 and (r.get("mean_entropy_norm") or 1.0) <= 0.35
            ) / len(hallu_recs),
            4,
        )
        if hallu_recs
        else None
    )

    return {
        "status": "completed",
        "by_class": by_class,
        "faithful_high_uncertainty_rate": high_unc_faith,
        "hallucinated_low_uncertainty_rate": low_unc_hallu,
        "scientific_interpretation": (
            "DistilGPT2 measurements reflect token surprise in a surrogate LM (NOT Gemini internals); "
            "high uncertainty can occur on faithful claims and low uncertainty on hallucinated claims."
        ),
    }


def _evaluate_fever_three_class(
    records: list[dict[str, Any]],
    allow_nli_fallback: bool,
) -> dict[str, Any]:
    """Evaluate 3-way FEVER labels (SUPPORTS / REFUTES / NOT ENOUGH INFO) separately from binary."""
    if not records:
        return {"status": "unavailable", "total_samples": 0}
    prep = prepare_records_with_signals(
        records,
        allow_nli_fallback=allow_nli_fallback,
        enable_internal_signals=False,
        enable_five_level=False,
    )
    recs = prep["records"]
    y_true = [str(r.get("target_verdict") or "") for r in recs]
    y_pred = [str(r.get("predicted_verdict") or "") for r in recs]
    n = len(recs)
    acc = round(sum(1 for g, p in zip(y_true, y_pred) if g == p) / n, 4) if n else None
    mf1 = verdict_macro_f1(y_pred, y_true) if n else {}
    return {
        "status": "completed",
        "task": "three_class_operational_verdict",
        "total_samples": n,
        "accuracy": acc,
        "macro_f1": mf1.get("macro_f1"),
        "per_label": mf1.get("per_label"),
        "evidence_text_available_count": sum(1 for r in records if (r.get("evidence_text") or "").strip()),
        "note": (
            "Separate 3-class task preserving NOT ENOUGH INFO. When official FEVER records omit inline Wikipedia "
            "passage text, NLI has empty premise and conservatively predicts Insufficient Evidence."
        ),
    }


def _deterministic_sample(records: list[dict[str, Any]], limit: int, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministically sample up to ``limit`` records while keeping classes balanced if binary labels exist."""
    if limit <= 0 or len(records) <= limit:
        return records
    rng = np.random.default_rng(seed)
    c0 = [r for r in records if r.get("binary_label") == 0]
    c1 = [r for r in records if r.get("binary_label") == 1]
    other = [r for r in records if r.get("binary_label") not in (0, 1)]
    if c0 and c1:
        half = limit // 2
        idx0 = sorted(rng.choice(len(c0), size=min(len(c0), half), replace=False).tolist())
        idx1 = sorted(rng.choice(len(c1), size=min(len(c1), limit - len(idx0)), replace=False).tolist())
        sampled = [c0[i] for i in idx0] + [c1[i] for i in idx1]
        if len(sampled) < limit and other:
            need = limit - len(sampled)
            sampled.extend(other[:need])
        return sampled
    idxs = sorted(rng.choice(len(records), size=limit, replace=False).tolist())
    return [records[i] for i in idxs]


def run_phase8_experiment(
    dataset_keys: tuple[str, ...] = ("fever", "ragtruth", "fava", "truthfulqa"),
    dataset_paths: Optional[dict[str, Path]] = None,
    max_samples_per_dataset: Optional[int] = None,
    mode: Optional[str] = None,
    resume_checkpoint_path: Optional[Path] = None,
    run_retrieval_ground_truth: bool = True,
    include_synthetic_smoke: bool = True,
    synthetic_sample_count: int = 80,
    allow_nli_fallback: bool = True,
    enable_internal_signals: bool = True,
    random_state: int = 42,
    n_bootstrap: int = 400,
    save_results: bool = True,
    results_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """
    Execute the complete Phase 8/8.1 evaluation pipeline with optional mode presets
    (``smoke``, ``diagnostic``, ``research``) and checkpoint resumption.
    """
    t0 = time.perf_counter()
    if mode == "smoke" and max_samples_per_dataset is None:
        max_samples_per_dataset = 16
    elif mode == "diagnostic" and max_samples_per_dataset is None:
        max_samples_per_dataset = 80

    checkpoint_data: dict[str, Any] = {}
    if resume_checkpoint_path and Path(resume_checkpoint_path).exists():
        try:
            checkpoint_data = json.loads(Path(resume_checkpoint_path).read_text(encoding="utf-8"))
        except Exception:
            checkpoint_data = {}

    exp_id = str(checkpoint_data.get("experiment_id") or make_experiment_id("phase8_1" if mode else "phase8"))
    env_meta = collect_environment_metadata()

    out_dir = Path(results_dir) if results_dir else Path("data/results/research")
    ckpt_dir = out_dir / "checkpoints"
    ckpt_file = ckpt_dir / f"{exp_id}_checkpoint.json"

    cfg_snapshot = {
        "mode": mode,
        "dataset_keys": list(dataset_keys),
        "dataset_paths": {k: str(v) for k, v in (dataset_paths or {}).items()},
        "max_samples_per_dataset": max_samples_per_dataset,
        "include_synthetic_smoke": include_synthetic_smoke,
        "synthetic_sample_count": synthetic_sample_count,
        "allow_nli_fallback": allow_nli_fallback,
        "enable_internal_signals": enable_internal_signals,
        "random_state": random_state,
        "random_seed": random_state,
        "n_bootstrap": n_bootstrap,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
    }

    datasets_out: dict[str, Any] = dict(checkpoint_data.get("datasets") or {})
    missing_datasets: list[dict[str, Any]] = list(checkpoint_data.get("missing_datasets") or [])
    transfer_bundles: dict[str, dict[str, Any]] = dict(checkpoint_data.get("_transfer_bundles") or {})
    has_any_diagnostic_only = False
    has_full_real = False

    for dkey in dataset_keys:
        if dkey not in DATASET_CATALOG:
            continue
        if dkey in datasets_out:
            continue
        custom_path = (dataset_paths or {}).get(dkey)
        validation_summary = validate_dataset_quality(
            dkey,
            data_path=custom_path,
            save_report=save_results,
            reports_dir=(out_dir / "validation_reports") if results_dir else None,
        )
        adapted = load_and_adapt_dataset(dkey, data_path=custom_path)
        if adapted["status"] != "loaded" or adapted["usable_records"] == 0:
            miss_info = {
                "status": adapted["status"],
                "error": adapted.get("error"),
                "dataset_name": adapted["dataset_name"],
                "dataset_path": adapted.get("dataset_path"),
                "download_url": adapted.get("download_url"),
                "license": adapted.get("license"),
                "total_raw_records": adapted.get("total_raw_records", 0),
                "excluded_records": adapted.get("excluded_records", 0),
                "exclusion_reasons": adapted.get("exclusion_reasons", {}),
                "dataset_validation": validation_summary,
            }
            datasets_out[dkey] = miss_info
            missing_datasets.append(miss_info)
            continue

        all_usable_records = adapted["records"]
        eval_records = (
            _deterministic_sample(all_usable_records, max_samples_per_dataset, seed=random_state)
            if (max_samples_per_dataset and len(all_usable_records) > max_samples_per_dataset)
            else all_usable_records
        )

        if adapted.get("is_diagnostic_subset") or len(eval_records) < 50:
            has_any_diagnostic_only = True
        else:
            has_full_real = True

        prep = prepare_records_with_signals(
            eval_records,
            allow_nli_fallback=allow_nli_fallback,
            enable_internal_signals=enable_internal_signals,
        )
        ds_meta_summary = {
            k: v
            for k, v in adapted.items()
            if k != "records"
        }
        ds_meta_summary["evaluated_sample_count"] = len(eval_records)
        ds_meta_summary["total_adapted_usable_count"] = len(all_usable_records)

        res = _evaluate_single_cohort(
            cohort_name=adapted["dataset_name"],
            enriched_records=prep["records"],
            evidence_mode=adapted["evidence_mode"],
            dataset_meta=ds_meta_summary,
            telemetry=prep["telemetry"],
            random_state=random_state,
            n_bootstrap=n_bootstrap,
        )
        res["dataset_validation"] = validation_summary

        # Evidence mapping & RAG retrieval evaluation + dataset-specific diagnostics
        if dkey == "fever":
            res["evidence_mapping"] = inspect_fever_evidence_mapping(all_usable_records)
            adapted_3way = load_and_adapt_dataset("fever", data_path=custom_path, binary_mode=False)
            if adapted_3way["status"] == "loaded" and adapted_3way["records"]:
                cap_3w = _deterministic_sample(
                    adapted_3way["records"],
                    max_samples_per_dataset or min(60, len(adapted_3way["records"])),
                    seed=random_state,
                )
                res["three_class_eval"] = _evaluate_fever_three_class(cap_3w, allow_nli_fallback=allow_nli_fallback)
        elif dkey == "ragtruth":
            if run_retrieval_ground_truth:
                res["retrieval_ground_truth_eval"] = build_ragtruth_corpus_and_eval(
                    eval_records, method="hybrid", top_k=5, max_queries=min(100, len(eval_records))
                )
            sp_tmp = assign_leakage_free_splits(prep["records"], label_key="label", group_key="group_id", random_state=random_state)
            res["ragtruth_fn_investigation"] = investigate_ragtruth_false_negatives(
                prep["records"], val_records=sp_tmp["val"], test_records=sp_tmp["test"]
            )

        bundle = res.pop("_transfer_bundle")
        datasets_out[dkey] = res
        transfer_bundles[dkey] = bundle

        # Persist resumable checkpoint & reclaim CPU RAM before next dataset
        if save_results:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ckpt_file.write_text(
                json.dumps(
                    {
                        "experiment_id": exp_id,
                        "datasets": datasets_out,
                        "missing_datasets": missing_datasets,
                        "_transfer_bundles": transfer_bundles,
                    },
                    default=str,
                ),
                encoding="utf-8",
            )
        gc.collect()

    cross_dataset = evaluate_cross_dataset_transfer(transfer_bundles, random_state=random_state)

    # Optional explicitly labeled synthetic smoke cohort
    synthetic_res: Optional[dict[str, Any]] = None
    if include_synthetic_smoke:
        syn_recs = _build_synthetic_smoke_records(n=synthetic_sample_count, seed=random_state)
        syn_meta = {
            "dataset_name": "Synthetic Stress Cohort",
            "dataset_version": f"synthetic_seed_{random_state}_n{synthetic_sample_count}",
            "is_synthetic": True,
            "note": "SYNTHETIC STRESS TEST ONLY — NOT real-world benchmark accuracy.",
            "usable_records": len(syn_recs),
        }
        syn_tel = {
            "total_records_processed": len(syn_recs),
            "verifier_used": "synthetic_signal_fixture",
            "internal_signals_status": "synthetic_fixture",
            "peak_tracemalloc_mb": 0.0,
        }
        synthetic_res = _evaluate_single_cohort(
            cohort_name="SYNTHETIC_SMOKE_COHORT",
            enriched_records=syn_recs,
            evidence_mode="synthetic",
            dataset_meta=syn_meta,
            telemetry=syn_tel,
            random_state=random_state,
            n_bootstrap=n_bootstrap,
        )
        synthetic_res.pop("_transfer_bundle", None)
        synthetic_res["experiment_category"] = "synthetic_stress_test"

    if has_full_real and mode == "research":
        category = "real_benchmark"
    elif mode == "smoke" and has_full_real:
        category = "smoke_test"
    elif has_full_real:
        category = "real_diagnostic"
    elif has_any_diagnostic_only:
        category = "diagnostic_subset"
    else:
        category = "synthetic_stress_test"

    duration_s = round(time.perf_counter() - t0, 3)

    payload: dict[str, Any] = {
        "experiment_id": exp_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "experiment_category": category,
        "mode": mode or "default",
        "random_seed": random_state,
        "duration_seconds": duration_s,
        "config": cfg_snapshot,
        "environment": env_meta,
        "datasets": datasets_out,
        "missing_datasets": missing_datasets,
        "cross_dataset_transfer": cross_dataset,
        "synthetic_stress_smoke": synthetic_res,
        "checkpoint_path": str(ckpt_file) if save_results else None,
        "scientific_disclaimers": [
            "High perplexity or entropy does not prove factual hallucination; low perplexity does not establish truth.",
            "DistilGPT2 measurements are surrogate signals, NOT Gemini API logits, hidden states, or attention weights.",
            "Hidden-state anomalies and attention patterns are exploratory internal signals, not causal proof.",
            "Insufficient Evidence / NOT ENOUGH INFO does not equate to factual falsehood.",
            "TruthfulQA is an evidence-free misconception benchmark and is not directly equivalent to grounded RAG verification.",
            "Calibrated probabilities remain valid only relative to the held-out validation distribution.",
        ],
    }

    if save_results:
        saved_path = save_experiment_result(payload, results_dir=results_dir, overwrite=False)
        payload["_file_path"] = str(saved_path)

    return payload
