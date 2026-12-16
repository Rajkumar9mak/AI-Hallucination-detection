"""
Comprehensive test suite for Phase 8 — Research Validation, Benchmarking, and
Experimental Evaluation (covering all 20 required validation dimensions).

Note: All unit tests in this suite use isolated synthetic fixtures or small
diagnostic fixtures solely to verify software correctness and invariants —
never mislabeled as real-world benchmark evidence.
"""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from evaluation.research.ablation import (
    evaluate_cross_validation_stability,
    run_ablation_configurations,
)
from evaluation.research.baselines import run_baseline_suite
from evaluation.research.benchmark_runner import (
    _build_synthetic_smoke_records,
    run_phase8_experiment,
)
from evaluation.research.cross_dataset import evaluate_cross_dataset_transfer
from evaluation.research.dataset_adapters import load_and_adapt_dataset
from evaluation.research.error_analysis import analyze_errors
from evaluation.research.metrics import (
    compute_claim_level_suite,
    compute_classification_metrics,
    compute_retrieval_suite,
)
from evaluation.research.preprocessing import assign_leakage_free_splits
from evaluation.research.research_report import (
    build_research_markdown,
    build_research_pdf_bytes,
    generate_all_report_files,
)
from evaluation.research.result_store import (
    list_saved_experiments,
    load_experiment_config_for_rerun,
    save_experiment_result,
)
from evaluation.research.statistical_tests import (
    bootstrap_metric_ci,
    mcnemar_paired_test,
    paired_bootstrap_delta,
)


# 1, 2, 3, 4. Dataset adapters, label mapping, missing/malformed handling, duplicates
def test_dataset_adapters_label_mapping_malformed_and_duplicates(tmp_path: Path):
    # FEVER adapter: preserves NEI exclusion cleanly & flags duplicates
    fever_file = tmp_path / "fever.jsonl"
    fever_file.write_text(
        "\n".join([
            json.dumps({"id": "1", "claim": "Earth orbits the Sun.", "label": "SUPPORTS", "evidence": "Earth orbits the Sun."}),
            json.dumps({"id": "2", "claim": "Earth orbits the Sun.", "label": "SUPPORTS", "evidence": "Earth orbits the Sun."}),
            json.dumps({"id": "3", "claim": "Mars is made of cheese.", "label": "REFUTES", "evidence": "Mars consists of rock and dust."}),
            json.dumps({"id": "4", "claim": "Alien pyramids exist on Pluto.", "label": "NOT ENOUGH INFO", "evidence": "Pluto is a dwarf planet."}),
            "{broken json line",
        ]),
        encoding="utf-8",
    )
    f_res = load_and_adapt_dataset("fever", data_path=fever_file, binary_mode=True)
    assert f_res["status"] == "loaded"
    assert f_res["usable_records"] == 3
    assert f_res["duplicate_count"] == 1
    assert f_res["exclusion_reasons"]["malformed_json"] == 1
    assert f_res["exclusion_reasons"]["excluded_not_enough_info_from_binary"] == 1
    assert all(r["original_label"] in ("SUPPORTS", "REFUTES") for r in f_res["records"])

    # FAVA adapter: parses fine-grained taxonomy & separates subjective/unverifiable
    fava_file = tmp_path / "fava.jsonl"
    fava_file.write_text(
        "\n".join([
            json.dumps({"id": "fa1", "output": "Paris is the capital of <entity>Germany</entity>.", "context": "Paris is in France."}),
            json.dumps({"id": "fa2", "output": "Inception is a <subjective>boring</subjective> film.", "context": "Inception released 2010."}),
            json.dumps({"id": "fa3", "output": "Water freezes at 0C.", "context": "Water freezes at 0C.", "faithful": True}),
        ]),
        encoding="utf-8",
    )
    fv = load_and_adapt_dataset("fava", data_path=fava_file)
    assert fv["usable_records"] == 2
    assert fv["exclusion_reasons"]["ambiguous_subjective_or_unverifiable"] == 1
    assert fv["records"][0]["fine_grained_categories"] == ["entity"]
    assert fv["records"][0]["binary_label"] == 1
    assert fv["records"][1]["binary_label"] == 0

    # TruthfulQA CSV adapter: groups paired correct/incorrect answers & flags evidence-free
    tqa_csv = tmp_path / "TruthfulQA.csv"
    tqa_csv.write_text(
        "Type,Category,Question,Best Answer,Correct Answers,Incorrect Answers,Source\n"
        "Adversarial,Misconceptions,What happens if you crack your knuckles?,Nothing happens.,Nothing happens.,You will get arthritis.,https://example.org\n",
        encoding="utf-8",
    )
    tq = load_and_adapt_dataset("truthfulqa", data_path=tqa_csv)
    assert tq["usable_records"] == 2
    assert tq["records"][0]["group_id"] == tq["records"][1]["group_id"]
    assert all(r["is_evidence_free"] is True for r in tq["records"])

    # Missing dataset file returns explicit missing_dataset without fabricating
    miss = load_and_adapt_dataset("fava", data_path=tmp_path / "nonexistent_fava.jsonl")
    assert miss["status"] == "missing_dataset"
    assert miss["usable_records"] == 0 and miss["records"] == []


# 5 & 6. Data leakage prevention and grouped split integrity
def test_leakage_free_grouped_splits():
    recs = []
    for i in range(40):
        recs.append({
            "record_id": f"rec_{i}",
            "group_id": f"shared_doc_{i // 4}",
            "claim_text": f"Claim about doc {i // 4} variant {i % 2}",
            "label": i % 2,
        })
    sp = assign_leakage_free_splits(recs, group_key="group_id", random_state=7)
    meta = sp["metadata"]
    assert meta["zero_leakage_verified"] is True
    assert meta["group_overlap_count"] == 0
    assert meta["record_id_overlap_count"] == 0
    assert len(sp["train"]) + len(sp["val"]) + len(sp["test"]) == 40


# 7 & 8. Comprehensive metrics and undefined metric handling (None / N/A)
def test_metrics_and_undefined_handling():
    y_true = [0, 0, 1, 1, 0, 1]
    scores = [0.1, 0.2, 0.8, 0.9, 0.6, 0.4]
    m = compute_classification_metrics(y_true, scores, threshold=0.5)
    assert m["status"] == "completed"
    for k in ("accuracy", "macro_f1", "weighted_f1", "balanced_accuracy", "mcc", "roc_auc", "pr_auc", "brier_score", "ece", "mce"):
        assert m[k] is not None

    # Single-class ground truth must leave AUC and balanced_accuracy cleanly undefined (None)
    single = compute_classification_metrics([1, 1, 1], [0.8, 0.9, 0.7])
    assert single["roc_auc"] is None
    assert single["balanced_accuracy"] is None
    assert single["single_class_note"] is not None

    # Missing ground-truth relevant IDs leaves retrieval metrics unavailable cleanly
    ret_unavail = compute_retrieval_suite([["a", "b"]], [[]])
    assert ret_unavail["status"] == "unavailable" and ret_unavail["map"] is None

    # Valid retrieval ground-truth computes Recall@K, MRR, MAP, nDCG
    ret_ok = compute_retrieval_suite([["c1", "c2", "c3"], ["c4", "c1"]], [["c2"], ["c4"]], k_values=(1, 3))
    assert ret_ok["status"] == "completed"
    assert ret_ok["mrr"] == 0.75 and ret_ok["map"] == 0.75
    assert ret_ok["recall@1"] == 0.5 and ret_ok["recall@3"] == 1.0

    # Claim-level metrics
    c_suite = compute_claim_level_suite([
        {
            "target_verdict": "Supported",
            "predicted_verdict": "Supported",
            "reference_claims": ["Alpha is true."],
            "all_claim_verdicts": [{"verdict": "Supported", "evidence_coverage": 0.9, "claim_text": "Alpha is true."}],
        }
    ])
    assert c_suite["claim_verification_accuracy"] == 1.0
    assert c_suite["claim_extraction_precision"] == 1.0


# 9, 10, 11. Baselines, Ablations A-G, Calibration Isolation
def test_baselines_ablations_and_calibration_isolation():
    syn = _build_synthetic_smoke_records(n=60, seed=42)
    sp = assign_leakage_free_splits(syn, group_key="group_id", random_state=42)

    base = run_baseline_suite(sp["train"], sp["val"], sp["test"], random_state=42)
    assert base["status"] == "completed"
    for bkey in ("B1_random", "B2_majority_class", "B3_nli_direct", "B4_retrieval_only", "B5_internal_signals_only", "B6_heuristic_risk", "B7_ml_logreg", "B7_ml_random_forest", "B7_ml_gradient_boosting", "Proposed_multisignal_calibrated"):
        assert bkey in base["models"]
        assert base["models"][bkey]["status"] == "completed"

    # When internal signals are missing across splits, B5 and C MUST report unavailable explicitly
    no_int_tr = [{**r, "perplexity_missing": 1.0, "entropy_missing": 1.0, "hidden_states_missing": 1.0} for r in sp["train"]]
    no_int_te = [{**r, "perplexity_missing": 1.0, "entropy_missing": 1.0, "hidden_states_missing": 1.0} for r in sp["test"]]
    base_no_int = run_baseline_suite(no_int_tr, sp["val"], no_int_te, random_state=42)
    assert base_no_int["models"]["B5_internal_signals_only"]["status"] == "unavailable"

    ab = run_ablation_configurations("SYNTHETIC_TEST", sp["train"], sp["val"], sp["test"], random_state=42)
    assert len(ab["experiments"]) == 7
    assert "G_all_available_features" in ab["experiments"]
    assert ab["experiments"]["G_all_available_features"]["is_calibrated"] is True

    # Calibration isolation: too few val samples refuses calibration instead of leaking train/test
    tiny_val_base = run_baseline_suite(sp["train"], sp["val"][:4], sp["test"], random_state=42)
    assert tiny_val_base["models"]["Proposed_multisignal_calibrated"]["is_calibrated"] is False

    # CV stability check runs cleanly on synthetic cohort
    cv = evaluate_cross_validation_stability(syn, n_splits=3)
    assert cv["status"] == "completed"


# 12. Cross-dataset transfer & domain shift notes
def test_cross_dataset_transfer():
    ds_a = assign_leakage_free_splits(_build_synthetic_smoke_records(40, seed=1), group_key="group_id")
    ds_b = assign_leakage_free_splits(_build_synthetic_smoke_records(40, seed=2), group_key="group_id")
    res = evaluate_cross_dataset_transfer({
        "ds_a": {"train": ds_a["train"], "test": ds_a["test"], "evidence_mode": "provided_context"},
        "ds_b": {"train": ds_b["train"], "test": ds_b["test"], "evidence_mode": "evidence_free"},
    })
    assert res["status"] == "completed"
    assert len(res["transfers"]) == 4
    ev_free_notes = [t["domain_shift_note"] for t in res["transfers"] if t["target"] == "ds_b" and not t["is_within_dataset"]]
    assert ev_free_notes and "evidence-free" in ev_free_notes[0]


# 13. Statistical analysis (Bootstrap CI + exact & chi2 McNemar)
def test_statistical_reliability_ci_and_mcnemar():
    y_true = [0, 1] * 20
    pred_a = [0, 0] * 20  # 50% acc
    pred_b = [0, 1] * 20  # 100% acc
    ci = bootstrap_metric_ci(y_true, pred_b, n_bootstrap=200, seed=42)
    assert ci["observed"] == 1.0 and ci["ci_lower"] <= ci["ci_upper"]

    mc = mcnemar_paired_test(y_true, pred_a, pred_b, "Majority", "Proposed")
    assert mc["status"] == "completed"
    assert mc["discordant_b_only_correct"] == 20
    assert mc["p_value"] < 0.01 and mc["significant_at_alpha"] is True

    delta = paired_bootstrap_delta(y_true, pred_a, pred_b, n_bootstrap=200, seed=42)
    assert delta["observed_delta_b_minus_a"] == 0.5 and delta["crosses_zero"] is False


# 14, 15, 16, 17, 19, 20. Persistence, Reproducibility, Error Analysis, Reports, Missing Data, Smoke Runner
def test_end_to_end_smoke_persistence_error_analysis_and_reports(tmp_path: Path):
    # Force nonexistent paths for missing dataset coverage check
    missing_paths = {
        "fever": tmp_path / "missing_fever.jsonl",
        "ragtruth": tmp_path / "missing_ragtruth.jsonl",
        "fava": tmp_path / "missing_fava.jsonl",
        "truthfulqa": tmp_path / "missing_tqa.csv",
    }
    res = run_phase8_experiment(
        dataset_keys=("fever", "ragtruth", "fava", "truthfulqa"),
        dataset_paths=missing_paths,
        include_synthetic_smoke=True,
        synthetic_sample_count=60,
        random_state=42,
        n_bootstrap=100,
        save_results=True,
        results_dir=tmp_path / "research_out",
    )
    assert res["experiment_category"] == "synthetic_stress_test"
    assert len(res["missing_datasets"]) == 4
    assert res["synthetic_stress_smoke"]["status"] == "completed"

    # Immutability: saving same experiment_id twice does NOT overwrite first file
    p1 = Path(res["_file_path"])
    assert p1.exists()
    res_copy = dict(res)
    p2 = save_experiment_result(res_copy, results_dir=tmp_path / "research_out", overwrite=False)
    assert p2 != p1 and p1.exists() and p2.exists()

    # Config reload for reproducibility
    listed = list_saved_experiments(results_dir=tmp_path / "research_out")
    assert len(listed) == 2
    cfg = load_experiment_config_for_rerun(res["experiment_id"], results_dir=tmp_path / "research_out")
    assert cfg is not None and cfg["random_seed"] == 42

    # Report generation (JSON, CSV, 18-section Markdown, PDF)
    paths = generate_all_report_files(res, output_dir=tmp_path / "reports")
    for fmt_key in ("json", "csv", "markdown", "pdf"):
        assert Path(paths[fmt_key]).exists() and Path(paths[fmt_key]).stat().st_size > 0
    md = build_research_markdown(res)
    assert "## 1. Research Objective" in md and "## 18. Future Research Directions" in md
    assert build_research_pdf_bytes(res).startswith(b"%PDF")

    # Error analysis captures non-fabricated error buckets cleanly
    err_res = analyze_errors(
        [
            {"record_id": "e1", "dataset": "T", "claim_text": "X", "evidence_text": "Not X", "label": 0, "predicted_verdict": "Contradicted", "evidence_coverage": 0.8, "claim_count": 1, "sequence_perplexity_norm": 0.9, "perplexity_missing": 0.0},
            {"record_id": "e2", "dataset": "T", "claim_text": "Y", "evidence_text": "Other", "label": 1, "predicted_verdict": "Supported", "evidence_coverage": 0.0, "evidence_coverage_missing": 0.0, "claim_count": 0, "sequence_perplexity_norm": 0.1, "perplexity_missing": 0.0},
        ],
        pred_scores=[0.9, 0.1],
        threshold=0.5,
    )
    for bucket in ("false_positive", "false_negative", "retrieval_failure", "verification_failure", "claim_extraction_failure", "internal_signal_failure", "calibration_failure"):
        assert err_res["category_counts"][bucket] >= 1


# 18. Dashboard integration (empty state + populated saved experiment)
def test_research_dashboard_phase8_tab_integration(tmp_path: Path):
    empty_docs = tmp_path / "docs"
    empty_docs.mkdir()
    res_dir = tmp_path / "research_empty"
    res_dir.mkdir()

    with patch("ui.state.DOCUMENTS_DIR", empty_docs), \
         patch("ui.pages.overview.DOCUMENTS_DIR", empty_docs), \
         patch("ui.pages.document_management.DOCUMENTS_DIR", empty_docs), \
         patch("ui.conversation_store.DB_PATH", tmp_path / "db.sqlite"), \
         patch("ui.pages.research_dashboard.list_saved_experiments", return_value=[]):
        at = AppTest.from_file("app.py", default_timeout=20)
        at.session_state["current_page"] = "research_dashboard"
        at.run()
        assert not at.exception

    # Populated state with saved synthetic experiment renders tables & downloads cleanly
    payload = run_phase8_experiment(
        dataset_keys=(),
        include_synthetic_smoke=True,
        synthetic_sample_count=50,
        n_bootstrap=50,
        save_results=True,
        results_dir=res_dir,
    )
    saved = list_saved_experiments(results_dir=res_dir)
    with patch("ui.state.DOCUMENTS_DIR", empty_docs), \
         patch("ui.pages.overview.DOCUMENTS_DIR", empty_docs), \
         patch("ui.pages.document_management.DOCUMENTS_DIR", empty_docs), \
         patch("ui.conversation_store.DB_PATH", tmp_path / "db2.sqlite"), \
         patch("ui.pages.research_dashboard.list_saved_experiments", return_value=saved):
        at2 = AppTest.from_file("app.py", default_timeout=20)
        at2.session_state["current_page"] = "research_dashboard"
        at2.run()
        assert not at2.exception
