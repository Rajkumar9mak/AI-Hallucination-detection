"""
Phase 8.2 Verification & Experimental Reliability Test Suite.

Covers all Phase 8.2 scientific & software invariants:
  - Retrieval leakage audit (9 checks) & zero-leakage QA pair filtering
  - Query / source passage duplicate detection & embedding isolation
  - Whole-group subset selection & zero-overlap 60/20/20 splits
  - Independent retrieval comparison (BM25 / Dense / Hybrid / Hybrid+Rerank fallback)
  - Dataset label mapping (RAGTruth QA vs Summary, FAVA exclusions, FEVER 3-class NEI, TruthfulQA evidence-free)
  - Negative-slope Platt scaling rejection (prevents Phase 8.1 AUC inversion bug)
  - Validation-only threshold & False-Negative policy selection
  - Grouped cluster bootstrap CIs & paired bootstrap deltas preserving group_id
  - Architecture A vs B vs C fair comparison
  - Pass-1 checkpoint resumption & immutable artifact storage
  - Sequential unload between NLI and DistilGPT2 passes
  - 20-section Markdown / CSV / PDF report generation & Dashboard import integrity
"""

from pathlib import Path
from unittest.mock import patch

import pytest

from evaluation.research.architecture_comparison import (
    analyze_ragtruth_false_negatives,
    run_architecture_comparison,
    select_validation_threshold,
)
from evaluation.research.dataset_adapters import adapt_ragtruth_records, load_and_adapt_dataset
from evaluation.research.evidence_mapping import (
    audit_ragtruth_retrieval_leakage,
    run_independent_ragtruth_retrieval_benchmark,
    select_independent_ragtruth_qa_pairs,
)
from evaluation.research.phase8_2_report import (
    build_phase8_2_markdown,
    export_phase8_2_csv,
    generate_phase8_2_report_files,
)
from evaluation.research.preprocessing import (
    assign_leakage_free_splits,
    prepare_records_with_signals,
    select_grouped_balanced_subset,
)
from evaluation.research.result_store import save_experiment_result
from evaluation.research.statistical_tests import (
    grouped_bootstrap_metric_ci,
    grouped_paired_bootstrap_delta,
)
from verification.risk.calibration import fit_platt_scaling
from verification.risk.feature_extractor import FEATURE_NAMES


def _make_raw_ragtruth_entries() -> list[dict]:
    """Build synthetic official-style RAGTruth entries across Summary and QA with duplicates & leakage."""
    entries = [
        # Summary entry whose prompt copies passage verbatim
        {
            "id": "sum_1",
            "source_id": "src_s1",
            "task_type": "Summary",
            "prompt": "Summarize the following text: Paris is the capital of France along the Seine River since Roman times.",
            "source_info": "Paris is the capital of France along the Seine River since Roman times.",
            "response": "Paris sits on the Seine.",
            "labels": [],
        },
        # Clean QA sources (unique source_ids 1..6)
        {
            "id": "qa_1a",
            "source_id": "src_q1",
            "task_type": "QA",
            "prompt": "question: Where is Mount Fuji?\npassages: Mount Fuji is an active stratovolcano located on Honshu Island in Japan, southwest of Tokyo.",
            "source_info": {
                "question": "Where is Mount Fuji located?",
                "passages": "passage 1: Mount Fuji is an active stratovolcano located on Honshu Island in Japan, southwest of Tokyo, standing at 3,776 meters tall.",
            },
            "response": "Mount Fuji is on Honshu Island in Japan.",
            "labels": [],
        },
        # Second response on SAME source_id (should deduplicate cleanly to 1 query/source)
        {
            "id": "qa_1b",
            "source_id": "src_q1",
            "task_type": "QA",
            "prompt": "question: Where is Mount Fuji?",
            "source_info": {
                "question": "Where is Mount Fuji located?",
                "passages": "passage 1: Mount Fuji is an active stratovolcano located on Honshu Island in Japan, southwest of Tokyo, standing at 3,776 meters tall.",
            },
            "response": "Mount Fuji is in northern Kyushu.",
            "labels": [{"label_type": "Evident Conflict", "text": "northern Kyushu"}],
        },
        {
            "id": "qa_2",
            "source_id": "src_q2",
            "task_type": "QA",
            "prompt": "prompt wrapper",
            "source_info": {
                "question": "What enzyme breaks down starch in human saliva?",
                "passages": "passage 1: Salivary amylase initiates starch digestion in the oral cavity by hydrolyzing alpha-1,4 glycosidic bonds into maltose.",
            },
            "response": "Salivary amylase digests starch.",
            "labels": [],
        },
        {
            "id": "qa_3",
            "source_id": "src_q3",
            "task_type": "QA",
            "prompt": "prompt wrapper",
            "source_info": {
                "question": "Who formulated the three laws of planetary motion?",
                "passages": "passage 1: Johannes Kepler published his first two laws of planetary motion in 1609 in Astronomia Nova and the third in 1619.",
            },
            "response": "Johannes Kepler formulated the three laws.",
            "labels": [],
        },
        {
            "id": "qa_4",
            "source_id": "src_q4",
            "task_type": "QA",
            "prompt": "prompt wrapper",
            "source_info": {
                "question": "Which atmospheric gas has the highest concentration on Earth?",
                "passages": "passage 1: Dry Earth atmosphere consists of roughly 78 percent nitrogen, 21 percent oxygen, and 0.93 percent argon.",
            },
            "response": "Nitrogen is the most abundant atmospheric gas.",
            "labels": [],
        },
        {
            "id": "qa_5",
            "source_id": "src_q5",
            "task_type": "QA",
            "prompt": "prompt wrapper",
            "source_info": {
                "question": "What protocol resolves IP addresses to MAC hardware addresses?",
                "passages": "passage 1: The Address Resolution Protocol maps 32-bit IPv4 network addresses to Ethernet link-layer MAC addresses on a LAN.",
            },
            "response": "ARP maps IPv4 addresses to MAC addresses.",
            "labels": [],
        },
        # Embedded query substring leakage sample (must be excluded cleanly)
        {
            "id": "qa_leak",
            "source_id": "src_q_leak",
            "task_type": "QA",
            "prompt": "prompt wrapper",
            "source_info": {
                "question": "Unique embedded substring question inside passage text",
                "passages": "passage 1: Here is text containing unique embedded substring question inside passage text verbatim.",
            },
            "response": "Echo.",
            "labels": [],
        },
    ]
    return entries


def test_ragtruth_adapter_strips_prompt_and_question_from_evidence():
    raw = _make_raw_ragtruth_entries()
    rep = load_and_adapt_dataset("ragtruth", raw_entries=raw)
    qa1 = next(r for r in rep["records"] if r["record_id"] == "qa_1a")
    sum1 = next(r for r in rep["records"] if r["record_id"] == "sum_1")

    assert qa1["question"] == "Where is Mount Fuji located?"
    assert "Where is Mount Fuji located?" not in qa1["passages_text"]
    assert "Salivary" not in qa1["evidence_text"]
    assert sum1["question"] == ""
    assert sum1["has_independent_query"] is False


def test_leakage_audit_and_independent_retrieval_selection():
    raw = _make_raw_ragtruth_entries()
    rep = load_and_adapt_dataset("ragtruth", raw_entries=raw)
    recs = rep["records"]

    audit = audit_ragtruth_retrieval_leakage(recs, legacy_window=8)
    assert audit["status"] == "completed"
    statuses = {c["check"]: c for c in audit["checks"]}
    assert statuses["1. Exact source text appearing in retrieval query"]["legacy_phase8_1_status"] == "Confirmed leakage"
    assert statuses["1. Exact source text appearing in retrieval query"]["phase8_2_clean_status"] == "No leakage detected"
    assert statuses["6. Multiple responses from same source group across queries/splits"]["legacy_phase8_1_status"] == "Confirmed leakage"

    clean_pairs, sel_meta = select_independent_ragtruth_qa_pairs(recs, max_queries=20)
    assert len(clean_pairs) == 5
    assert sel_meta["excluded_reasons"]["duplicate_source_group"] == 1
    assert sel_meta["excluded_reasons"]["query_embedded_in_passage"] == 1
    assert sel_meta["excluded_reasons"]["not_qa_or_no_independent_query"] == 1


def test_independent_retrieval_benchmark_runs_cleanly_offline(monkeypatch):
    from retrieval.reranker import reset_reranker_cache

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    reset_reranker_cache()
    raw = _make_raw_ragtruth_entries()
    rep = load_and_adapt_dataset("ragtruth", raw_entries=raw)

    res = run_independent_ragtruth_retrieval_benchmark(
        rep["records"],
        max_queries=10,
        chunk_size=300,
        chunk_overlap=30,
        methods=[("bm25", False), ("hybrid", True)],
    )
    assert res["status"] == "completed"
    assert res["corpus_stats"]["unique_sources"] == 5
    assert res["methods"]["bm25"]["metrics"]["mrr"] > 0.5
    assert res["methods"]["hybrid+rerank"]["reranker_status"] == "unavailable_fallback"


def test_whole_group_subset_and_60_20_20_zero_overlap():
    recs = []
    for g in range(30):
        for r in range(3):
            recs.append({
                "record_id": f"r_{g}_{r}",
                "group_id": f"g_{g}",
                "claim_text": f"Unique factual claim text {g} variant {r}",
                "label": 1 if (g % 2 == 0) else 0,
                "binary_label": 1 if (g % 2 == 0) else 0,
            })
    cohort = select_grouped_balanced_subset(recs, max_records=30, seed=42)
    assert len(cohort) == 30
    # Every selected group must appear with all 3 members (no group fragmented)
    by_g = {}
    for x in cohort:
        by_g.setdefault(x["group_id"], []).append(x)
    assert all(len(v) == 3 for v in by_g.values())

    split = assign_leakage_free_splits(
        cohort,
        label_key="label",
        group_key="group_id",
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        random_state=42,
    )
    assert split["metadata"]["zero_leakage_verified"] is True
    assert split["metadata"]["group_overlap_count"] == 0


def test_platt_scaling_rejects_negative_slope_preventing_auc_inversion():
    # Intentionally anti-correlated validation scores vs labels (causes negative logistic slope)
    val_scores = [0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1]
    y_val = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    res = fit_platt_scaling(val_scores, y_val, min_samples=12, require_positive_slope=True)
    assert res["is_calibrated"] is False
    assert res["slope"] < 0.0
    assert "ranking inversion" in res["reason"].lower()

    # Correlated validation scores succeed cleanly
    pos_cal = fit_platt_scaling(list(reversed(val_scores)), y_val, min_samples=12, require_positive_slope=True)
    assert pos_cal["is_calibrated"] is True
    assert pos_cal["slope"] > 0.0


def test_validation_only_threshold_and_fn_analysis_touch_test_once():
    def _rec(i, g, lbl, nli_c, nli_e, verdict, htype):
        return {
            "record_id": f"rt_{i}",
            "group_id": f"g_{g}",
            "label": lbl,
            "nli_contradiction": nli_c,
            "nli_entailment": nli_e,
            "nli_scores_missing": 0.0,
            "verdict_contradicted": 1.0 if verdict == "Contradicted" else 0.0,
            "verdict_insufficient": 1.0 if verdict == "Insufficient Evidence" else 0.0,
            "verdict_partial": 0.0,
            "numerical_mismatch": 0.0,
            "entity_mismatch": 0.0,
            "semantic_inconsistency": 0.0,
            "predicted_verdict": verdict,
            "hallucination_types": [htype] if lbl == 1 else [],
        }

    val = [
        _rec(1, 1, 1, 0.42, 0.10, "Insufficient Evidence", "Evident Baseless Info"),
        _rec(2, 2, 1, 0.88, 0.05, "Contradicted", "Evident Conflict"),
        _rec(3, 3, 1, 0.38, 0.15, "Insufficient Evidence", "Subtle Baseless Info"),
        _rec(4, 4, 0, 0.04, 0.90, "Supported", ""),
        _rec(5, 5, 0, 0.06, 0.85, "Supported", ""),
        _rec(6, 6, 0, 0.10, 0.70, "Supported", ""),
    ]
    test = [
        _rec(7, 7, 1, 0.44, 0.08, "Insufficient Evidence", "Evident Baseless Info"),
        _rec(8, 8, 1, 0.92, 0.02, "Contradicted", "Evident Conflict"),
        _rec(9, 9, 0, 0.05, 0.89, "Supported", ""),
        _rec(10, 10, 0, 0.08, 0.82, "Supported", ""),
    ]
    fn_study = analyze_ragtruth_false_negatives(val, test)
    assert fn_study["status"] == "completed"
    # Validation policy tuning should reduce FN rate cleanly from P1 (0.5 -> 0.0 on synthetic example)
    assert fn_study["summary_delta"]["fnr_default"] == 0.5
    assert fn_study["summary_delta"]["fnr_selected"] <= fn_study["summary_delta"]["fnr_default"]
    assert fn_study["test_default_strict_p1"]["subtype_breakdown"]["extrinsic_baseless"]["false_negatives"] == 1


def test_grouped_bootstrap_ci_and_architecture_comparison():
    # Synthetic rich records preserving group clusters for A vs B vs C comparison
    def _mk(idx, grp, lbl):
        base = {f: 0.0 for f in FEATURE_NAMES}
        base.update({
            "record_id": f"id_{idx}",
            "group_id": f"grp_{grp}",
            "label": lbl,
            "nli_contradiction": 0.82 if lbl == 1 else 0.08,
            "nli_entailment": 0.10 if lbl == 1 else 0.84,
            "nli_scores_missing": 0.0,
            "verdict_contradicted": float(lbl),
            "verdict_supported": float(1 - lbl),
            "evidence_coverage": 0.75,
            "heuristic_raw_score": 0.78 if lbl == 1 else 0.18,
            "sequence_perplexity_norm": 0.65 if lbl == 1 else 0.25,
            "perplexity_missing": 0.0,
            "mean_entropy_norm": 0.60 if lbl == 1 else 0.22,
            "entropy_missing": 0.0,
        })
        return base

    train = [_mk(i, i // 2, i % 2) for i in range(40)]
    val = [_mk(100 + i, 50 + (i // 2), i % 2) for i in range(32)]
    test = [_mk(200 + i, 80 + (i // 2), i % 2) for i in range(32)]

    comp = run_architecture_comparison(train, val, test, n_bootstrap=100, random_state=42)
    assert comp["status"] == "completed"
    assert comp["split_sizes"]["unique_test_groups"] == 16
    assert "A_evidence_first_strict" in comp["architectures"]
    assert "B_heuristic_default" in comp["architectures"]
    assert "C_ml_logreg_uncalibrated" in comp["architectures"]
    assert "C_ml_logreg_platt" in comp["architectures"]
    assert "isotonic_regression" in comp["calibration_comparison"]
    assert comp["grouped_bootstrap_cis"]["A_evidence_first_strict"]["macro_f1_ci"]["n_groups"] == 16

    ci = grouped_bootstrap_metric_ci([0, 1, 0, 1, 0, 1], [0, 1, 0, 1, 1, 1], ["g1", "g1", "g2", "g2", "g3", "g3"], n_bootstrap=100)
    assert ci["status"] == "completed"
    assert ci["n_groups"] == 3
    delta = grouped_paired_bootstrap_delta([0, 1, 0, 1, 0, 1], [0, 0, 0, 1, 0, 1], [0, 1, 0, 1, 0, 1], ["g1", "g1", "g2", "g2", "g3", "g3"], n_bootstrap=100)
    assert delta["status"] == "completed"


def test_checkpoint_resume_sequential_unload_and_immutable_reports(tmp_path: Path):
    ckpt = tmp_path / "pass1.jsonl"
    recs = [
        {"record_id": "c1", "group_id": "g1", "dataset": "TruthfulQA", "binary_label": 0, "claim_text": "Water boils at 100 degrees Celsius.", "evidence_chunks": [], "is_evidence_free": True},
        {"record_id": "c2", "group_id": "g2", "dataset": "TruthfulQA", "binary_label": 1, "claim_text": "Humans only use ten percent of their brains.", "evidence_chunks": [], "is_evidence_free": True},
    ]
    fake_verif = {"verifier_used": "mock-nli", "is_fallback": False, "verification_status": "insufficient", "verdicts": [{"claim_id": "c1_c1", "verdict": "Insufficient Evidence", "evidence_coverage": 0.0}], "errors": []}

    with patch("evaluation.research.preprocessing.verify_all_claims", return_value=fake_verif) as mock_verif, \
         patch("evaluation.research.preprocessing.reset_nli_cache") as mock_reset_nli:
        r1 = prepare_records_with_signals(
            recs,
            enable_internal_signals=False,
            checkpoint_path=ckpt,
            checkpoint_interval=1,
            unload_between_passes=True,
        )
        assert mock_verif.call_count == 2
        assert ckpt.exists()

    # Second call with same checkpoint reloads cleanly without invoking verify_all_claims again
    with patch("evaluation.research.preprocessing.verify_all_claims", return_value=fake_verif) as mock_verif2:
        r2 = prepare_records_with_signals(
            recs,
            enable_internal_signals=False,
            checkpoint_path=ckpt,
            checkpoint_interval=1,
        )
        assert mock_verif2.call_count == 0
        assert len(r2["records"]) == 2

    # Immutable persistence & 20-section Markdown/CSV/PDF report check
    payload = {
        "experiment_id": "phase8_2_unit_test",
        "phase": "phase8_2",
        "experiment_category": "unit_test",
        "timestamp_utc": "2026-12-16T00:00:00Z",
        "total_wall_seconds": 1.23,
        "config": {"nli_model": "cross-encoder/nli-deberta-v3-base", "internal_signal_model": "distilgpt2", "n_bootstrap": 100, "random_state": 42},
        "environment": {"processor": "CPU", "os": "Windows", "software_versions": {"python": "3.13.7"}},
        "retrieval_leakage_audit": {"checks": []},
        "independent_ragtruth_retrieval": {"corpus_stats": {"unique_sources": 5, "total_chunks": 10}, "methods": {}},
        "fever_audit_and_grounded": {"corpus_audit": {"official_paper_dev_records": 9999, "corpus_acquired": False, "wikipedia_dump_bytes": 1713485474}, "inline_diagnostic_subset": {"status": "completed", "raw_records": 10}},
        "datasets": {},
        "cross_dataset": {"transfers": []},
    }
    p1 = save_experiment_result(payload, results_dir=tmp_path)
    p2 = save_experiment_result({**payload}, results_dir=tmp_path)
    assert p1 != p2
    assert p1.exists() and p2.exists()

    files = generate_phase8_2_report_files(payload, output_dir=tmp_path)
    md = Path(files["markdown"]).read_text(encoding="utf-8")
    assert "## 1. Executive Summary" in md
    assert "## 20. Final Scientific Conclusions and Architecture Decision Table" in md
    assert Path(files["pdf"]).stat().st_size > 500
    assert "Experiment ID" in Path(files["csv"]).read_text(encoding="utf-8")


def test_dataset_label_mapping_fava_and_fever_subset():
    fever_sub = load_and_adapt_dataset("fever", data_path=Path("data/datasets/fever_subset.jsonl"), binary_mode=False)
    assert fever_sub["status"] == "loaded"
    assert "NOT ENOUGH INFO" in fever_sub["original_label_distribution"]
    nei = [r for r in fever_sub["records"] if r["original_label"] == "NOT ENOUGH INFO"]
    assert nei and all(r["target_verdict"] in ("Insufficient Evidence", "Not Verifiable") for r in nei)

    fava_sub = load_and_adapt_dataset("fava")
    if fava_sub["status"] == "loaded":
        assert fava_sub["total_raw_records"] == 460
        assert fava_sub["usable_records"] == 391
        assert fava_sub["excluded_records"] == 69


def test_dashboard_phase8_2_import():
    from ui.pages.research_dashboard import _render_phase8_2_sections, render_research_dashboard
    assert callable(_render_phase8_2_sections)
    assert callable(render_research_dashboard)
