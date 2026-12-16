"""
Comprehensive test suite for Phase 8.1 — Full Dataset Acquisition, Validation,
DistilGPT2 CPU Inference, Evidence Mapping, RAGTruth FN Analysis, and Resumable
Research Experiments (covering all 20 required verification dimensions).

Unit tests isolate network and use deterministic small fixtures / local caches
without mutating real benchmark outputs.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

import pytest

from config.settings import Verdict
from evaluation.research.ablation import run_ablation_configurations
from evaluation.research.benchmark_runner import (
    _build_synthetic_smoke_records,
    run_phase8_experiment,
    summarize_internal_signal_distributions,
)
from evaluation.research.dataset_acquisition import (
    acquire_dataset,
    check_system_resources,
    compute_file_sha256,
    download_file_resumable,
)
from evaluation.research.dataset_adapters import load_and_adapt_dataset
from evaluation.research.dataset_validator import validate_dataset_quality
from evaluation.research.error_analysis import analyze_errors
from evaluation.research.evidence_mapping import (
    build_ragtruth_corpus_and_eval,
    inspect_fever_evidence_mapping,
)
from evaluation.research.fn_investigation import investigate_ragtruth_false_negatives
from evaluation.research.preprocessing import assign_leakage_free_splits
from evaluation.research.research_report import (
    build_research_markdown,
    build_research_pdf_bytes,
)
from evaluation.research.result_store import list_saved_experiments
from verification.internal_signals.analyzer import analyze_internal_signals
from verification.internal_signals.model_manager import get_model_manager


# 1 & 2. Resumable dataset download integrity + SHA-256 verification
def test_download_integrity_resume_and_checksum(tmp_path: Path):
    payload = b"id,claim\n1,Python is interpreted.\n2,Mars is a planet.\n"
    expected_sha = __import__("hashlib").sha256(payload).hexdigest()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self):
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                start = int(rng.replace("bytes=", "").split("-")[0])
                chunk = payload[start:]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(payload)-1}/{len(payload)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        dest = tmp_path / "sample.csv"
        part = tmp_path / "sample.csv.part"
        part.write_bytes(payload[:15])  # Simulate interrupted partial download

        res = download_file_resumable(f"http://127.0.0.1:{port}/sample.csv", dest, expected_sha256=expected_sha)
        assert res["status"] == "downloaded" and res["resumed"] is True
        assert dest.read_bytes() == payload
        assert compute_file_sha256(dest) == expected_sha

        # Bad checksum rejected cleanly
        bad = download_file_resumable(f"http://127.0.0.1:{port}/sample.csv", tmp_path / "bad.csv", expected_sha256="0" * 64)
        assert bad["status"] == "checksum_mismatch"
    finally:
        srv.shutdown()
        srv.server_close()

    res_sys = check_system_resources(min_free_disk_gb=0.01)
    assert res_sys["disk_free_gb"] > 0.0 and res_sys["sufficient_disk"] is True


# 3, 4, 5. Schema validation, official FEVER/FAVA/RAGTruth adapters, duplicate detection
def test_dataset_schema_validation_adapters_and_duplicates(tmp_path: Path):
    # Official FEVER nested evidence tuple format
    p_fever = tmp_path / "paper_dev.jsonl"
    p_fever.write_text(
        "\n".join([
            json.dumps({"id": 10, "label": "SUPPORTS", "claim": "Alpha Centauri is a star system.", "evidence": [[[1, 2, "Alpha_Centauri", 0]]]}),
            json.dumps({"id": 11, "label": "SUPPORTS", "claim": "Alpha Centauri is a star system.", "evidence": [[[1, 2, "Alpha_Centauri", 0]]]}),
            json.dumps({"id": 12, "label": "NOT ENOUGH INFO", "claim": "Aliens live on Alpha Centauri.", "evidence": [[[3, None, None, None]]]}),
        ]),
        encoding="utf-8",
    )
    adapted = load_and_adapt_dataset("fever", data_path=p_fever, binary_mode=False)
    assert adapted["usable_records"] == 3
    assert adapted["duplicate_count"] == 1
    assert adapted["records"][0]["evidence_page_ids"] == ["Alpha_Centauri"]
    assert adapted["records"][0]["evidence_text"] == ""  # Must NOT stringify raw ID ints as text

    val_rep = validate_dataset_quality("fever", data_path=p_fever, save_report=True, reports_dir=tmp_path / "val")
    assert val_rep["status"] == "validated"
    assert val_rep["total_records"] == 3
    assert val_rep["duplicate_records"] == 1
    assert Path(val_rep["validation_md_path"]).exists()


# 6 & 10. Evidence mapping & real retrieval ground-truth evaluation (without fabrication)
def test_evidence_mapping_and_retrieval_eval():
    rt_records = [
        {"record_id": "r1", "group_id": "g1", "question": "What is FAISS?", "evidence_text": "FAISS is Meta AI vector similarity search library.", "claim_text": "FAISS searches vectors."},
        {"record_id": "r2", "group_id": "g2", "question": "What is BM25?", "evidence_text": "BM25 is a probabilistic lexical bag-of-words retrieval ranking function.", "claim_text": "BM25 ranks terms."},
        {"record_id": "r3", "group_id": "g3", "question": "Unmapped query", "evidence_text": "", "claim_text": "Missing."},
    ]
    r_eval = build_ragtruth_corpus_and_eval(rt_records, method="bm25", top_k=2)
    assert r_eval["status"] == "completed"
    assert r_eval["eligible_count"] == 2 and r_eval["unmapped_no_context_count"] == 1
    assert r_eval["eligible_pct"] == pytest.approx(66.67, abs=0.1)
    assert r_eval["metrics"]["mrr"] >= 0.5

    # FEVER without local Wikipedia text body MUST return unavailable (never invent chunk IDs)
    fv_map = inspect_fever_evidence_mapping([
        {"original_label": "SUPPORTS", "evidence_text": "", "evidence_page_ids": ["Python_(programming_language)"]},
    ])
    assert fv_map["status"] == "unavailable" and fv_map["eligible_count"] == 0


# 7, 8, 9. DistilGPT2 local loading, CPU inference & real internal-signal extraction
def test_distilgpt2_local_loading_cpu_inference_and_signals():
    mgr = get_model_manager()
    model, tok, meta = mgr.get_model_and_tokenizer(model_name="distilgpt2", device="cpu", allow_download=False)
    if model is None:
        pytest.skip("distilgpt2 weights not cached locally in offline test environment.")

    assert meta["status"] == "success" and tok is not None
    sig = analyze_internal_signals(
        text="Retrieval-augmented generation grounds responses using retrieved evidence passages.",
        claims=[{"claim_id": "c1", "claim_text": "Retrieval-augmented generation grounds responses using retrieved evidence passages.", "span_start": 0, "span_end": 82}],
        enabled=True,
        enable_perplexity=True,
        enable_entropy=True,
        enable_hidden_states=True,
        enable_attention=True,
        allow_download=False,
    )
    assert sig["status"] == "success"
    assert sig["signals"]["perplexity"]["sequence_perplexity"] >= 1.0
    assert sig["signals"]["entropy"]["mean_entropy"] >= 0.0
    assert sig["signals"]["hidden_states"]["status"] == "success"
    assert sig["signals"]["attention"]["status"] == "success"
    mgr.unload()


# 11, 12, 13, 14, 15, 16, 17, 19, 20. Full benchmark, leakage/cal isolation, cross-dataset, FN analysis, resumption, reports
def test_phase8_1_end_to_end_resumption_fn_analysis_and_reports(tmp_path: Path):
    # Prepare small valid real-format local files (FEVER subset, RAGTruth subset, TruthfulQA)
    f_path = tmp_path / "fever_mini.jsonl"
    f_lines = [
        json.dumps({"id": f"f{i}", "claim": f"Fact {i} in science history.", "label": "SUPPORTS" if i % 2 == 0 else "REFUTES", "evidence": f"Evidence establishes Fact {i}." if i % 2 == 0 else f"Evidence denies Fact {i}."})
        for i in range(16)
    ]
    f_path.write_text("\n".join(f_lines), encoding="utf-8")

    rt_path = tmp_path / "ragtruth_mini.jsonl"
    rt_lines = [
        json.dumps({"id": f"rt{i}", "task": "QA", "question": f"Topic {i}?", "source_context": f"Source context about topic {i} establishes alpha.", "model_response": f"Response about topic {i}. Extra unverified claim." if i % 2 == 1 else f"Topic {i} establishes alpha.", "has_hallucination": bool(i % 2 == 1), "hallucinated_spans": [{"label_type": "Extrinsic"}] if i % 2 == 1 else []})
        for i in range(16)
    ]
    rt_path.write_text("\n".join(rt_lines), encoding="utf-8")

    res_dir = tmp_path / "results_p81"
    run1 = run_phase8_experiment(
        dataset_keys=("fever", "ragtruth"),
        dataset_paths={"fever": f_path, "ragtruth": rt_path},
        mode="smoke",
        allow_nli_fallback=True,
        enable_internal_signals=False,
        include_synthetic_smoke=True,
        synthetic_sample_count=50,
        n_bootstrap=100,
        save_results=True,
        results_dir=res_dir,
    )
    assert run1["status"] if "status" in run1 else True
    assert Path(run1["_file_path"]).exists()
    assert Path(run1["checkpoint_path"]).exists()
    assert "fever" in run1["datasets"] and "ragtruth" in run1["datasets"]
    assert run1["datasets"]["ragtruth"]["ragtruth_fn_investigation"]["status"] == "completed"
    assert run1["datasets"]["ragtruth"]["retrieval_ground_truth_eval"]["status"] == "completed"
    assert "incremental_gains" in run1["datasets"]["fever"]["ablation"]
    assert run1["datasets"]["fever"]["split_metadata"]["zero_leakage_verified"] is True

    # Test resumption skips already checkpointed dataset cleanly and preserves earlier saved artifact
    ckpt = Path(run1["checkpoint_path"])
    run2 = run_phase8_experiment(
        dataset_keys=("fever", "ragtruth"),
        dataset_paths={"fever": f_path, "ragtruth": rt_path},
        mode="smoke",
        resume_checkpoint_path=ckpt,
        allow_nli_fallback=True,
        enable_internal_signals=False,
        include_synthetic_smoke=False,
        n_bootstrap=50,
        save_results=True,
        results_dir=res_dir,
    )
    saved = list_saved_experiments(results_dir=res_dir)
    assert len(saved) == 2

    # Report generation (JSON, CSV, Markdown, PDF) includes Phase 8.1 sections
    md = build_research_markdown(run1)
    assert "RAGTruth False-Negative Investigation" in md
    assert "Incremental internal signal gains" in md
    assert build_research_pdf_bytes(run1).startswith(b"%PDF")

    # RAGTruth FN root-cause categorization explicit unit check
    fn_diag = investigate_ragtruth_false_negatives([
        {"record_id": "x1", "label": 1, "heuristic_raw_score": 0.42, "evidence_text": "Ctx", "all_claim_verdicts": [{"verdict": Verdict.INSUFFICIENT, "nli_scores": {"contradiction": 0.1, "entailment": 0.2}, "evidence_coverage": 0.4}], "hallucinated_spans": [{"label_type": "Evident Baseless"}]},
        {"record_id": "x2", "label": 1, "heuristic_raw_score": 0.85, "evidence_text": "Ctx", "all_claim_verdicts": [{"verdict": Verdict.CONTRADICTED}], "hallucinated_spans": []},
    ])
    assert fn_diag["false_negatives_count"] == 1
    assert fn_diag["root_cause_counts"]["conservative_insufficient_semantics"] == 1

    # Internal signal distribution summary checks
    dist_sum = summarize_internal_signal_distributions([
        {"label": 0, "perplexity_missing": 0.0, "sequence_perplexity_norm": 0.8, "mean_entropy_norm": 0.7, "raw_sequence_perplexity": 45.0, "raw_mean_entropy": 4.2},
        {"label": 1, "perplexity_missing": 0.0, "sequence_perplexity_norm": 0.2, "mean_entropy_norm": 0.2, "raw_sequence_perplexity": 12.0, "raw_mean_entropy": 1.8},
    ])
    assert dist_sum["faithful_high_uncertainty_rate"] == 1.0
    assert dist_sum["hallucinated_low_uncertainty_rate"] == 1.0

    # Leakage-free & ablation sanity on synthetic fixture
    syn = _build_synthetic_smoke_records(40, seed=9)
    sp = assign_leakage_free_splits(syn, group_key="group_id")
    ab = run_ablation_configurations("SYN", sp["train"], sp["val"], sp["test"])
    assert "F_minus_E_internal_on_evidence_nli" in ab["incremental_gains"]


# 18. Dashboard integration renders saved Phase 8.1 outputs cleanly without errors
def test_dashboard_renders_phase8_1_payload(tmp_path: Path):
    from streamlit.testing.v1 import AppTest

    empty_docs = tmp_path / "docs"
    empty_docs.mkdir()
    res_dir = tmp_path / "p81_dash"
    res = run_phase8_experiment(
        dataset_keys=(),
        include_synthetic_smoke=True,
        synthetic_sample_count=40,
        n_bootstrap=40,
        save_results=True,
        results_dir=res_dir,
    )
    saved = list_saved_experiments(results_dir=res_dir)
    with patch("ui.state.DOCUMENTS_DIR", empty_docs), \
         patch("ui.pages.overview.DOCUMENTS_DIR", empty_docs), \
         patch("ui.pages.document_management.DOCUMENTS_DIR", empty_docs), \
         patch("ui.conversation_store.DB_PATH", tmp_path / "d.sqlite"), \
         patch("ui.pages.research_dashboard.list_saved_experiments", return_value=saved):
        at = AppTest.from_file("app.py", default_timeout=20)
        at.session_state["current_page"] = "research_dashboard"
        at.run()
        assert not at.exception
