"""
Phase 6 CPU Performance & Reproducibility Benchmark.

Measures actual execution latency and memory footprint on the Windows CPU
environment across:
- Feature extraction throughput
- Heuristic aggregation latency
- Logistic Regression / Random Forest / Gradient Boosting training & inference
- Platt & Isotonic calibration fitting & scoring
- Explanation & report generation
- Artifact persistence & loading validation

Records dataset versions, schema version, random seeds, and system hardware facts,
writing output cleanly to ``data/results/phase6_benchmark_latest.json``.
"""

import ctypes
import ctypes.wintypes
import json
import os
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from verification.risk.aggregator import calculate_answer_risk, calculate_claim_risk, calculate_heuristic_risk
from verification.risk.calibration import calibrate_risk_probability, fit_isotonic_calibration, fit_platt_scaling
from verification.risk.evaluation import evaluate_risk_predictions
from verification.risk.explanation import explain_risk_prediction
from verification.risk.feature_extractor import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, extract_risk_features
from verification.risk.meta_classifier import RiskMetaClassifier
from verification.risk.report import build_risk_report
from verification.risk.splits import leakage_free_split
from evaluation.datasets import get_dataset_metadata


def _get_process_rss_mb() -> float:
    """Read current Windows process WorkingSetSize in MB without extra dependencies."""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        hproc = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(counters), counters.cb):
            return round(counters.WorkingSetSize / (1024.0 * 1024.0), 2)
    return 0.0


def _make_sample_verdict(idx: int) -> dict:
    is_con = idx % 2 == 1
    return {
        "claim_id": f"bench_{idx}",
        "claim_text": f"Benchmark claim {idx} states value {idx * 10}.",
        "claim_types": ["numerical"],
        "verdict": "Contradicted" if is_con else "Supported",
        "evidence_coverage": 0.4 if is_con else 0.85,
        "model_confidence": 0.88,
        "nli_scores": {
            "entailment": 0.10 if is_con else 0.88,
            "contradiction": 0.82 if is_con else 0.05,
            "neutral": 0.08 if is_con else 0.07,
        },
        "supporting_evidence": [] if is_con else [{"chunk_id": "e1", "source_name": "doc.pdf", "page_number": 1}],
        "contradicting_evidence": [{"chunk_id": "e2", "source_name": "doc.pdf", "page_number": 2}] if is_con else [],
        "evidence": [{"chunk_id": "e1", "source_name": "doc.pdf", "page_number": 1}],
        "numerical_checks": [{"status": "contradicted"}] if (is_con and idx % 4 == 1) else [],
        "entity_checks": [],
        "semantic_consistency_flags": [],
        "is_fallback": False,
        "unverified": False,
    }


def run_benchmark(n_samples: int = 200) -> dict:
    rss_start = _get_process_rss_mb()

    # 1. Feature extraction timing
    raw_verdicts = [_make_sample_verdict(i) for i in range(n_samples)]
    t0 = time.perf_counter()
    features = [extract_risk_features(v) for v in raw_verdicts]
    for i, f in enumerate(features):
        f["label"] = i % 2
        f["doc_group"] = f"doc_{i // 4}"
    feat_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Heuristic scoring timing
    t0 = time.perf_counter()
    heur_results = [calculate_heuristic_risk(f) for f in features]
    heur_ms = (time.perf_counter() - t0) * 1000.0

    # 3. Leakage-free split
    split = leakage_free_split(features, label_key="label", group_key="doc_group", random_state=42)
    y_train = [r["label"] for r in split["train"]]
    y_val = [r["label"] for r in split["val"]]
    y_test = [r["label"] for r in split["test"]]

    # 4. Meta-classifiers fit & inference timing
    model_timings: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        for mtype in ("logistic_regression", "random_forest", "gradient_boosting"):
            clf = RiskMetaClassifier(model_type=mtype, random_state=42)
            t_fit = time.perf_counter()
            clf.fit(split["train"], y_train, dataset_name="synthetic_cpu_benchmark", dataset_version="v1")
            fit_ms = (time.perf_counter() - t_fit) * 1000.0

            t_inf = time.perf_counter()
            val_scores = clf.predict_raw_scores(split["val"])
            test_scores = clf.predict_raw_scores(split["test"])
            inf_ms = (time.perf_counter() - t_inf) * 1000.0

            platt = fit_platt_scaling(val_scores, y_val, min_samples=12)
            iso = fit_isotonic_calibration(val_scores, y_val, min_samples=30)
            cal_probs, cal_ok = calibrate_risk_probability(test_scores, calibrator=platt)

            eval_m = evaluate_risk_predictions(
                y_test, cal_probs if (cal_ok and cal_probs) else test_scores, threshold=0.5
            )
            saved_file = clf.save(Path(tmpdir))
            loaded = RiskMetaClassifier.load(saved_file)
            assert loaded.schema_version == FEATURE_SCHEMA_VERSION

            model_timings[mtype] = {
                "fit_ms": round(fit_ms, 3),
                "val_plus_test_infer_ms": round(inf_ms, 3),
                "platt_calibrated": platt["is_calibrated"],
                "isotonic_calibrated": iso["is_calibrated"],
                "synthetic_test_f1": eval_m["f1"],
                "synthetic_test_brier": eval_m["calibration"]["brier_score"],
            }

            if mtype == "logistic_regression":
                t_exp = time.perf_counter()
                for f_item, v_item in zip(split["test"], raw_verdicts[: len(split["test"])]):
                    cr = calculate_claim_risk(f_item, meta_classifier=clf, calibrator=platt)
                    exp = explain_risk_prediction(f_item, cr, meta_classifier=clf)
                    _ = build_risk_report(v_item, f_item, cr, explanation=exp)
                _ = calculate_answer_risk([cr])
                exp_ms = (time.perf_counter() - t_exp) * 1000.0

    rss_end = _get_process_rss_mb()

    datasets_dir = PROJECT_ROOT / "data" / "datasets"
    fever_meta = get_dataset_metadata("FEVER", datasets_dir / "fever_subset.jsonl")
    rag_meta = get_dataset_metadata("RAGTruth", datasets_dir / "ragtruth_subset.jsonl")

    benchmark = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "device": "cpu",
        },
        "reproducibility": {
            "schema_version": FEATURE_SCHEMA_VERSION,
            "feature_count": len(FEATURE_NAMES),
            "random_state": 42,
            "fever_dataset_version": fever_meta["dataset_version"],
            "ragtruth_dataset_version": rag_meta["dataset_version"],
        },
        "latency_ms": {
            "extract_features_total": round(feat_ms, 3),
            "extract_features_per_claim": round(feat_ms / n_samples, 4),
            "heuristic_risk_total": round(heur_ms, 3),
            "heuristic_risk_per_claim": round(heur_ms / n_samples, 4),
            "explain_and_report_test_split": round(exp_ms, 3),
        },
        "models_synthetic_timing": model_timings,
        "memory_rss_mb": {
            "start": rss_start,
            "peak_after_fit": rss_end,
            "delta": round(rss_end - rss_start, 2),
        },
        "note": "Timing and model metrics above use synthetic CPU records to benchmark latency cleanly offline.",
    }

    out_dir = PROJECT_ROOT / "data" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "phase6_benchmark_latest.json").write_text(json.dumps(benchmark, indent=2), encoding="utf-8")
    return benchmark


if __name__ == "__main__":
    res = run_benchmark()
    print("=== Phase 6 CPU Benchmark ===")
    print(f"Python: {res['environment']['python']} | Device: {res['environment']['device']}")
    print(f"Schema: {res['reproducibility']['schema_version']} ({res['reproducibility']['feature_count']} features)")
    print(
        f"Feature extraction: {res['latency_ms']['extract_features_per_claim']} ms/claim | "
        f"Heuristic risk: {res['latency_ms']['heuristic_risk_per_claim']} ms/claim"
    )
    for m, d in res["models_synthetic_timing"].items():
        print(
            f"  {m:20s} | fit={d['fit_ms']}ms infer={d['val_plus_test_infer_ms']}ms "
            f"platt={d['platt_calibrated']} iso={d['isotonic_calibrated']}"
        )
    print(f"RAM RSS: start={res['memory_rss_mb']['start']} MB -> end={res['memory_rss_mb']['peak_after_fit']} MB")
