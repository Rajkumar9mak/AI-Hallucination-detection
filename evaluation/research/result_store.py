"""
Immutable experiment result store for Phase 8 research evaluations.

Saves timestamped, ID-keyed runs under ``data/results/research/`` so previous
runs are never silently overwritten, alongside complete reproducibility metadata
(software versions, CPU hardware info, dataset checksums, split IDs, config).
"""

import csv
import importlib.metadata
import io
import json
import platform
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from config.settings import RESULTS_DIR
from verification.risk.feature_extractor import FEATURE_SCHEMA_VERSION

RESEARCH_RESULTS_DIR = RESULTS_DIR / "research"

ALLOWED_EXPERIMENT_CATEGORIES = (
    "real_benchmark",
    "diagnostic_subset",
    "synthetic_stress_test",
    "unit_test",
    "experimental_model",
    "production_model",
)


def collect_environment_metadata() -> dict[str, Any]:
    """Capture software dependency versions and CPU hardware metadata safely."""
    pkg_versions: dict[str, Optional[str]] = {}
    for pkg in (
        "python",
        "numpy",
        "scikit-learn",
        "scipy",
        "torch",
        "transformers",
        "sentence-transformers",
        "faiss-cpu",
        "rank-bm25",
        "streamlit",
        "pymupdf",
    ):
        if pkg == "python":
            pkg_versions[pkg] = platform.python_version()
        else:
            try:
                pkg_versions[pkg] = importlib.metadata.version(pkg)
            except Exception:
                pkg_versions[pkg] = None

    return {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "processor": platform.processor() or "CPU",
        "cpu_count": __import__("os").cpu_count(),
        "execution_device": "cpu",
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "software_versions": pkg_versions,
    }


def make_experiment_id(prefix: str = "p8exp") -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{ts}_{uuid.uuid4().hex[:6]}"


def save_experiment_result(
    payload: dict[str, Any],
    results_dir: Optional[Path] = None,
    overwrite: bool = False,
) -> Path:
    """
    Persist a Phase 8 experiment run to ``results_dir / f'{experiment_id}.json'``.
    Refuses to overwrite existing files unless ``overwrite=True`` explicitly.
    """
    out_dir = Path(results_dir) if results_dir else RESEARCH_RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    exp_id = str(payload.get("experiment_id") or make_experiment_id())
    payload["experiment_id"] = exp_id
    target = out_dir / f"{exp_id}.json"
    if target.exists() and not overwrite:
        # Preserve immutability by appending unique suffix
        exp_id = f"{exp_id}_{uuid.uuid4().hex[:4]}"
        payload["experiment_id"] = exp_id
        target = out_dir / f"{exp_id}.json"

    target.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return target


def export_experiment_metrics_csv(payload: dict[str, Any]) -> str:
    """Flatten baseline and ablation evaluation tables into a downloadable CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "Experiment ID",
        "Category",
        "Dataset",
        "Section",
        "Config / Model",
        "Status",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "Macro F1",
        "Balanced Accuracy",
        "MCC",
        "ROC-AUC",
        "PR-AUC",
        "Brier Score",
        "ECE",
        "MCE",
        "Runtime (ms)",
    ])

    exp_id = payload.get("experiment_id", "")
    cat = payload.get("experiment_category", "")
    for ds_name, ds_res in (payload.get("datasets") or {}).items():
        if not isinstance(ds_res, dict):
            continue
        for sec_name, block in (("Baseline", ds_res.get("baselines", {}).get("models", {})), ("Ablation", ds_res.get("ablation", {}).get("experiments", {}))):
            if not isinstance(block, dict):
                continue
            for model_key, m in block.items():
                if not isinstance(m, dict):
                    continue
                writer.writerow([
                    exp_id,
                    cat,
                    ds_name,
                    sec_name,
                    m.get("model_name") or m.get("label") or model_key,
                    m.get("status", "N/A"),
                    m.get("accuracy") if m.get("accuracy") is not None else "N/A",
                    m.get("precision") if m.get("precision") is not None else "N/A",
                    m.get("recall") if m.get("recall") is not None else "N/A",
                    m.get("f1") if m.get("f1") is not None else "N/A",
                    m.get("macro_f1") if m.get("macro_f1") is not None else "N/A",
                    m.get("balanced_accuracy") if m.get("balanced_accuracy") is not None else "N/A",
                    m.get("mcc") if m.get("mcc") is not None else "N/A",
                    m.get("roc_auc") if m.get("roc_auc") is not None else "N/A",
                    m.get("pr_auc") if m.get("pr_auc") is not None else "N/A",
                    m.get("brier_score") if m.get("brier_score") is not None else "N/A",
                    m.get("ece") if m.get("ece") is not None else "N/A",
                    m.get("mce") if m.get("mce") is not None else "N/A",
                    m.get("runtime_ms") if m.get("runtime_ms") is not None else (
                        round(float(m.get("train_time_seconds", 0.0)) * 1000.0, 2) if m.get("train_time_seconds") is not None else "N/A"
                    ),
                ])
    return buf.getvalue()


def list_saved_experiments(results_dir: Optional[Path] = None) -> list[dict[str, Any]]:
    """Return saved Phase 8 experiment payloads ordered newest-first."""
    out_dir = Path(results_dir) if results_dir else RESEARCH_RESULTS_DIR
    if not out_dir.exists():
        return []
    runs: list[dict[str, Any]] = []
    for p in sorted(out_dir.glob("*.json"), reverse=True):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("experiment_id"):
                data["_file_path"] = str(p)
                runs.append(data)
        except Exception:
            continue
    return runs


def load_experiment_config_for_rerun(experiment_id: str, results_dir: Optional[Path] = None) -> Optional[dict[str, Any]]:
    """Load saved ``config`` dictionary for deterministic rerun of an earlier experiment."""
    for item in list_saved_experiments(results_dir=results_dir):
        if item.get("experiment_id") == experiment_id:
            return item.get("config")
    return None
