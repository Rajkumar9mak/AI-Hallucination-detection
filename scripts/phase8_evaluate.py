"""
CLI entrypoint for Phase 8 reproducible research evaluation & report generation.

Usage:
    python scripts/phase8_evaluate.py --datasets fever ragtruth fava truthfulqa
    python scripts/phase8_evaluate.py --smoke-only
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.research.benchmark_runner import run_phase8_experiment
from evaluation.research.research_report import generate_all_report_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8 / 8.1 Reproducible Research Evaluation Runner")
    parser.add_argument("--datasets", nargs="+", default=["fever", "ragtruth", "fava", "truthfulqa"])
    parser.add_argument("--mode", choices=["smoke", "diagnostic", "research"], default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint JSON to resume")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-bootstrap", type=int, default=400)
    parser.add_argument("--no-synthetic", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--no-fallback", action="store_true")
    parser.add_argument("--disable-internal-signals", action="store_true")
    args = parser.parse_args()

    keys = () if args.smoke_only else tuple(args.datasets)
    payload = run_phase8_experiment(
        dataset_keys=keys,
        max_samples_per_dataset=args.max_samples,
        mode=args.mode,
        resume_checkpoint_path=Path(args.resume) if args.resume else None,
        include_synthetic_smoke=not args.no_synthetic,
        allow_nli_fallback=not args.no_fallback,
        enable_internal_signals=not args.disable_internal_signals,
        random_state=args.seed,
        n_bootstrap=args.n_bootstrap,
        save_results=True,
    )
    paths = generate_all_report_files(payload)

    print(f"Experiment ID: {payload['experiment_id']}")
    print(f"Category:      {payload['experiment_category']}")
    print(f"Duration:      {payload['duration_seconds']}s")
    print(f"Generated Reports: {paths}")
    for m in payload.get("missing_datasets") or []:
        print(f"Missing Dataset: {m['dataset_name']} -> {m['error']}")


if __name__ == "__main__":
    main()
