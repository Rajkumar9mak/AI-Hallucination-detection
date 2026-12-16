"""
CLI entrypoint for Phase 8.2 Experimental Reliability & Independent Validation.

Usage (CPU-safe, offline cache mode):
    python scripts/phase8_2_evaluate.py --ragtruth-limit 100
    python scripts/phase8_2_evaluate.py --ragtruth-limit 300
"""

import argparse
import json
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.research.phase8_2_report import generate_phase8_2_report_files
from evaluation.research.phase8_2_runner import run_phase8_2_validation


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 8.2 Independent Validation & Benchmarks.")
    parser.add_argument("--ragtruth-limit", type=int, default=300, help="Staged RAGTruth whole-group cap (default: 300).")
    parser.add_argument("--retrieval-queries", type=int, default=400, help="Independent QA queries for retrieval eval.")
    parser.add_argument("--fava-limit", type=int, default=None, help="Optional FAVA raw limit (default: full 460).")
    parser.add_argument("--truthfulqa-limit", type=int, default=None, help="Optional TruthfulQA question limit (default: full 790).")
    parser.add_argument("--disable-internal-signals", action="store_true", help="Skip DistilGPT2 internal signal extraction.")
    parser.add_argument("--no-cache-reuse", action="store_true", help="Recompute Pass 1/Pass 2 instead of reusing enriched checkpoints.")
    parser.add_argument("--n-bootstrap", type=int, default=1000, help="Grouped bootstrap iterations (default: 1000).")
    parser.add_argument("--online", action="store_true", help="Allow HuggingFace Hub network requests instead of offline cache.")
    args = parser.parse_args()

    if not args.online:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    payload = run_phase8_2_validation(
        ragtruth_max_records=args.ragtruth_limit,
        ragtruth_retrieval_queries=args.retrieval_queries,
        fava_max_records=args.fava_limit,
        truthfulqa_max_records=args.truthfulqa_limit,
        enable_internal_signals=not args.disable_internal_signals,
        n_bootstrap=args.n_bootstrap,
        reuse_enriched_checkpoints=not args.no_cache_reuse,
    )
    artifacts = generate_phase8_2_report_files(payload)

    summary = {
        "experiment_id": payload.get("experiment_id"),
        "total_wall_seconds": payload.get("total_wall_seconds"),
        "artifacts": artifacts,
        "retrieval_mrr": {
            k: (v.get("metrics") or {}).get("mrr")
            for k, v in ((payload.get("independent_ragtruth_retrieval") or {}).get("methods") or {}).items()
        },
        "datasets": {
            dn: {
                "splits": db.get("split_sizes"),
                "arch_macro_f1": {
                    ak: av.get("macro_f1")
                    for ak, av in ((db.get("architecture_comparison") or {}).get("architectures") or {}).items()
                    if av.get("status") == "completed"
                },
            }
            for dn, db in (payload.get("datasets") or {}).items()
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
