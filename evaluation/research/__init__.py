"""
Phase 8 Research Validation, Benchmarking, and Experimental Evaluation framework.

Provides strictly separated, leakage-free benchmark adapters, baselines,
statistical reliability tests, ablation A-G pipelines, error analysis,
CPU performance telemetry, and multi-format research report generation.
"""

from evaluation.research.dataset_registry import DATASET_CATALOG, get_registered_dataset_info
from evaluation.research.dataset_adapters import load_and_adapt_dataset

__all__ = [
    "DATASET_CATALOG",
    "get_registered_dataset_info",
    "load_and_adapt_dataset",
]
