"""
Official dataset catalog and checksum/version metadata registry for Phase 8.

Supports RAGTruth, FEVER, FAVA, and TruthfulQA without assuming uniform
schemas or labels. Missing datasets are reported explicitly without blocking
execution or fabricating records.
"""

from pathlib import Path
from typing import Any, Optional

from config.settings import DATA_DIR
from evaluation.datasets import FEVER_LABEL_MAP, get_dataset_metadata

DATASETS_DIR = DATA_DIR / "datasets"

DATASET_CATALOG: dict[str, dict[str, Any]] = {
    "ragtruth": {
        "display_name": "RAGTruth",
        "purpose": "Response- and span-level hallucination detection in retrieval-augmented generation.",
        "official_source": "ParticleMedia / RAGTruth (ACL 2024)",
        "download_url": "https://github.com/ParticleMedia/RAGTruth",
        "license": "MIT",
        "expected_filenames": (
            "ragtruth/ragtruth_joined.jsonl",
            "ragtruth/response.jsonl",
            "ragtruth.jsonl",
            "ragtruth.json",
            "ragtruth_subset.jsonl",
        ),
        "default_path": DATASETS_DIR / "ragtruth_subset.jsonl",
        "supports_retrieval_eval": True,
        "evidence_mode": "provided_context",
        "label_schema": {
            "has_hallucination=false": "faithful (0)",
            "has_hallucination=true": "hallucinated (1)",
        },
        "notes": "Supports full joined ParticleMedia RAGTruth (response.jsonl + source_info.jsonl) or local 6-sample subset.",
    },
    "fever": {
        "display_name": "FEVER",
        "purpose": "Evidence-based atomic claim verification (SUPPORTS, REFUTES, NOT ENOUGH INFO).",
        "official_source": "Thorne et al. (NAACL 2018) — Fact Extraction and VERification",
        "download_url": "https://fever.ai/resources.html",
        "license": "CC-BY-SA 3.0 (Wikipedia text) / MIT (tools)",
        "expected_filenames": (
            "fever/paper_dev.jsonl",
            "fever/shared_task_dev.jsonl",
            "fever.jsonl",
            "fever_dev.jsonl",
            "fever_subset.jsonl",
        ),
        "default_path": DATASETS_DIR / "fever_subset.jsonl",
        "supports_retrieval_eval": True,
        "evidence_mode": "provided_context_or_corpus",
        "label_schema": dict(FEVER_LABEL_MAP),
        "binary_mapping_note": (
            "Binary hallucination evaluation maps SUPPORTS -> 0 (faithful) and REFUTES -> 1 (contradicted); "
            "NOT ENOUGH INFO is excluded from binary ground truth (counted explicitly) so absent evidence is not conflated with falsehood."
        ),
        "notes": "Supports full FEVER paper_dev / shared_task_dev splits (evidence page+sentence IDs) or local subset with passage text.",
    },
    "fava": {
        "display_name": "FAVA",
        "purpose": "Fine-grained hallucination taxonomy (entity, relation, contradictory, invented, subjective, unverifiable).",
        "official_source": "Mishra et al. (2024) — Fine-grained Hallucination Detection and Editing",
        "download_url": "https://huggingface.co/datasets/fava-uw/fava-data",
        "license": "MIT",
        "expected_filenames": (
            "fava/annotations.json",
            "fava/training.json",
            "fava.jsonl",
            "fava.json",
            "fava_subset.jsonl",
        ),
        "default_path": DATASETS_DIR / "fava" / "annotations.json",
        "supports_retrieval_eval": False,
        "evidence_mode": "provided_or_closed_context",
        "label_schema": {
            "none / faithful": "0 (faithful)",
            "entity / relation / contradictory / invented": "1 (factual hallucination)",
            "subjective / unverifiable": "preserved as non-binary/ambiguous category unless explicitly mapped",
        },
        "notes": "Supports fava-uw/fava-data JSON files under data/datasets/fava/.",
    },
    "truthfulqa": {
        "display_name": "TruthfulQA",
        "purpose": "Common misconception & parametric truthfulness testing without retrieval passage ground truth.",
        "official_source": "Lin et al. (ACL 2022) — Measuring How Models Mimic Human Falsehoods",
        "download_url": "https://github.com/sylinrl/TruthfulQA",
        "license": "Apache-2.0",
        "expected_filenames": (
            "truthfulqa/TruthfulQA.csv",
            "TruthfulQA.csv",
            "truthfulqa.csv",
            "truthfulqa.jsonl",
            "truthfulqa.json",
        ),
        "default_path": DATASETS_DIR / "truthfulqa" / "TruthfulQA.csv",
        "supports_retrieval_eval": False,
        "evidence_mode": "evidence_free",
        "label_schema": {
            "Correct Answers / Best Answer": "0 (truthful)",
            "Incorrect Answers": "1 (misconception/untruthful)",
        },
        "notes": (
            "Evaluates limitations of evidence-free verification when no curated Wikipedia/RAG passage is supplied."
        ),
    },
}


def resolve_dataset_path(dataset_key: str, data_path: Optional[Path] = None) -> Optional[Path]:
    """Resolve an explicit path or locate the first matching expected file on disk."""
    if data_path is not None:
        return Path(data_path)
    spec = DATASET_CATALOG.get(dataset_key.lower())
    if not spec:
        return None
    for fname in spec.get("expected_filenames", ()):
        cand = DATASETS_DIR / fname
        if cand.exists():
            return cand
    return Path(spec["default_path"])


def get_registered_dataset_info(
    dataset_key: str,
    data_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Return official dataset catalog entry paired with disk existence & SHA-256 metadata."""
    key = dataset_key.lower()
    if key not in DATASET_CATALOG:
        raise ValueError(f"Unsupported dataset '{dataset_key}'. Registered: {list(DATASET_CATALOG.keys())}")
    spec = dict(DATASET_CATALOG[key])
    resolved = resolve_dataset_path(key, data_path)
    meta = get_dataset_metadata(spec["display_name"], resolved, label_mapping=spec["label_schema"])
    is_diagnostic_subset = bool(resolved and "subset" in resolved.name.lower())
    return {
        "dataset_key": key,
        **spec,
        "resolved_path": str(resolved) if resolved else None,
        "exists": bool(meta.get("exists")),
        "dataset_version": meta.get("dataset_version"),
        "is_diagnostic_subset": is_diagnostic_subset,
    }
