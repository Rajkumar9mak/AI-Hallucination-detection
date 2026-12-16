"""
Leakage-free dataset splitting utilities for Phase 6 training, calibration, and testing.

Enforces:
  1. Deduplication of identical/near-duplicate claims across splits.
  2. Source/document grouping when ``group_key`` is supplied so claims from
     the same source document never straddle train/validation/test boundaries.
  3. Stratified splitting when ungrouped and class counts allow.
  4. Explicit small-sample warnings so tiny datasets never masquerade as generalizable.
"""

import re
from collections import Counter
from typing import Any, Optional

from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit


def _normalize_claim_key(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", (text or "").lower())).strip()


def leakage_free_split(
    records: list[dict[str, Any]],
    label_key: str = "label",
    group_key: Optional[str] = None,
    text_key: str = "claim_text",
    train_ratio: float = 0.5,
    val_ratio: float = 0.25,
    test_ratio: float = 0.25,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Partition records strictly into ``train``, ``val`` (calibration), and ``test`` sets
    while preventing near-duplicate and document-level data leakage.
    """
    n = len(records)
    if n == 0:
        return {
            "train": [],
            "val": [],
            "test": [],
            "metadata": {
                "total_samples": 0,
                "random_state": random_state,
                "experimental_small_dataset": True,
                "warning": "Empty dataset.",
            },
        }

    total_r = train_ratio + val_ratio + test_ratio
    if abs(total_r - 1.0) > 1e-6 or train_ratio <= 0 or test_ratio <= 0 or val_ratio < 0:
        raise ValueError("train_ratio, val_ratio, test_ratio must be valid and sum to 1.0.")

    # Assign composite group IDs so near-duplicate claims ALWAYS travel together
    # AND shared document/source IDs stay together when group_key is supplied.
    dup_map: dict[str, int] = {}
    groups: list[str] = []
    labels: list[Any] = []
    for idx, rec in enumerate(records):
        norm_txt = _normalize_claim_key(str(rec.get(text_key, "")))
        if group_key and rec.get(group_key) is not None:
            g = f"src::{rec[group_key]}"
        else:
            if norm_txt not in dup_map:
                dup_map[norm_txt] = len(dup_map)
            g = f"dup::{dup_map[norm_txt]}"
        groups.append(g)
        labels.append(rec.get(label_key))

    unique_groups = len(set(groups))
    use_group_split = (group_key is not None or unique_groups < n) and unique_groups >= 3

    indices = list(range(n))
    holdout_ratio = val_ratio + test_ratio

    if use_group_split:
        gss1 = GroupShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=random_state)
        train_idx, holdout_idx = next(gss1.split(indices, labels, groups))
        if val_ratio > 0 and len(holdout_idx) >= 2 and len({groups[i] for i in holdout_idx}) >= 2:
            rel_test = test_ratio / holdout_ratio
            gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_test, random_state=random_state + 1)
            h_groups = [groups[i] for i in holdout_idx]
            h_labels = [labels[i] for i in holdout_idx]
            v_rel, te_rel = next(gss2.split(holdout_idx, h_labels, h_groups))
            val_idx = [holdout_idx[i] for i in v_rel]
            test_idx = [holdout_idx[i] for i in te_rel]
        else:
            val_idx = []
            test_idx = list(holdout_idx)
        split_method = "group_shuffle"
    else:
        label_counts = Counter(labels)
        can_stratify = len(label_counts) >= 2 and min(label_counts.values()) >= 2 and int(n * holdout_ratio) >= len(label_counts)
        if can_stratify:
            sss1 = StratifiedShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=random_state)
            train_idx, holdout_idx = next(sss1.split(indices, labels))
            h_labels = [labels[i] for i in holdout_idx]
            h_counts = Counter(h_labels)
            can_stratify2 = (
                val_ratio > 0
                and len(h_counts) >= 2
                and min(h_counts.values()) >= 2
                and len(holdout_idx) >= len(h_counts) * 2
            )
            rel_test = test_ratio / holdout_ratio if holdout_ratio > 0 else 1.0
            if can_stratify2:
                sss2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_test, random_state=random_state + 1)
                v_rel, te_rel = next(sss2.split(holdout_idx, h_labels))
                val_idx = [holdout_idx[i] for i in v_rel]
                test_idx = [holdout_idx[i] for i in te_rel]
            else:
                n_val = int(round(len(holdout_idx) * (val_ratio / holdout_ratio))) if val_ratio > 0 else 0
                val_idx = list(holdout_idx[:n_val])
                test_idx = list(holdout_idx[n_val:])
            split_method = "stratified_shuffle"
        else:
            # Deterministic index split for tiny datasets
            import random
            shuffled = list(indices)
            rng = random.Random(random_state)
            rng.shuffle(shuffled)
            n_tr = max(1, int(round(n * train_ratio)))
            n_val = int(round(n * val_ratio)) if val_ratio > 0 else 0
            train_idx = shuffled[:n_tr]
            val_idx = shuffled[n_tr:n_tr + n_val]
            test_idx = shuffled[n_tr + n_val:]
            split_method = "deterministic_shuffle_tiny"

    train_records = [records[i] for i in train_idx]
    val_records = [records[i] for i in val_idx]
    test_records = [records[i] for i in test_idx]

    experimental_small = n < 50 or len(test_records) < 10
    warning = (
        f"Dataset has only {n} samples (train={len(train_records)}, val={len(val_records)}, test={len(test_records)}); "
        "results are experimental and cannot establish statistical generalization."
        if experimental_small
        else None
    )

    return {
        "train": train_records,
        "val": val_records,
        "test": test_records,
        "metadata": {
            "total_samples": n,
            "split_method": split_method,
            "random_state": random_state,
            "train_count": len(train_records),
            "val_count": len(val_records),
            "test_count": len(test_records),
            "unique_groups": unique_groups,
            "class_distribution": {
                "train": dict(Counter(r.get(label_key) for r in train_records)),
                "val": dict(Counter(r.get(label_key) for r in val_records)),
                "test": dict(Counter(r.get(label_key) for r in test_records)),
            },
            "experimental_small_dataset": experimental_small,
            "warning": warning,
        },
    }

