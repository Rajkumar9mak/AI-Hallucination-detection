"""
Cross-dataset generalization evaluator for Phase 8.

Trains classifiers strictly on source-dataset training splits and evaluates
zero-shot transfer on target datasets whose binary hallucination labels share
compatible operational semantics (never combining incompatible tasks silently).
"""

from typing import Any

from evaluation.research.baselines import fit_and_transform_splits
from evaluation.research.metrics import compute_classification_metrics
from verification.risk.feature_extractor import FEATURE_NAMES
from verification.risk.meta_classifier import RiskMetaClassifier


def evaluate_cross_dataset_transfer(
    datasets_by_name: dict[str, dict[str, Any]],
    model_type: str = "logistic_regression",
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Evaluate within-dataset vs cross-dataset binary generalization for every
    ordered pair `(source, target)` where source training data has both classes.

    Args:
        datasets_by_name: Mapping `name -> {"train": [...], "test": [...], "evidence_mode": str}`.
    """
    pairs: list[dict[str, Any]] = []
    names = sorted(datasets_by_name.keys())
    if len(names) < 2:
        return {
            "status": "unavailable",
            "reason": "Need at least 2 compatible datasets to measure cross-dataset transfer.",
            "transfers": [],
        }

    for src in names:
        src_data = datasets_by_name[src]
        tr_recs = [r for r in src_data.get("train", []) if r.get("label") is not None]
        y_tr = [int(r["label"]) for r in tr_recs]
        if len(set(y_tr)) < 2 or len(tr_recs) < 4:
            pairs.append({
                "source": src,
                "target": "*",
                "status": "unavailable",
                "reason": f"Source `{src}` training split has insufficient size (n={len(tr_recs)}) or single class.",
            })
            continue

        _, tr_norm, _, _ = fit_and_transform_splits(tr_recs, [], [])
        clf = RiskMetaClassifier(model_type=model_type, feature_names=FEATURE_NAMES, random_state=random_state)
        clf.fit(tr_norm, y_tr)

        for tgt in names:
            tgt_data = datasets_by_name[tgt]
            te_recs = [r for r in tgt_data.get("test", []) if r.get("label") is not None]
            y_te = [int(r["label"]) for r in te_recs]
            if not y_te:
                pairs.append({
                    "source": src,
                    "target": tgt,
                    "status": "unavailable",
                    "reason": f"Target `{tgt}` test split has 0 labeled records.",
                })
                continue

            if tgt_data.get("evidence_mode") == "evidence_free" and src_data.get("evidence_mode") != "evidence_free":
                caveat = (
                    "Target dataset is evidence-free while source relies on retrieved/oracle evidence; "
                    "transfer gap reflects evidence absence rather than contradiction."
                )
            elif src != tgt:
                caveat = (
                    "Documented label harmonization: binary hallucinated/refuted (1) vs faithful/supported (0); "
                    "cross-domain shift expected between Wikipedia single claims and multi-sentence RAG responses."
                )
            else:
                caveat = "Within-dataset evaluation."

            _, _, _, te_norm = fit_and_transform_splits(tr_recs, [], te_recs)
            scores = clf.predict_raw_scores(te_norm)
            m = compute_classification_metrics(y_te, scores, threshold=0.5)
            pairs.append({
                "source": src,
                "target": tgt,
                "is_within_dataset": (src == tgt),
                "model_type": model_type,
                "n_train_source": len(tr_recs),
                "n_test_target": len(te_recs),
                "source_positive_rate": round(sum(y_tr) / len(y_tr), 4),
                "target_positive_rate": round(sum(y_te) / len(y_te), 4),
                "domain_shift_note": caveat,
                **m,
            })

    return {
        "status": "completed",
        "model_type": model_type,
        "transfers": pairs,
    }
