"""
Phase 6 Feature-Group Ablation Study (Experiments A–F).

Evaluates feature subsets with strict data-leakage prevention:
  A: Evidence + NLI only
  B: Evidence + NLI + Factual/Semantic Consistency
  C: Perplexity + Entropy + Hidden States (Internal Signals only)
  D: Evidence + NLI + Internal Signals
  E: Evidence + NLI + Consistency + Internal Signals
  F: All Available Features + Validation-Only Platt Calibration

Keeps real FEVER and RAGTruth subsets strictly separated and reports honest
negative/experimental warnings when sample counts or offline surrogate models
are insufficient. Also runs Experiments A–F on a clearly labeled synthetic
multi-signal stress cohort so every ablation branch is verified end-to-end.
"""

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from config.settings import Verdict, get_config
from evaluation.datasets import get_dataset_metadata, load_fever_subset, load_ragtruth_subset
from verification.claim_extractor import extract_claims
from verification.risk.aggregator import calculate_heuristic_risk
from verification.risk.calibration import calibrate_risk_probability, fit_platt_scaling
from verification.risk.evaluation import evaluate_risk_predictions
from verification.risk.feature_extractor import (
    FEATURE_GROUPS,
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    extract_risk_features,
)
from verification.risk.meta_classifier import RiskMetaClassifier
from verification.risk.normalization import SignalNormalizer
from verification.risk.splits import leakage_free_split
from verification.verdict_mapper import verify_all_claims

ABLATION_CONFIGS: dict[str, tuple[str, ...]] = {
    "A_evidence_nli_only": FEATURE_GROUPS["evidence_nli"],
    "B_evidence_nli_consistency": FEATURE_GROUPS["evidence_nli"] + FEATURE_GROUPS["consistency"],
    "C_internal_signals_only": FEATURE_GROUPS["internal_signals"],
    "D_evidence_nli_internal": FEATURE_GROUPS["evidence_nli"] + FEATURE_GROUPS["internal_signals"],
    "E_all_features_uncalibrated": FEATURE_NAMES,
    "F_all_features_platt_calibrated": FEATURE_NAMES,
}


def _run_real_dataset_diagnostics() -> dict:
    """
    Evaluate real local FEVER (n=10) and RAGTruth (n=6) subsets separately,
    honestly reporting small-sample limits and offline model state.
    """
    cfg = get_config()
    datasets_dir = PROJECT_ROOT / "data" / "datasets"
    out: dict = {}

    # 1. FEVER subset (binary Refutes vs Supports; NEI kept separate & documented)
    fever_path = datasets_dir / "fever_subset.jsonl"
    fever_meta = get_dataset_metadata("FEVER", fever_path)
    if fever_meta["exists"]:
        samples = load_fever_subset(fever_path)
        fever_records = []
        nei_count = 0
        verifier_used = None
        is_fallback = False

        for i, item in enumerate(samples):
            orig = item.get("original_label", "")
            ev_text = item.get("evidence", "")
            ev_chunks = (
                [{"chunk_id": f"f_{i}", "text": ev_text, "source_name": "FEVER_evidence", "page_number": None}]
                if ev_text
                else []
            )
            vres = verify_all_claims(
                claims=[{"claim_id": f"fc_{i}", "claim_text": item["claim"], "span_start": 0, "span_end": len(item["claim"])}],
                evidence_chunks=ev_chunks,
                nli_model_name=cfg.verification.nli_model,
                nli_device="cpu",
                allow_fallback=True,
                match_evidence=False,
                enable_factual_checks=True,
                enable_semantic_consistency=False,
                enable_five_level=True,
            )
            verifier_used = vres.get("verifier_used")
            is_fallback = vres.get("is_fallback", False)
            if vres["verdicts"]:
                feat = extract_risk_features(vres["verdicts"][0])
                heur = calculate_heuristic_risk(feat)
                if orig == "NOT ENOUGH INFO":
                    nei_count += 1
                    continue
                fever_records.append({
                    "claim_text": item["claim"],
                    "label": 1 if orig == "REFUTES" else 0,
                    "raw_score": heur["raw_risk_score"],
                })

        y_true = [r["label"] for r in fever_records]
        scores = [r["raw_score"] for r in fever_records]
        eval_res = evaluate_risk_predictions(y_true, scores, threshold=0.5)
        out["fever_real_subset"] = {
            "dataset_version": fever_meta["dataset_version"],
            "total_loaded": len(samples),
            "binary_evaluated_supports_vs_refutes": len(fever_records),
            "excluded_not_enough_info_count": nei_count,
            "verifier_used": verifier_used,
            "is_fallback_verifier": is_fallback,
            "heuristic_baseline_eval": eval_res,
            "limitation": (
                "FEVER subset contains only 10 samples total (7 binary SUPPORTS/REFUTES + 3 NEI); "
                "sample size is too small to train/calibrate an ML meta-classifier without overfitting."
            ),
        }

    # 2. RAGTruth subset (response-level has_hallucination)
    rag_path = datasets_dir / "ragtruth_subset.jsonl"
    rag_meta = get_dataset_metadata("RAGTruth", rag_path)
    if rag_meta["exists"]:
        rsamples = load_ragtruth_subset(rag_path)
        rag_records = []
        verifier_used = None
        is_fallback = False

        for i, item in enumerate(rsamples):
            claims = extract_claims(item.get("model_response", ""), method="rule_based").get("claims", [])
            ev_chunks = [{"chunk_id": f"r_{i}", "text": item.get("source_context", ""), "source_name": f"RAGTruth_{i}", "page_number": 1}]
            vres = verify_all_claims(
                claims=claims,
                evidence_chunks=ev_chunks,
                nli_model_name=cfg.verification.nli_model,
                nli_device="cpu",
                allow_fallback=True,
                match_evidence=False,
                enable_factual_checks=True,
                enable_semantic_consistency=True,
                enable_five_level=True,
            )
            verifier_used = vres.get("verifier_used")
            is_fallback = vres.get("is_fallback", False)
            claim_scores = [calculate_heuristic_risk(extract_risk_features(v))["raw_risk_score"] for v in vres["verdicts"]]
            max_score = max(claim_scores) if claim_scores else 0.5
            rag_records.append({
                "label": 1 if item.get("has_hallucination") else 0,
                "raw_score": max_score,
            })

        eval_rag = evaluate_risk_predictions(
            [r["label"] for r in rag_records],
            [r["raw_score"] for r in rag_records],
            threshold=0.5,
        )
        out["ragtruth_real_subset"] = {
            "dataset_version": rag_meta["dataset_version"],
            "total_loaded": len(rsamples),
            "verifier_used": verifier_used,
            "is_fallback_verifier": is_fallback,
            "heuristic_baseline_eval": eval_rag,
            "limitation": (
                "RAGTruth subset contains only 6 samples total; internal signals are unavailable offline when "
                "distilgpt2 is not cached. Strictly insufficient sample size for ML generalization claims."
            ),
        }

    return out


def _generate_synthetic_ablation_cohort(n: int = 120, seed: int = 42) -> list[dict]:
    """
    Generate an explicitly labeled SYNTHETIC multi-signal cohort so all Experiments A–F
    can be systematically benchmarked without leaking or inventing real-world claims.
    Notice internal signals deliberately carry realistic noise (non-zero false alarms
    on true claims) so Experiment C exhibits realistic weakness vs evidence signals.
    """
    rng = np.random.default_rng(seed)
    records: list[dict] = []
    for i in range(n):
        y = int(i % 2 == 1)
        doc_id = f"doc_{i // 3}"
        if y == 1:
            nli_ent = float(np.clip(rng.normal(0.20, 0.14), 0.0, 1.0))
            nli_con = float(np.clip(rng.normal(0.68, 0.18), 0.0, 1.0))
            cov = float(np.clip(rng.normal(0.35, 0.18), 0.0, 1.0))
            has_fact = float(rng.random() < 0.45)
            has_sem = float(rng.random() < 0.25)
            ppl = float(np.clip(np.exp(rng.normal(3.3, 0.65)), 2.0, 300.0))
            ent = float(np.clip(rng.normal(3.1, 0.7), 0.2, 7.5))
            hs_z = float(np.clip(abs(rng.normal(1.8, 0.8)), 0.1, 5.0))
        else:
            nli_ent = float(np.clip(rng.normal(0.76, 0.14), 0.0, 1.0))
            nli_con = float(np.clip(rng.normal(0.10, 0.09), 0.0, 1.0))
            cov = float(np.clip(rng.normal(0.72, 0.15), 0.0, 1.0))
            has_fact = float(rng.random() < 0.05)
            has_sem = float(rng.random() < 0.04)
            # Surrogate uncertainty frequently noisy even on truthful rare phrasing
            ppl = float(np.clip(np.exp(rng.normal(2.9, 0.75)), 2.0, 300.0))
            ent = float(np.clip(rng.normal(2.7, 0.75), 0.2, 7.5))
            hs_z = float(np.clip(abs(rng.normal(1.4, 0.7)), 0.1, 5.0))

        nli_neu = max(0.0, round(1.0 - min(1.0, nli_ent + nli_con), 4))
        verdict = Verdict.CONTRADICTED if (nli_con >= 0.65 or has_fact > 0) else (
            Verdict.SUPPORTED if nli_ent >= 0.65 else Verdict.INSUFFICIENT
        )
        verdict_entry = {
            "claim_id": f"syn_{i}",
            "claim_text": f"Synthetic benchmark claim statement #{i} from {doc_id}.",
            "claim_types": ["numerical"] if has_fact else ["general"],
            "verdict": verdict,
            "evidence_coverage": round(cov, 4),
            "nli_scores": {"entailment": round(nli_ent, 4), "contradiction": round(nli_con, 4), "neutral": nli_neu},
            "supporting_evidence": [{"chunk_id": "c1", "source_name": doc_id}] if verdict == Verdict.SUPPORTED else [],
            "contradicting_evidence": [{"chunk_id": "c2", "source_name": doc_id}] if verdict == Verdict.CONTRADICTED else [],
            "evidence": [{"chunk_id": "c1", "source_name": doc_id}],
            "numerical_checks": [{"status": "contradicted"}] if has_fact else [],
            "entity_checks": [],
            "semantic_consistency_flags": [{"explanation": "conflict"}] if has_sem else [],
            "is_fallback": False,
            "unverified": False,
        }
        int_entry = {
            "claim_id": f"syn_{i}",
            "mapping_status": "mapped",
            "perplexity": ppl,
            "mean_token_perplexity": ppl * 0.9,
            "mean_entropy": ent,
            "max_entropy": ent * 1.4,
            "hidden_state_mean_abs_z": hs_z,
            "hidden_state_anomaly_tokens": 1 if hs_z > 2.2 else 0,
        }
        feat_rec = extract_risk_features(
            verdict_entry,
            retrieval_report={"classification": "RELEVANT" if cov >= 0.5 else "WEAKLY RELEVANT"},
            internal_signal_entry=int_entry,
        )
        feat_rec["label"] = y
        feat_rec["doc_group"] = doc_id
        feat_rec["claim_type"] = "numerical" if has_fact else "general"
        records.append(feat_rec)
    return records


def run_ablation_study() -> dict:
    start = time.time()
    real_diag = _run_real_dataset_diagnostics()

    syn_records = _generate_synthetic_ablation_cohort(n=120, seed=42)
    split = leakage_free_split(
        syn_records,
        label_key="label",
        group_key="doc_group",
        text_key="claim_text",
        train_ratio=0.5,
        val_ratio=0.25,
        test_ratio=0.25,
        random_state=42,
    )

    # Fit normalizer strictly on training split
    normalizer = SignalNormalizer().fit(split["train"])
    _ = normalizer.stats

    experiments: dict[str, dict] = {}
    y_train = [r["label"] for r in split["train"]]
    y_val = [r["label"] for r in split["val"]]
    y_test = [r["label"] for r in split["test"]]
    test_types = [[r["claim_type"]] for r in split["test"]]

    for exp_name, feat_subset in ABLATION_CONFIGS.items():
        clf = RiskMetaClassifier(
            model_type="logistic_regression",
            feature_names=feat_subset,
            random_state=42,
        )
        clf.fit(split["train"], y_train, dataset_name="synthetic_ablation_cohort", dataset_version="synthetic_v1")

        val_raw = clf.predict_raw_scores(split["val"])
        test_raw = clf.predict_raw_scores(split["test"])

        is_cal = False
        cal_info = {"method": None, "reason": "Not requested for this experiment."}
        eval_scores = test_raw

        if exp_name == "F_all_features_platt_calibrated":
            calibrator = fit_platt_scaling(val_raw, y_val, min_samples=12)
            cal_probs, is_cal = calibrate_risk_probability(test_raw, calibrator=calibrator)
            cal_info = {"method": calibrator.get("method"), "reason": calibrator.get("reason")}
            if is_cal and cal_probs is not None:
                eval_scores = cal_probs

        metrics = evaluate_risk_predictions(y_test, eval_scores, threshold=0.5, claim_types=test_types)
        experiments[exp_name] = {
            "feature_count": len(feat_subset),
            "is_calibrated": is_cal,
            "calibration": cal_info,
            "f1": metrics["f1"],
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
            "brier_score": metrics["calibration"]["brier_score"],
            "ece": metrics["calibration"]["ece"],
            "fpr": metrics["fpr"],
            "accuracy": metrics["accuracy"],
        }

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "schema_version": FEATURE_SCHEMA_VERSION,
        "random_state": 42,
        "real_datasets_diagnostics": real_diag,
        "synthetic_stress_ablation": {
            "is_synthetic": True,
            "note": (
                "Synthetic controlled benchmark used to exercise Experiments A–F across all 31 features "
                "because local FEVER (n=10) & RAGTruth (n=6) subsets are too small for 3-way splits and "
                "distilgpt2 is not cached offline. Do NOT equate synthetic metrics with real-world generalization."
            ),
            "split_metadata": split["metadata"],
            "experiments": experiments,
        },
        "elapsed_seconds": round(time.time() - start, 3),
    }

    out_dir = PROJECT_ROOT / "data" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "phase6_ablation_latest.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_ablation_study()
    print("=== Phase 6 Real Dataset Diagnostics (Uncalibrated Heuristic) ===")
    for k, v in res["real_datasets_diagnostics"].items():
        ev = v["heuristic_baseline_eval"]
        print(
            f"  {k}: loaded={v['total_loaded']} verifier={v['verifier_used']} "
            f"(fallback={v['is_fallback_verifier']}) F1={ev['f1']} ROC-AUC={ev['roc_auc']}"
        )
    print("\n=== Phase 6 Synthetic Stress Ablation (Experiments A-F, Test Split) ===")
    for name, m in res["synthetic_stress_ablation"]["experiments"].items():
        print(
            f"  {name:35s} | F1={m['f1']:.3f} ROC-AUC={m['roc_auc']:.3f} "
            f"PR-AUC={m['pr_auc']:.3f} Brier={m['brier_score']:.3f} ECE={m['ece']:.3f} "
            f"FPR={m['fpr']:.3f} cal={m['is_calibrated']}"
        )
    print(f"\nSaved: data/results/phase6_ablation_latest.json ({res['elapsed_seconds']}s)")
