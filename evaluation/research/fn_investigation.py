"""
Systematic RAGTruth false-negative root-cause analyzer for Phase 8.1.

Investigates false negatives cleanly across all six candidate mechanisms without
modifying Phase 4 operational verdict semantics (Insufficient Evidence != Contradicted)
and without fitting thresholds on held-out test sets.
"""

from collections import Counter
from typing import Any, Optional

from config.settings import Verdict
from evaluation.research.metrics import compute_classification_metrics


def investigate_ragtruth_false_negatives(
    records: list[dict[str, Any]],
    val_records: Optional[list[dict[str, Any]]] = None,
    test_records: Optional[list[dict[str, Any]]] = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """
    Inspect every RAGTruth hallucinated sample (``label == 1``) scoring below ``threshold``
    under the heuristic risk aggregator and diagnose exact root causes.
    """
    positives = [r for r in records if r.get("label") == 1]
    fn_cases = [r for r in positives if float(r.get("heuristic_raw_score", 0.5)) < threshold]

    cause_counts: Counter[str] = Counter()
    hallu_type_counts: Counter[str] = Counter()
    detailed_cases: list[dict[str, Any]] = []

    for rec in fn_cases:
        claims = rec.get("all_claim_verdicts") or []
        ev_text = (rec.get("evidence_text") or "").strip()
        spans = rec.get("hallucinated_spans") or []
        h_types = []
        for sp in spans:
            if isinstance(sp, dict) and sp.get("label_type"):
                ht = str(sp["label_type"])
                h_types.append(ht)
                hallu_type_counts[ht] += 1

        verdicts_list = [str(v.get("verdict", "")) for v in claims]
        nli_contras = [float((v.get("nli_scores") or {}).get("contradiction") or 0.0) for v in claims]
        nli_ents = [float((v.get("nli_scores") or {}).get("entailment") or 0.0) for v in claims]
        covs = [float(v.get("evidence_coverage") or 0.0) for v in claims]

        if not ev_text:
            primary_cause = "missing_retrieval_evidence"
            note = "Source context is empty; claim verification cannot detect extrinsic conflict."
        elif not claims:
            primary_cause = "claim_extraction_gap"
            note = "Zero atomic claims were extracted from the RAGTruth response."
        elif any(v == Verdict.CONTRADICTED for v in verdicts_list):
            primary_cause = "heuristic_threshold_or_aggregation"
            note = f"At least one claim was Contradicted, yet aggregate risk score {rec.get('heuristic_raw_score'):.3f} < {threshold}."
        elif any(v in (Verdict.INSUFFICIENT, Verdict.NOT_VERIFIABLE, Verdict.PARTIALLY_SUPPORTED) for v in verdicts_list):
            primary_cause = "conservative_insufficient_semantics"
            note = (
                "Extrinsic/ungrounded claim received Insufficient Evidence / Partially Supported "
                "(correctly NOT labeled Contradicted under Phase 4 semantics); heuristic risk stayed <= threshold."
            )
        elif max(nli_contras, default=0.0) < 0.35 and all(v == Verdict.SUPPORTED for v in verdicts_list):
            primary_cause = "nli_or_extraction_miss"
            note = "All extracted claims were rated Supported by NLI despite annotated hallucination spans."
        else:
            primary_cause = "other_boundary_case"
            note = "Boundary risk score near threshold without explicit contradiction trigger."

        cause_counts[primary_cause] += 1
        detailed_cases.append({
            "record_id": rec.get("record_id"),
            "task": rec.get("task") or (rec.get("fine_grained_categories") or ["General"])[0],
            "risk_score": round(float(rec.get("heuristic_raw_score", 0.0)), 4),
            "verdicts": verdicts_list,
            "max_nli_contradiction": round(max(nli_contras, default=0.0), 4),
            "min_nli_entailment": round(min(nli_ents, default=0.0), 4),
            "mean_evidence_coverage": round(sum(covs) / len(covs), 4) if covs else None,
            "hallucinated_spans_count": len(spans),
            "hallucination_types": h_types,
            "primary_cause": primary_cause,
            "explanation": note,
        })

    # Optional validation-only threshold sweep (NEVER tuned on test!)
    val_threshold_study: dict[str, Any] = {"status": "unavailable"}
    if val_records and len(val_records) >= 10 and len({r.get("label") for r in val_records if r.get("label") is not None}) >= 2:
        y_val = [int(r["label"]) for r in val_records if r.get("label") is not None]
        s_val = [float(r.get("heuristic_raw_score", 0.5)) for r in val_records if r.get("label") is not None]
        best_thr, best_f1 = threshold, -1.0
        for cand in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55):
            vm = compute_classification_metrics(y_val, s_val, threshold=cand)
            f1_v = float(vm.get("macro_f1") or 0.0)
            if f1_v > best_f1:
                best_f1 = f1_v
                best_thr = cand
        test_eval = None
        if test_records and len({r.get("label") for r in test_records if r.get("label") is not None}) >= 2:
            y_te = [int(r["label"]) for r in test_records if r.get("label") is not None]
            s_te = [float(r.get("heuristic_raw_score", 0.5)) for r in test_records if r.get("label") is not None]
            test_eval = compute_classification_metrics(y_te, s_te, threshold=best_thr)
        val_threshold_study = {
            "status": "completed",
            "val_selected_threshold": best_thr,
            "val_best_macro_f1": round(best_f1, 4),
            "held_out_test_at_val_threshold": test_eval,
            "scientific_note": "Threshold selected strictly on held-out validation split while preserving Phase 4 verdict semantics.",
        }

    return {
        "status": "completed",
        "total_positives": len(positives),
        "false_negatives_count": len(fn_cases),
        "false_negative_rate": round(len(fn_cases) / len(positives), 4) if positives else None,
        "root_cause_counts": dict(cause_counts),
        "hallucination_type_counts": dict(hallu_type_counts),
        "sample_cases": detailed_cases[:15],
        "validation_threshold_study": val_threshold_study,
    }

