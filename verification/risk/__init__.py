"""
Phase 6 — Multi-Signal Risk Aggregation and Calibration subsystem.

Combines Phase 3 retrieval signals, Phase 4 claim-verification outputs, and
Phase 5 experimental internal-model signals into structured, explainable,
statistically evaluated hallucination-risk estimates without altering Phase 4
evidence-based operational verdicts.
"""

from verification.risk.aggregator import (
    RiskCategory,
    aggregate_risk_features,
    calculate_answer_risk,
    calculate_claim_risk,
    calculate_heuristic_risk,
)
from verification.risk.calibration import (
    calibrate_risk_probability,
    evaluate_calibration,
    fit_isotonic_calibration,
    fit_platt_scaling,
    load_calibrator,
    save_calibrator,
)
from verification.risk.evaluation import evaluate_risk_predictions
from verification.risk.explanation import explain_risk_prediction
from verification.risk.feature_extractor import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    extract_answer_risk_features,
    extract_risk_features,
)
from verification.risk.meta_classifier import RiskMetaClassifier
from verification.risk.normalization import (
    SignalNormalizer,
    normalize_entropy,
    normalize_evidence_confidence,
    normalize_hidden_state_features,
    normalize_nli_scores,
    normalize_perplexity,
    normalize_signal,
)
from verification.risk.report import build_answer_risk_report, build_risk_report
from verification.risk.splits import leakage_free_split

__all__ = [
    "FEATURE_NAMES",
    "FEATURE_SCHEMA_VERSION",
    "RiskCategory",
    "RiskMetaClassifier",
    "SignalNormalizer",
    "aggregate_risk_features",
    "build_answer_risk_report",
    "build_risk_report",
    "calculate_answer_risk",
    "calculate_claim_risk",
    "calculate_heuristic_risk",
    "calibrate_risk_probability",
    "evaluate_calibration",
    "evaluate_risk_predictions",
    "explain_risk_prediction",
    "extract_answer_risk_features",
    "extract_risk_features",
    "fit_isotonic_calibration",
    "fit_platt_scaling",
    "leakage_free_split",
    "load_calibrator",
    "normalize_entropy",
    "normalize_evidence_confidence",
    "normalize_hidden_state_features",
    "normalize_nli_scores",
    "normalize_perplexity",
    "normalize_signal",
    "save_calibrator",
]
