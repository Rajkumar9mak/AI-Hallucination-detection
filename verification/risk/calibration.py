"""
Probability calibration for Phase 6 risk scores (Platt scaling & Isotonic regression).

Enforces strict separation: calibrators are fitted ONLY on validation predictions
(never on training predictions or test sets). When the validation dataset is too
small or lacks both classes, returns an explicit uncalibrated status rather than
fitting brittle parameters and claiming calibrated probabilities.
"""

import json
import math
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from verification.risk.feature_extractor import FEATURE_SCHEMA_VERSION

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss


def _to_logit(p: float) -> float:
    clipped = min(1.0 - 1e-6, max(1e-6, float(p)))
    return math.log(clipped / (1.0 - clipped))


def fit_platt_scaling(
    val_raw_scores: list[float],
    y_val: list[int],
    min_samples: int = 12,
    require_positive_slope: bool = True,
) -> dict[str, Any]:
    """
    Fit parametric Platt scaling (logistic regression on log-odds of raw validation
    scores) strictly on held-out validation samples.

    Rejects degenerate non-positive slopes (``slope <= 0.0``) when
    ``require_positive_slope=True`` so noisy validation subsets cannot invert
    score ranking on held-out test evaluations.
    """
    n = len(val_raw_scores)
    if n != len(y_val) or n < min_samples:
        return {
            "is_calibrated": False,
            "method": "platt_scaling",
            "reason": f"Validation set has {n} sample(s); need >= {min_samples} for Platt scaling.",
            "val_samples": n,
            "model": None,
        }

    classes = sorted(set(y_val))
    if len(classes) < 2:
        return {
            "is_calibrated": False,
            "method": "platt_scaling",
            "reason": f"Validation set contains only class {classes}; need both classes for calibration.",
            "val_samples": n,
            "model": None,
        }

    logits = np.array([[_to_logit(s)] for s in val_raw_scores], dtype=np.float64)
    y = np.array(y_val, dtype=np.int64)
    lr = LogisticRegression(solver="lbfgs", max_iter=1000)
    lr.fit(logits, y)
    slope = float(lr.coef_[0][0])
    intercept = float(lr.intercept_[0])

    if require_positive_slope and slope <= 0.0:
        return {
            "is_calibrated": False,
            "method": "platt_scaling",
            "val_samples": n,
            "slope": slope,
            "intercept": intercept,
            "model": None,
            "reason": (
                f"Degenerate non-positive Platt slope ({slope:.4f} <= 0.0) on validation set (n={n}); "
                "rejected to prevent probability ranking inversion."
            ),
        }

    return {
        "is_calibrated": True,
        "method": "platt_scaling",
        "val_samples": n,
        "slope": slope,
        "intercept": intercept,
        "model": lr,
        "reason": None,
    }


def fit_isotonic_calibration(
    val_raw_scores: list[float],
    y_val: list[int],
    min_samples: int = 30,
) -> dict[str, Any]:
    """
    Fit non-parametric Isotonic Regression strictly on held-out validation samples
    when enough data is available to avoid overfitting step functions.
    """
    n = len(val_raw_scores)
    if n != len(y_val) or n < min_samples:
        return {
            "is_calibrated": False,
            "method": "isotonic_regression",
            "reason": f"Validation set has {n} sample(s); need >= {min_samples} for non-parametric isotonic calibration.",
            "val_samples": n,
            "model": None,
        }

    classes = sorted(set(y_val))
    if len(classes) < 2:
        return {
            "is_calibrated": False,
            "method": "isotonic_regression",
            "reason": f"Validation set contains only class {classes}; need both classes.",
            "val_samples": n,
            "model": None,
        }

    x = np.clip(np.array(val_raw_scores, dtype=np.float64), 0.0, 1.0)
    y = np.array(y_val, dtype=np.float64)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(x, y)

    return {
        "is_calibrated": True,
        "method": "isotonic_regression",
        "val_samples": n,
        "model": iso,
        "reason": None,
    }


def calibrate_risk_probability(
    raw_scores: list[float],
    calibrator: Optional[dict[str, Any]] = None,
) -> tuple[Optional[list[float]], bool]:
    """
    Apply a fitted calibrator to raw scores. Returns ``(None, False)`` when
    calibration is absent or statistically unjustified rather than masquerading
    uncalibrated scores as probabilities.
    """
    if not raw_scores or not calibrator or not calibrator.get("is_calibrated"):
        return None, False

    method = calibrator.get("method")
    model = calibrator.get("model")
    if model is None:
        return None, False

    if method == "platt_scaling":
        logits = np.array([[_to_logit(s)] for s in raw_scores], dtype=np.float64)
        probs = model.predict_proba(logits)[:, 1]
        return [round(float(p), 6) for p in probs], True
    elif method == "isotonic_regression":
        x = np.array([min(1.0, max(0.0, float(s))) for s in raw_scores], dtype=np.float64)
        probs = model.predict(x)
        return [round(float(p), 6) for p in probs], True
    return None, False


def evaluate_calibration(
    probs: list[float],
    y_true: list[int],
    n_bins: int = 10,
) -> dict[str, Any]:
    """
    Compute Brier score, Expected Calibration Error (ECE), log loss, and
    reliability diagram bin statistics. Returns None metrics when invalid.
    """
    if not probs or len(probs) != len(y_true):
        return {
            "brier_score": None,
            "ece": None,
            "log_loss": None,
            "reliability_diagram": [],
            "reason": "Empty or mismatched probabilities and labels.",
        }

    p_arr = np.clip(np.array(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y_arr = np.array(y_true, dtype=np.int64)
    classes = sorted(set(y_arr.tolist()))

    brier = round(float(brier_score_loss(y_arr, p_arr)), 6)
    ll = round(float(log_loss(y_arr, p_arr, labels=[0, 1])), 6) if len(classes) >= 1 else None

    # Equal-width ECE over [0, 1]
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_data: list[dict[str, Any]] = []
    n = len(p_arr)

    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        if b == n_bins - 1:
            mask = (p_arr >= lo) & (p_arr <= hi)
        else:
            mask = (p_arr >= lo) & (p_arr < hi)
        count = int(mask.sum())
        if count > 0:
            mean_conf = float(p_arr[mask].mean())
            frac_pos = float(y_arr[mask].mean())
            ece += (count / n) * abs(frac_pos - mean_conf)
            bins_data.append({
                "bin_low": round(lo, 2),
                "bin_high": round(hi, 2),
                "count": count,
                "mean_predicted_prob": round(mean_conf, 4),
                "fraction_positive": round(frac_pos, 4),
            })

    return {
        "brier_score": brier,
        "ece": round(float(ece), 6),
        "log_loss": ll,
        "reliability_diagram": bins_data,
        "n_samples": n,
        "reason": None,
    }


def save_calibrator(calibrator: dict[str, Any], artifact_dir_or_file: Path) -> Path:
    """Persist a fitted validation calibrator and its metadata manifest safely."""
    if not isinstance(calibrator, dict) or not calibrator.get("is_calibrated") or calibrator.get("model") is None:
        raise ValueError("Cannot save an uncalibrated or empty calibrator.")

    target = Path(artifact_dir_or_file)
    if target.suffix:
        target.parent.mkdir(parents=True, exist_ok=True)
        cal_path = target
        meta_path = target.with_name(f"{target.stem}_metadata.json")
    else:
        target.mkdir(parents=True, exist_ok=True)
        cal_path = target / "risk_calibrator.pkl"
        meta_path = target / "risk_calibrator_metadata.json"

    metadata = {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "is_calibrated": True,
        "method": calibrator.get("method"),
        "val_samples": calibrator.get("val_samples"),
        "slope": calibrator.get("slope"),
        "intercept": calibrator.get("intercept"),
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    payload = {
        **metadata,
        "model": calibrator["model"],
        "reason": calibrator.get("reason"),
    }
    with open(cal_path, "wb") as f:
        pickle.dump(payload, f)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return cal_path


def load_calibrator(artifact_dir_or_file: Path) -> dict[str, Any]:
    """Load and validate a previously saved calibrator artifact."""
    p = Path(artifact_dir_or_file)
    cal_path = p / "risk_calibrator.pkl" if p.is_dir() else p
    if not cal_path.exists():
        raise FileNotFoundError(f"Risk calibrator artifact not found: {cal_path}")

    try:
        with open(cal_path, "rb") as f:
            payload = pickle.load(f)
    except Exception as e:
        raise ValueError(f"Invalid or unreadable risk calibrator artifact ({cal_path}): {e}") from e

    if not isinstance(payload, dict):
        raise ValueError(f"Malformed risk calibrator artifact ({cal_path}): expected dict payload.")

    if not payload.get("is_calibrated") or payload.get("model") is None:
        raise ValueError(f"Calibrator artifact ({cal_path}) is not fitted/calibrated.")

    method = payload.get("method")
    if method not in ("platt_scaling", "isotonic_regression"):
        raise ValueError(f"Unsupported calibrator method '{method}' in {cal_path}.")

    schema_ver = payload.get("schema_version")
    if schema_ver != FEATURE_SCHEMA_VERSION:
        raise ValueError(
            f"Saved calibrator schema '{schema_ver}' is incompatible with '{FEATURE_SCHEMA_VERSION}'."
        )

    return payload

