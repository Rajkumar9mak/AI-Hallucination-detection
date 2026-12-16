"""
Signal normalization for Phase 6 multi-signal hallucination risk estimation.

Converts heterogeneous evidence, NLI, perplexity, entropy, and hidden-state
measurements into comparable bounded [0, 1] or standardized features while
preserving original values, handling missing/NaN/infinite inputs cleanly, and
preventing test-set leakage by fitting scaling parameters strictly on training data.
"""

import math
from typing import Any, Optional


def _is_valid_number(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    try:
        f = float(value)
        return math.isfinite(f)
    except (TypeError, ValueError):
        return False


def normalize_signal(
    value: Any,
    method: str = "clip",
    low: float = 0.0,
    high: float = 1.0,
    mean: Optional[float] = None,
    std: Optional[float] = None,
) -> dict[str, Any]:
    """
    Normalize a scalar signal into a comparable numerical representation.

    Returns:
        Dict with ``normalized`` (float or None), ``raw`` (original finite value or None),
        ``is_missing`` (bool), and ``method`` (str).
    """
    if not _is_valid_number(value):
        return {
            "normalized": None,
            "raw": None,
            "is_missing": True,
            "method": method,
        }

    raw = float(value)
    if method == "clip":
        span = high - low
        if span <= 0:
            norm = 0.0
        else:
            norm = min(1.0, max(0.0, (raw - low) / span))
    elif method == "minmax":
        span = high - low
        norm = min(1.0, max(0.0, (raw - low) / span)) if span > 1e-12 else 0.5
    elif method == "log1p_clip":
        if raw < 0:
            return {"normalized": None, "raw": raw, "is_missing": True, "method": method}
        l_raw = math.log1p(raw)
        l_low = math.log1p(max(0.0, low))
        l_high = math.log1p(max(low + 1e-6, high))
        span = l_high - l_low
        norm = min(1.0, max(0.0, (l_raw - l_low) / span)) if span > 1e-12 else 0.0
    elif method == "zscore_sigmoid":
        if mean is None or std is None or std <= 1e-12:
            norm = 0.5
        else:
            z = max(-10.0, min(10.0, (raw - mean) / std))
            norm = 1.0 / (1.0 + math.exp(-z))
    else:
        raise ValueError(f"Unknown normalization method: {method}")

    return {
        "normalized": round(norm, 6),
        "raw": raw,
        "is_missing": False,
        "method": method,
    }


def normalize_evidence_confidence(value: Any) -> dict[str, Any]:
    """Normalize [0, 1] evidence coverage/consistency confidence cleanly."""
    return normalize_signal(value, method="clip", low=0.0, high=1.0)


def normalize_nli_scores(nli_scores: Optional[dict]) -> dict[str, Any]:
    """Normalize NLI probability outputs while tracking unavailability explicitly."""
    if not isinstance(nli_scores, dict):
        return {
            "entailment": None,
            "contradiction": None,
            "neutral": None,
            "is_missing": True,
        }
    ent = normalize_signal(nli_scores.get("entailment"), method="clip", low=0.0, high=1.0)
    con = normalize_signal(nli_scores.get("contradiction"), method="clip", low=0.0, high=1.0)
    neu = normalize_signal(nli_scores.get("neutral"), method="clip", low=0.0, high=1.0)
    is_missing = ent["is_missing"] or con["is_missing"] or neu["is_missing"]
    return {
        "entailment": ent["normalized"],
        "contradiction": con["normalized"],
        "neutral": neu["normalized"],
        "raw": dict(nli_scores),
        "is_missing": is_missing,
    }


def normalize_perplexity(
    perplexity: Any,
    train_stats: Optional[dict[str, float]] = None,
    cap_log_high: float = 500.0,
) -> dict[str, Any]:
    """
    Normalize right-skewed causal-LM perplexity (>= 1.0) via log-scale mapping.

    High normalized perplexity only reflects higher token surprise in the
    surrogate LM, NEVER proof of hallucination.
    """
    if not _is_valid_number(perplexity) or float(perplexity) < 1.0:
        return {"normalized": None, "raw": None, "is_missing": True, "method": "log_scale"}

    raw = float(perplexity)
    if train_stats and "log_mean" in train_stats and "log_std" in train_stats:
        res = normalize_signal(
            math.log(raw),
            method="zscore_sigmoid",
            mean=train_stats["log_mean"],
            std=train_stats["log_std"],
        )
        res["raw"] = raw
        res["method"] = "train_log_zscore_sigmoid"
        return res

    # Bounded log scale over [1.0, cap_log_high] when uncalibrated against a corpus
    res = normalize_signal(raw - 1.0, method="log1p_clip", low=0.0, high=max(10.0, cap_log_high))
    res["raw"] = raw
    return res


def normalize_entropy(
    entropy: Any,
    vocab_size: Optional[int] = None,
    train_stats: Optional[dict[str, float]] = None,
) -> dict[str, Any]:
    """
    Normalize Shannon token entropy (nats >= 0) relative to training stats or vocab bound.
    """
    if not _is_valid_number(entropy) or float(entropy) < 0.0:
        return {"normalized": None, "raw": None, "is_missing": True, "method": "entropy_norm"}

    raw = float(entropy)
    if train_stats and "mean" in train_stats and "std" in train_stats:
        return normalize_signal(
            raw,
            method="zscore_sigmoid",
            mean=train_stats["mean"],
            std=train_stats["std"],
        )

    max_ent = math.log(max(int(vocab_size), 2)) if vocab_size and vocab_size >= 2 else math.log(50257)
    return normalize_signal(raw, method="clip", low=0.0, high=max_ent)


def normalize_hidden_state_features(
    hs_summary: Optional[dict[str, Any]],
    train_stats: Optional[dict[str, float]] = None,
) -> dict[str, Any]:
    """
    Extract and normalize experimental hidden-state norm outlier indicators.
    """
    if not isinstance(hs_summary, dict):
        return {
            "mean_abs_z_norm": None,
            "anomaly_rate": None,
            "is_missing": True,
        }

    raw_z = hs_summary.get("mean_abs_z")
    if raw_z is None:
        raw_z = hs_summary.get("max_abs_z_score")

    if train_stats and "z_mean" in train_stats and "z_std" in train_stats:
        z_norm = normalize_signal(
            raw_z,
            method="zscore_sigmoid",
            mean=train_stats["z_mean"],
            std=train_stats["z_std"],
        )
    else:
        z_norm = normalize_signal(raw_z, method="clip", low=0.0, high=4.0)

    anom_cnt = hs_summary.get("anomaly_token_count")
    if anom_cnt is None:
        anom_cnt = hs_summary.get("anomaly_count")
    tok_cnt = hs_summary.get("token_count")
    anom_rate = None
    if _is_valid_number(anom_cnt) and _is_valid_number(tok_cnt) and float(tok_cnt) > 0:
        anom_rate = min(1.0, max(0.0, float(anom_cnt) / float(tok_cnt)))

    return {
        "mean_abs_z_norm": z_norm["normalized"],
        "raw_mean_abs_z": z_norm["raw"],
        "anomaly_rate": round(anom_rate, 6) if anom_rate is not None else None,
        "is_missing": z_norm["is_missing"],
    }


class SignalNormalizer:
    """
    Training-fit-only normalizer preventing data leakage across validation/test splits.
    """

    def __init__(self):
        self.fitted: bool = False
        self.stats: dict[str, dict[str, float]] = {}

    def fit(self, records: list[dict[str, Any]]) -> "SignalNormalizer":
        """Estimate scaling statistics ONLY on training feature dictionaries."""
        self.stats = {}
        continuous_keys = (
            "sequence_perplexity",
            "mean_token_perplexity",
            "mean_entropy",
            "max_entropy",
            "hidden_state_mean_abs_z",
        )
        for key in continuous_keys:
            vals = [float(r[key]) for r in records if _is_valid_number(r.get(key))]
            if not vals:
                continue
            mean_v = sum(vals) / len(vals)
            var_v = sum((v - mean_v) ** 2 for v in vals) / len(vals)
            self.stats[key] = {
                "mean": mean_v,
                "std": math.sqrt(var_v),
                "min": min(vals),
                "max": max(vals),
            }
            if "perplexity" in key:
                lvals = [math.log(max(1.0, v)) for v in vals]
                lmean = sum(lvals) / len(lvals)
                lvar = sum((lv - lmean) ** 2 for lv in lvals) / len(lvals)
                self.stats[key]["log_mean"] = lmean
                self.stats[key]["log_std"] = math.sqrt(lvar)

        self.fitted = True
        return self

    def transform_record(self, raw_features: dict[str, Any]) -> dict[str, Any]:
        """Transform one feature record using training-fitted parameters."""
        out = dict(raw_features)
        for key in (
            "sequence_perplexity",
            "mean_token_perplexity",
            "mean_entropy",
            "max_entropy",
            "hidden_state_mean_abs_z",
        ):
            val = raw_features.get(key)
            if "perplexity" in key:
                norm_res = normalize_perplexity(val, train_stats=self.stats.get(key))
            elif "entropy" in key:
                norm_res = normalize_entropy(val, train_stats=self.stats.get(key))
            else:
                st = self.stats.get(key)
                if st:
                    norm_res = normalize_signal(
                        val, method="zscore_sigmoid", mean=st["mean"], std=st["std"]
                    )
                else:
                    norm_res = normalize_signal(val, method="clip", low=0.0, high=4.0)
            out[f"{key}_norm"] = norm_res["normalized"]
        return out
