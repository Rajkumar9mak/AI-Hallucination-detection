"""
Statistical reliability tests for Phase 8 evaluations.

Provides:
  - Seeded bootstrap confidence intervals for accuracy and F1
  - Paired McNemar's test (exact binomial when discordant pairs b+c < 25,
    continuity-corrected chi-squared otherwise)
  - Paired bootstrap difference CI clearly distinguishing observed delta,
    statistical significance, and sample-size power limitations.
"""

import math
from typing import Any, Callable, Optional

import numpy as np
from scipy.stats import binomtest, chi2


def bootstrap_metric_ci(
    y_true: list[int],
    y_pred: list[int],
    metric_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute non-parametric bootstrap percentile CI over paired `(y_true, y_pred)`."""
    n = len(y_true)
    if n == 0 or n != len(y_pred):
        return {"status": "unavailable", "reason": "Empty or mismatched arrays.", "n_samples": 0}

    yt = np.array(y_true, dtype=np.int64)
    yp = np.array(y_pred, dtype=np.int64)

    def _default_acc(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.mean(a == b))

    fn = metric_fn or _default_acc
    observed = float(fn(yt, yp))
    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_vals[i] = fn(yt[idx], yp[idx])

    alpha = 1.0 - confidence_level
    ci_low = float(np.percentile(boot_vals, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boot_vals, 100.0 * (1.0 - alpha / 2.0)))

    return {
        "status": "completed",
        "n_samples": n,
        "n_bootstrap": n_bootstrap,
        "confidence_level": confidence_level,
        "observed": round(observed, 4),
        "bootstrap_mean": round(float(np.mean(boot_vals)), 4),
        "ci_lower": round(ci_low, 4),
        "ci_upper": round(ci_high, 4),
        "sample_size_warning": (
            f"Sample size n={n} (< 30) yields wide uncertainty intervals; do not claim generalization."
            if n < 30
            else None
        ),
    }


def mcnemar_paired_test(
    y_true: list[int],
    pred_a: list[int],
    pred_b: list[int],
    model_a_name: str = "Model A",
    model_b_name: str = "Model B",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """
    Compare paired binary classifiers using McNemar's test.
    Uses exact two-sided binomial test when discordant pairs b + c < 25,
    and continuity-corrected chi-squared statistic otherwise.
    """
    n = len(y_true)
    if n == 0 or len(pred_a) != n or len(pred_b) != n:
        return {"status": "unavailable", "reason": "Empty or mismatched prediction lists."}

    a_correct = [a == y for a, y in zip(pred_a, y_true)]
    b_correct = [b == y for b, y in zip(pred_b, y_true)]

    # b: A right, B wrong; c: A wrong, B right
    n_b = sum(1 for ac, bc in zip(a_correct, b_correct) if ac and not bc)
    n_c = sum(1 for ac, bc in zip(a_correct, b_correct) if not ac and bc)
    discordant = n_b + n_c

    acc_a = sum(a_correct) / n
    acc_b = sum(b_correct) / n
    diff_acc = round(acc_b - acc_a, 4)

    if discordant == 0:
        return {
            "status": "completed",
            "model_a": model_a_name,
            "model_b": model_b_name,
            "n_samples": n,
            "acc_a": round(acc_a, 4),
            "acc_b": round(acc_b, 4),
            "observed_accuracy_delta_b_minus_a": diff_acc,
            "discordant_a_only_correct": n_b,
            "discordant_b_only_correct": n_c,
            "test_method": "exact_binomial",
            "statistic": 0.0,
            "p_value": 1.0,
            "significant_at_alpha": False,
            "underpowered_warning": "Zero discordant pairs (identical predictions); no statistical difference.",
        }

    if discordant < 25:
        method = "exact_binomial"
        res = binomtest(min(n_b, n_c), discordant, 0.5, alternative="two-sided")
        p_val = float(res.pvalue)
        stat = float(min(n_b, n_c))
    else:
        method = "mcnemar_chi2_edwards"
        stat = float((abs(n_b - n_c) - 1.0) ** 2 / discordant)
        p_val = float(1.0 - chi2.cdf(stat, df=1))

    underpowered = (
        f"Only {discordant} discordant pair(s) on n={n}; McNemar test is underpowered for significance claims."
        if (discordant < 10 or n < 30)
        else None
    )
    is_sig = (p_val < alpha) and (n >= 20) and (discordant >= 6)

    return {
        "status": "completed",
        "model_a": model_a_name,
        "model_b": model_b_name,
        "n_samples": n,
        "acc_a": round(acc_a, 4),
        "acc_b": round(acc_b, 4),
        "observed_accuracy_delta_b_minus_a": diff_acc,
        "discordant_a_only_correct": n_b,
        "discordant_b_only_correct": n_c,
        "test_method": method,
        "statistic": round(stat, 4),
        "p_value": round(p_val, 6),
        "alpha": alpha,
        "significant_at_alpha": is_sig,
        "practical_significance_note": (
            f"Observed accuracy change {diff_acc:+.4f}; "
            + ("statistically significant" if is_sig else "not statistically significant")
            + (f" ({underpowered})" if underpowered else "")
        ),
        "underpowered_warning": underpowered,
    }


def paired_bootstrap_delta(
    y_true: list[int],
    pred_a: list[int],
    pred_b: list[int],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap 95% CI on accuracy difference `(acc_b - acc_a)`."""
    n = len(y_true)
    if n == 0 or len(pred_a) != n or len(pred_b) != n:
        return {"status": "unavailable", "reason": "Empty or mismatched prediction lists."}

    yt = np.array(y_true, dtype=np.int64)
    pa = np.array(pred_a, dtype=np.int64)
    pb = np.array(pred_b, dtype=np.int64)
    obs_delta = float(np.mean(pb == yt) - np.mean(pa == yt))

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        deltas[i] = float(np.mean(pb[idx] == yt[idx]) - np.mean(pa[idx] == yt[idx]))

    return {
        "status": "completed",
        "n_samples": n,
        "observed_delta_b_minus_a": round(obs_delta, 4),
        "ci_95_lower": round(float(np.percentile(deltas, 2.5)), 4),
        "ci_95_upper": round(float(np.percentile(deltas, 97.5)), 4),
        "crosses_zero": bool(np.percentile(deltas, 2.5) <= 0.0 <= np.percentile(deltas, 97.5)),
    }


def _metric_macro_f1(yt: np.ndarray, yp: np.ndarray) -> float:
    f1s: list[float] = []
    for cls in (0, 1):
        tp = int(np.sum((yt == cls) & (yp == cls)))
        fp = int(np.sum((yt != cls) & (yp == cls)))
        fn = int(np.sum((yt == cls) & (yp != cls)))
        denom = (2 * tp) + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(sum(f1s) / len(f1s))


def _metric_balanced_accuracy(yt: np.ndarray, yp: np.ndarray) -> float:
    recalls: list[float] = []
    for cls in (0, 1):
        pos = int(np.sum(yt == cls))
        if pos > 0:
            tp = int(np.sum((yt == cls) & (yp == cls)))
            recalls.append(tp / pos)
    return float(sum(recalls) / len(recalls)) if recalls else 0.0


def grouped_bootstrap_metric_ci(
    y_true: list[int],
    y_pred: list[int],
    group_ids: list[Any],
    metric_name: str = "accuracy",
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Cluster/grouped bootstrap percentile CI resampling unique ``group_id`` clusters
    with replacement (never breaking source groups across resamples).
    """
    n = len(y_true)
    if n == 0 or len(y_pred) != n or len(group_ids) != n:
        return {"status": "unavailable", "reason": "Empty or mismatched y_true/y_pred/group_ids.", "n_samples": 0}

    yt = np.array(y_true, dtype=np.int64)
    yp = np.array(y_pred, dtype=np.int64)
    mkey = (metric_name or "accuracy").strip().lower()
    if mkey == "macro_f1":
        fn = _metric_macro_f1
    elif mkey == "balanced_accuracy":
        fn = _metric_balanced_accuracy
    else:
        mkey = "accuracy"
        fn = lambda a, b: float(np.mean(a == b))

    clusters: dict[str, list[int]] = {}
    for idx, gid in enumerate(group_ids):
        clusters.setdefault(str(gid if gid is not None else idx), []).append(idx)
    cluster_indices = list(clusters.values())
    n_clusters = len(cluster_indices)
    if n_clusters < 2:
        return {
            "status": "unavailable",
            "reason": f"Only {n_clusters} unique group_id cluster; need >= 2 for grouped bootstrap.",
            "n_samples": n,
            "n_groups": n_clusters,
        }

    observed = float(fn(yt, yp))
    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        chosen_clusters = rng.integers(0, n_clusters, size=n_clusters)
        sample_idx = [i for c_id in chosen_clusters for i in cluster_indices[int(c_id)]]
        idx_arr = np.array(sample_idx, dtype=np.int64)
        boot_vals[b] = fn(yt[idx_arr], yp[idx_arr])

    alpha = 1.0 - confidence_level
    ci_low = float(np.percentile(boot_vals, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boot_vals, 100.0 * (1.0 - alpha / 2.0)))

    return {
        "status": "completed",
        "metric": mkey,
        "n_samples": n,
        "n_groups": n_clusters,
        "n_bootstrap": n_bootstrap,
        "confidence_level": confidence_level,
        "observed": round(observed, 4),
        "bootstrap_mean": round(float(np.mean(boot_vals)), 4),
        "ci_lower": round(ci_low, 4),
        "ci_upper": round(ci_high, 4),
        "sample_size_warning": (
            f"Only {n_clusters} source groups (< 30); interval uncertainty remains wide."
            if n_clusters < 30
            else None
        ),
    }


def grouped_paired_bootstrap_delta(
    y_true: list[int],
    pred_a: list[int],
    pred_b: list[int],
    group_ids: list[Any],
    metric_name: str = "macro_f1",
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Cluster/grouped paired bootstrap 95% CI on `(metric(B) - metric(A))` resampling
    unique `group_id` clusters with replacement.
    """
    n = len(y_true)
    if n == 0 or len(pred_a) != n or len(pred_b) != n or len(group_ids) != n:
        return {"status": "unavailable", "reason": "Empty or mismatched paired arrays."}

    yt = np.array(y_true, dtype=np.int64)
    pa = np.array(pred_a, dtype=np.int64)
    pb = np.array(pred_b, dtype=np.int64)
    mkey = (metric_name or "macro_f1").strip().lower()
    if mkey == "macro_f1":
        fn = _metric_macro_f1
    elif mkey == "balanced_accuracy":
        fn = _metric_balanced_accuracy
    else:
        mkey = "accuracy"
        fn = lambda a, b: float(np.mean(a == b))

    clusters: dict[str, list[int]] = {}
    for idx, gid in enumerate(group_ids):
        clusters.setdefault(str(gid if gid is not None else idx), []).append(idx)
    cluster_indices = list(clusters.values())
    n_clusters = len(cluster_indices)
    if n_clusters < 2:
        return {"status": "unavailable", "reason": "Need >= 2 group clusters for paired bootstrap."}

    obs_a = float(fn(yt, pa))
    obs_b = float(fn(yt, pb))
    obs_delta = obs_b - obs_a

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        chosen_clusters = rng.integers(0, n_clusters, size=n_clusters)
        sample_idx = [i for c_id in chosen_clusters for i in cluster_indices[int(c_id)]]
        idx_arr = np.array(sample_idx, dtype=np.int64)
        deltas[b] = fn(yt[idx_arr], pb[idx_arr]) - fn(yt[idx_arr], pa[idx_arr])

    ci_lo = float(np.percentile(deltas, 2.5))
    ci_hi = float(np.percentile(deltas, 97.5))
    return {
        "status": "completed",
        "metric": mkey,
        "n_samples": n,
        "n_groups": n_clusters,
        "n_bootstrap": n_bootstrap,
        "observed_a": round(obs_a, 4),
        "observed_b": round(obs_b, 4),
        "observed_delta_b_minus_a": round(obs_delta, 4),
        "ci_95_lower": round(ci_lo, 4),
        "ci_95_upper": round(ci_hi, 4),
        "crosses_zero": ci_lo <= 0.0 <= ci_hi,
    }
