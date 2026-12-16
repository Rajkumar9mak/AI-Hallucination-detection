"""
Reusable, theme-aware Plotly visualization helpers for ClaimGuard AI (Phase 7).

All charts support both dark and light UI themes, display explicit axis units and
legends, avoid misleading scales, and return ``None`` cleanly when underlying
signals or data are unavailable instead of fabricating dummy plots.
"""

from typing import Any, Optional

import plotly.express as px  # type: ignore
import plotly.graph_objects as go  # type: ignore

from ui.styles import get_theme_palette


def _apply_theme(fig: go.Figure, theme: Optional[str] = None, height: int = 320) -> go.Figure:
    p = get_theme_palette(theme)
    active = (theme or "dark").lower()
    template = "plotly_white" if active == "light" else "plotly_dark"
    fig.update_layout(
        template=template,
        height=height,
        margin=dict(l=28, r=20, t=42, b=36),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=p["text_secondary"], size=12),
        title_font=dict(color=p["text_primary"], size=14),
    )
    return fig


def plot_verdict_distribution(verdicts: list[dict], theme: Optional[str] = None) -> Optional[go.Figure]:
    """Bar chart of claim counts across the five Phase 4 operational verdicts."""
    if not verdicts:
        return None
    counts: dict[str, int] = {}
    for v in verdicts:
        lbl = str(v.get("verdict", "Insufficient Evidence"))
        counts[lbl] = counts.get(lbl, 0) + 1

    color_map = {
        "Supported": "#55C991",
        "Contradicted": "#E63932",
        "Partially Supported": "#3B82F6",
        "Insufficient Evidence": "#F2B94B",
        "Not Verifiable": "#94A3B8",
    }
    labels = list(counts.keys())
    vals = [counts[k] for k in labels]
    colors = [color_map.get(k, "#94A3B8") for k in labels]

    fig = go.Figure(
        data=[go.Bar(x=labels, y=vals, marker_color=colors, text=vals, textposition="auto")]
    )
    fig.update_layout(
        title="Claim Verdict Distribution",
        xaxis_title="Operational Verdict",
        yaxis_title="Claim Count",
        yaxis=dict(rangemode="tozero", dtick=1),
        showlegend=False,
    )
    return _apply_theme(fig, theme=theme, height=300)


def plot_claim_risk_bars(claim_reports: list[dict], theme: Optional[str] = None) -> Optional[go.Figure]:
    """
    Grouped bar chart comparing Heuristic Risk Score, ML Raw Risk Score, and
    Calibrated Probability cleanly side by side (preserving strict separation).
    """
    if not claim_reports:
        return None
    cids = [str(c.get("claim_id", f"C{i+1}")).upper() for i, c in enumerate(claim_reports)]
    heur_vals = [c.get("heuristic_risk_score") for c in claim_reports]
    ml_vals = [c.get("ml_raw_risk_score") for c in claim_reports]
    cal_vals = [c.get("calibrated_hallucination_probability") for c in claim_reports]

    fig = go.Figure()
    if any(v is not None for v in heur_vals):
        fig.add_trace(go.Bar(name="Heuristic Risk (Uncalibrated)", x=cids, y=heur_vals, marker_color="#F2B94B"))
    if any(v is not None for v in ml_vals):
        fig.add_trace(go.Bar(name="ML Raw Score (Uncalibrated)", x=cids, y=ml_vals, marker_color="#FF554D"))
    if any(v is not None for v in cal_vals):
        fig.add_trace(go.Bar(name="Calibrated Probability", x=cids, y=cal_vals, marker_color="#55C991"))

    if not fig.data:
        return None

    fig.update_layout(
        barmode="group",
        title="Per-Claim Risk Scores (Strict Score Separation)",
        xaxis_title="Claim ID",
        yaxis_title="Score / Probability [0.0 – 1.0]",
        yaxis=dict(range=[0.0, 1.05]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return _apply_theme(fig, theme=theme, height=340)


def plot_risk_category_distribution(claim_reports: list[dict], theme: Optional[str] = None) -> Optional[go.Figure]:
    """Category count bar chart for LOW, MODERATE, HIGH, CRITICAL, INSUFFICIENT DATA."""
    if not claim_reports:
        return None
    order = ["LOW", "MODERATE", "HIGH", "CRITICAL", "INSUFFICIENT DATA"]
    counts = {cat: 0 for cat in order}
    for c in claim_reports:
        cat = str(c.get("risk_category", "INSUFFICIENT DATA"))
        counts[cat] = counts.get(cat, 0) + 1

    colors = ["#55C991", "#F2B94B", "#FF554D", "#E63932", "#94A3B8"]
    fig = go.Figure(
        data=[go.Bar(x=list(counts.keys()), y=list(counts.values()), marker_color=colors, text=list(counts.values()), textposition="auto")]
    )
    fig.update_layout(
        title="Risk Category Distribution",
        xaxis_title="Operational Risk Category",
        yaxis_title="Claims Count",
        yaxis=dict(rangemode="tozero", dtick=1),
        showlegend=False,
    )
    return _apply_theme(fig, theme=theme, height=300)


def plot_risk_score_distribution(claim_reports: list[dict], theme: Optional[str] = None) -> Optional[go.Figure]:
    """Histogram of claim raw risk scores over [0, 1]."""
    scores = [float(c["raw_risk_score"]) for c in claim_reports if c.get("raw_risk_score") is not None]
    if not scores:
        return None
    fig = go.Figure(
        data=[go.Histogram(x=scores, xbins=dict(start=0.0, end=1.0, size=0.1), marker_color="#E63932")]
    )
    fig.update_layout(
        title="Claim Risk Score Distribution",
        xaxis_title="Raw Risk Score [0.0 – 1.0]",
        yaxis_title="Count",
        xaxis=dict(range=[0.0, 1.0]),
        yaxis=dict(rangemode="tozero", dtick=1),
    )
    return _apply_theme(fig, theme=theme, height=300)


def plot_evidence_coverage_chart(claim_reports: list[dict], theme: Optional[str] = None) -> Optional[go.Figure]:
    """Bar chart of claim evidence coverage [0, 1]."""
    if not claim_reports:
        return None
    cids = []
    covs = []
    for i, c in enumerate(claim_reports):
        ev_cov = (c.get("signals_summary") or {}).get("evidence_coverage")
        if ev_cov is not None:
            cids.append(str(c.get("claim_id", f"C{i+1}")).upper())
            covs.append(float(ev_cov))
    if not covs:
        return None

    fig = go.Figure(
        data=[go.Bar(x=cids, y=covs, marker_color="#60A5FA", text=[f"{v:.2f}" for v in covs], textposition="auto")]
    )
    fig.update_layout(
        title="Evidence Coverage per Claim",
        xaxis_title="Claim ID",
        yaxis_title="Normalized Evidence Coverage [0.0 – 1.0]",
        yaxis=dict(range=[0.0, 1.05]),
    )
    return _apply_theme(fig, theme=theme, height=300)


def plot_feature_contributions(attributions: dict[str, Any], theme: Optional[str] = None) -> Optional[go.Figure]:
    """Horizontal bar chart of ML model log-odds contributions or global tree importances."""
    if not attributions or not attributions.get("available"):
        return None
    items = attributions.get("contributions") or []
    if not items:
        return None

    features = [it["feature"] for it in reversed(items)]
    if "contribution_log_odds" in items[0]:
        vals = [float(it["contribution_log_odds"]) for it in reversed(items)]
        colors = ["#E63932" if v > 0 else "#55C991" for v in vals]
        x_title = "Standardized Log-Odds Contribution (+ increases risk, - decreases)"
        title = "Logistic Regression Feature Contributions (Non-Causal)"
    else:
        vals = [float(it.get("global_importance", 0.0)) for it in reversed(items)]
        colors = ["#60A5FA" for _ in vals]
        x_title = "Global Feature Importance"
        title = "Tree Ensemble Global Feature Importance (Non-Causal)"

    fig = go.Figure(
        data=[go.Bar(y=features, x=vals, orientation="h", marker_color=colors)]
    )
    fig.update_layout(title=title, xaxis_title=x_title, yaxis_title="Feature")
    return _apply_theme(fig, theme=theme, height=340)


def plot_token_uncertainty_series(
    per_token: list[dict[str, Any]],
    metric_key: str,
    title: str,
    y_label: str,
    color: str = "#F2B94B",
    theme: Optional[str] = None,
) -> Optional[go.Figure]:
    """Token-level line/bar chart for perplexity or Shannon entropy."""
    if not per_token:
        return None
    x_labels = [f"{i}:{str(t.get('token', '')).strip() or '␣'}" for i, t in enumerate(per_token)]
    y_vals = [t.get(metric_key) for t in per_token]
    if not any(v is not None for v in y_vals):
        return None

    fig = go.Figure(
        data=[go.Bar(x=x_labels, y=y_vals, marker_color=color, name=y_label)]
    )
    fig.update_layout(
        title=title,
        xaxis_title="Token Position",
        yaxis_title=y_label,
        yaxis=dict(rangemode="tozero"),
    )
    return _apply_theme(fig, theme=theme, height=320)


def plot_attention_heatmap(matrix: list[list[float]], tokens: Optional[list[str]] = None, theme: Optional[str] = None) -> Optional[go.Figure]:
    """Heatmap for optional layer-averaged attention statistics when available."""
    if not matrix or not isinstance(matrix, list):
        return None
    labels = tokens if tokens and len(tokens) == len(matrix) else [f"T{i}" for i in range(len(matrix))]
    fig = px.imshow(
        matrix,
        x=labels,
        y=labels,
        color_continuous_scale="Reds",
        labels=dict(x="Key Token", y="Query Token", color="Weight"),
        title="Exploratory Attention Map (Mean Across Heads)",
    )
    return _apply_theme(fig, theme=theme, height=360)


def plot_confusion_matrix(labels: list[str], matrix: list[list[int]], title: str = "Confusion Matrix", theme: Optional[str] = None) -> go.Figure:
    fig = px.imshow(
        matrix,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Viridis",
        labels=dict(x="Predicted", y="Actual", color="Count"),
        title=title,
    )
    return _apply_theme(fig, theme=theme, height=320)


def plot_reliability_diagram(bins_data: list[dict[str, Any]], title: str = "Reliability Diagram / Calibration Curve", theme: Optional[str] = None) -> Optional[go.Figure]:
    """Plot predicted confidence vs empirical positive fraction against the y=x diagonal."""
    if not bins_data:
        return None
    x_conf = []
    y_acc = []
    counts = []
    for b in bins_data:
        mp = b.get("mean_predicted_prob", b.get("avg_confidence"))
        fp = b.get("fraction_positive", b.get("empirical_accuracy"))
        cnt = b.get("count", 0)
        if mp is not None and fp is not None and cnt > 0:
            x_conf.append(float(mp))
            y_acc.append(float(fp))
            counts.append(cnt)
    if not x_conf:
        return None

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect Calibration", line=dict(dash="dash", color="#94A3B8")))
    fig.add_trace(go.Scatter(
        x=x_conf,
        y=y_acc,
        mode="lines+markers",
        name="Model Calibration",
        marker=dict(size=9, color="#FF554D"),
        text=[f"n={c}" for c in counts],
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Mean Predicted Probability",
        yaxis_title="Empirical Positive Fraction",
        xaxis=dict(range=[0.0, 1.0]),
        yaxis=dict(range=[0.0, 1.0]),
    )
    return _apply_theme(fig, theme=theme, height=330)


def plot_ablation_comparison(experiments: dict[str, dict[str, Any]], theme: Optional[str] = None) -> Optional[go.Figure]:
    """Compare F1, ROC-AUC, and Brier score across Phase 6 Experiments A–F."""
    if not experiments:
        return None
    names = list(experiments.keys())
    f1s = [experiments[k].get("f1") for k in names]
    rocs = [experiments[k].get("roc_auc") for k in names]
    briers = [experiments[k].get("brier_score") for k in names]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="F1 Score", x=names, y=f1s, marker_color="#55C991"))
    fig.add_trace(go.Bar(name="ROC-AUC", x=names, y=rocs, marker_color="#60A5FA"))
    fig.add_trace(go.Bar(name="Brier Score (lower is better)", x=names, y=briers, marker_color="#E63932"))
    fig.update_layout(
        barmode="group",
        title="Synthetic Stress Ablation Comparison (Experiments A–F)",
        xaxis_title="Feature Group Configuration",
        yaxis_title="Metric Value [0.0 – 1.0]",
        yaxis=dict(range=[0.0, 1.08]),
    )
    return _apply_theme(fig, theme=theme, height=360)


def plot_roc_or_pr_curve(
    y_true: list[int],
    scores: list[float],
    kind: str = "roc",
    theme: Optional[str] = None,
) -> Optional[go.Figure]:
    """Compute and plot ROC or Precision-Recall curve strictly when both classes exist."""
    if not y_true or len(y_true) != len(scores) or len(set(y_true)) < 2:
        return None
    from sklearn.metrics import precision_recall_curve, roc_curve, auc

    if kind == "roc":
        fpr, tpr, _ = roc_curve(y_true, scores)
        roc_auc = auc(fpr, tpr)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline", line=dict(dash="dash", color="#94A3B8")))
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC (AUC={roc_auc:.3f})", line=dict(color="#FF554D", width=2.5)))
        fig.update_layout(
            title="ROC Curve",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            xaxis=dict(range=[0.0, 1.0]),
            yaxis=dict(range=[0.0, 1.02]),
        )
        return _apply_theme(fig, theme=theme, height=320)
    else:
        prec, rec, _ = precision_recall_curve(y_true, scores)
        pr_auc = auc(rec, prec)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name=f"PR (AUC={pr_auc:.3f})", line=dict(color="#55C991", width=2.5)))
        fig.update_layout(
            title="Precision-Recall Curve",
            xaxis_title="Recall",
            yaxis_title="Precision",
            xaxis=dict(range=[0.0, 1.0]),
            yaxis=dict(range=[0.0, 1.02]),
        )
        return _apply_theme(fig, theme=theme, height=320)
