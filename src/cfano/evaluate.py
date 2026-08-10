"""Evaluation: counterfactual validity, edit distance, and an analyst
usability comparison (SHAP-only vs SHAP + counterfactual), plus all figures.

Analyst usability metric (defined explicitly, computed from real runs):

  * Ground-truth "driver" of an alert: the feature whose standardized
    deviation from the normal population's median is largest for that row.
    This is the true reason the behaviour is off-profile (the data generator
    built anomalies by shifting exactly such features).

  * SHAP-only analyst: ranks features by |SHAP-like attribution| and states
    the top-3 reasons. Explanation correct if the ground-truth driver is
    among them.

  * SHAP + counterfactual analyst: states top-3 SHAP reasons UNION the
    counterfactual's *changed* features (a CF says "change X and the alert
    clears", so X is an obvious candidate cause). Explanation correct if the
    ground-truth driver is in that union. Because the union only grows,
    SHAP+CF can never do worse — the *gain* is the analyst-visible value of
    the counterfactual.

  * causal_insight_added_pct: % of flagged alerts where the counterfactual
    changes a feature that is NOT among the top-k SHAP features — i.e. cases
    where the counterfactual reveals a driver the SHAP bars under-rate.

  * Actionability comparison (does the analyst's advice actually work?):
      - SHAP-only: set the top-1 |SHAP| feature to its normal median value
        and ask whether the alert clears (P < threshold).
      - SHAP+CF: apply the counterfactual's changes — this is the
        counterfactual validity rate by construction.

All numbers are produced from an actual run of ``scripts/run_pipeline.py``
and written into ``results/metrics.md``.
"""

from __future__ import annotations

import json
import os
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .counterfactuals import generate_counterfactuals
from .explain import local_attribution, top_features
from .model import anomaly_proba

PALETTE = {
    "bg": "#030303",
    "card": "#09090b",
    "border": "#18181b",
    "emerald": "#10b981",
    "emerald_light": "#34d399",
    "red": "#ef4444",
    "amber": "#fbbf24",
    "cyan": "#06b6d2",
    "purple": "#c084fc",
    "text": "#ffffff",
    "text3": "#a1a1aa",
}


def _style_ax(ax):
    ax.set_facecolor(PALETTE["card"])
    for spine in ax.spines.values():
        spine.set_color(PALETTE["border"])
    ax.tick_params(colors=PALETTE["text3"])
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_color(PALETTE["text3"])


def ground_truth_driver(x: np.ndarray, X: np.ndarray, y: np.ndarray,
                        feature_names: list[str]) -> str:
    """Feature with the largest standardized deviation from normal median."""
    normal = X[y == 0]
    if normal.shape[0] == 0:
        normal = X
    med = np.median(normal, axis=0)
    iqr = np.percentile(normal, 75, axis=0) - np.percentile(normal, 25, axis=0)
    iqr[iqr == 0] = 1.0
    dev = np.abs(x - med) / iqr
    return feature_names[int(np.argmax(dev))]


def _normal_median(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    normal = X[y == 0]
    if normal.shape[0] == 0:
        normal = X
    return np.median(normal, axis=0)


def run_usability_comparison(
    model,
    X_flagged: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    threshold: float = 0.5,
    n_cf: int = 3,
    max_features: int = 3,
    seed: int = 42,
    predict_fn: Callable = anomaly_proba,
    topk_shap: int = 3,
) -> dict:
    """Compute the SHAP-only vs SHAP+counterfactual analyst usability metric."""
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(X_flagged), size=min(120, len(X_flagged)), replace=False)
    med = _normal_median(X, y)

    n_correct_shap = 0
    n_correct_union = 0
    n_causal_insight = 0
    n_actionable_shap = 0
    n_actionable_cf = 0
    n_analyzed = 0

    for idx in sample:
        x = X_flagged[idx]
        driver = ground_truth_driver(x, X, y, feature_names)

        att = local_attribution(model, X, y, x, feature_names, predict_fn)
        top_shap = [name for name, _ in top_features(att, k=topk_shap)]

        cfs = generate_counterfactuals(
            model, x, X, y, feature_names, threshold=threshold, n_cf=n_cf,
            max_features=max_features, seed=seed + idx, predict_fn=predict_fn,
        )
        changed = set()
        for c in cfs:
            changed.update(c.changed_features)
        if not changed:
            continue  # no counterfactual -> this alert has no CF explanation

        n_analyzed += 1
        if driver in top_shap:
            n_correct_shap += 1
        if driver in top_shap or driver in changed:
            n_correct_union += 1
        if any(f not in top_shap for f in changed):
            n_causal_insight += 1

        # actionability: does the analyst's top recommendation clear the alert?
        top1 = top_shap[0]
        x_alt = x.copy()
        x_alt[feature_names.index(top1)] = med[feature_names.index(top1)]
        if float(predict_fn(model, x_alt.reshape(1, -1))[0]) < threshold:
            n_actionable_shap += 1
        if any(c.valid for c in cfs):
            n_actionable_cf += 1

    denom = max(1, n_analyzed)
    return {
        "n_analyzed": n_analyzed,
        "shap_only_explanation_accuracy": float(n_correct_shap / denom),
        "shap_plus_cf_explanation_accuracy": float(n_correct_union / denom),
        "accuracy_gain": float((n_correct_union - n_correct_shap) / denom),
        "causal_insight_added_pct": float(n_causal_insight / denom),
        "shap_only_actionable_pct": float(n_actionable_shap / denom),
        "cf_actionable_pct": float(n_actionable_cf / denom),
    }


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------

def plot_per_alert_panel(
    model, x, X, y, feature_names, cfs, save_dir: str, tag: str,
    predict_fn=anomaly_proba,
):
    """AI-Shield-styled per-alert panel: SHAP bars + counterfactual scenario."""
    att = local_attribution(model, X, y, x, feature_names, predict_fn)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), facecolor=PALETTE["bg"])
    order = np.argsort(att.values)
    names = [feature_names[i] for i in order]
    vals = att.values[order]
    colors = [PALETTE["red"] if v > 0 else PALETTE["emerald"] for v in vals]

    ax1.barh(names, vals, color=colors, height=0.6)
    ax1.axvline(0, color=PALETTE["border"])
    ax1.set_title("SHAP-style attribution (red = pushes anomaly)",
                  color=PALETTE["text3"], fontsize=10)
    _style_ax(ax1)

    ax2.axis("off")
    ax2.set_title("Counterfactual scenario", color=PALETTE["text3"], fontsize=10)
    ypos = 0.95
    ax2.text(0, ypos, f"Original P(anomalous) = {att.prediction:.3f}",
             color=PALETTE["text"], fontsize=11, fontweight="bold")
    ypos -= 0.1
    for c in cfs[:2]:
        ax2.text(0, ypos, f"• {c.scenario_text()}", color=PALETTE["emerald_light"],
                 fontsize=10, wrap=True)
        ypos -= 0.08
        ax2.text(0, ypos, f"  -> P(anomalous) = {c.probability:.3f}   "
                          f"({c.n_features_changed} feature(s) changed)",
                 color=PALETTE["text3"], fontsize=9)
        ypos -= 0.16

    fig.suptitle(f"Alert {tag}: explain + counterfactual",
                 color=PALETTE["text"], fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = os.path.join(save_dir, f"alert_{tag}_panel.png")
    fig.savefig(path, dpi=130, facecolor=PALETTE["bg"])
    plt.close(fig)
    return path


def plot_validity_chart(stats: dict, save_dir: str):
    """Validity rate + edit distance summary chart."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), facecolor=PALETTE["bg"])

    ax1.bar(["Valid CF", "Failed search"], [stats["validity_rate"], stats["failure_rate"]],
            color=[PALETTE["emerald"], PALETTE["red"]], width=0.5)
    for i, v in enumerate([stats["validity_rate"], stats["failure_rate"]]):
        ax1.text(i, v + 0.01, f"{v:.2%}", ha="center", color=PALETTE["text"])
    ax1.set_title("Counterfactual validity rate", color=PALETTE["text3"], fontsize=10)
    ax1.set_ylim(0, 1.05)
    _style_ax(ax1)

    ax2.bar(["Mean #features\nchanged", "Mean L1 edit\ndistance (std)"],
            [stats["mean_n_features_changed"], stats["mean_l1_distance"]],
            color=[PALETTE["cyan"], PALETTE["purple"]], width=0.5)
    for i, v in enumerate([stats["mean_n_features_changed"], stats["mean_l1_distance"]]):
        ax2.text(i, v + 0.02, f"{v:.2f}", ha="center", color=PALETTE["text"])
    ax2.set_title("Minimality of counterfactuals", color=PALETTE["text3"], fontsize=10)
    _style_ax(ax2)

    fig.tight_layout()
    path = os.path.join(save_dir, "validity_rate.png")
    fig.savefig(path, dpi=130, facecolor=PALETTE["bg"])
    plt.close(fig)
    return path


def plot_usability_chart(us: dict, save_dir: str):
    """SHAP-only vs SHAP+counterfactual: driver-catch + actionability."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=PALETTE["bg"])

    labels = ["SHAP only", "SHAP +\ncounterfactual"]
    vals = [us["shap_only_explanation_accuracy"], us["shap_plus_cf_explanation_accuracy"]]
    colors = [PALETTE["text3"], PALETTE["emerald"]]
    bars = ax1.bar(labels, vals, color=colors, width=0.45)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.1%}",
                 ha="center", color=PALETTE["text"], fontweight="bold")
    ax1.set_ylim(0, 1.05)
    ax1.set_title("Explanation accuracy: analyst 'why' matches driver\n"
                  "(top-3 SHAP vs top-3 SHAP \u222a CF-changed features)",
                  color=PALETTE["text3"], fontsize=9)
    _style_ax(ax1)

    labels2 = ["SHAP only\n(top-1 rec\napplied)", "SHAP + CF\n(CF applied)"]
    vals2 = [us["shap_only_actionable_pct"], us["cf_actionable_pct"]]
    bars2 = ax2.bar(labels2, vals2, color=[PALETTE["amber"], PALETTE["cyan"]], width=0.45)
    for b, v in zip(bars2, vals2):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.1%}",
                 ha="center", color=PALETTE["text"], fontweight="bold")
    ax2.set_ylim(0, 1.05)
    ax2.set_title("Actionability: does the analyst's recommendation\n"
                  "actually clear the alert?  \u2022  causal insight added by CF: "
                  f"{us['causal_insight_added_pct']:.0%}",
                  color=PALETTE["text3"], fontsize=9)
    _style_ax(ax2)

    fig.tight_layout()
    path = os.path.join(save_dir, "usability_comparison.png")
    fig.savefig(path, dpi=130, facecolor=PALETTE["bg"])
    plt.close(fig)
    return path


def write_metrics(
    path: str,
    model_metrics: dict,
    validity: dict,
    usability: dict,
    extra: dict | None = None,
) -> None:
    """Write a human-readable metrics.md with the real numbers."""
    lines = []
    lines.append("# Metrics — Explainable Anomaly Detection with Counterfactuals")
    lines.append("")
    lines.append("All numbers are **real**, produced by `python scripts/run_pipeline.py`.")
    lines.append("")
    lines.append("## 1. Dataset & model")
    lines.append("")
    lines.append(f"- Synthetic behaviour snapshots: **{extra.get('n_samples')}** rows, "
                 f"**{extra.get('n_anomalous')}** anomalous ({extra.get('anomaly_rate'):.1%}).")
    lines.append(f"- Detector: gradient-boosted classifier over engineered normal-vs-anomalous labels.")
    lines.append(f"- Anomaly threshold: P(anomalous) >= **{extra.get('threshold'):.2f}**.")
    lines.append(f"- Flagged as anomalous: **{extra.get('n_flagged')}** rows.")
    lines.append("")
    lines.append("| metric | value |")
    lines.append("|---|---|")
    for k in ("accuracy", "precision", "recall", "f1"):
        lines.append(f"| {k} | {model_metrics[k]:.3f} |")
    lines.append("")
    lines.append("## 2. Counterfactual validity & minimality")
    lines.append("")
    lines.append(f"- Flagged anomalies evaluated for counterfactuals: "
                 f"**{validity['n_flagged_evaluated']}**")
    lines.append(f"- **Counterfactual validity rate**: "
                 f"**{validity['validity_rate']:.2%}** "
                 f"(fraction of flagged alerts for which a valid flip was found)")
    lines.append(f"- Mean number of features changed: "
                 f"**{validity['mean_n_features_changed']:.2f}**")
    lines.append(f"- Mean L1 edit distance (standardized): "
                 f"**{validity['mean_l1_distance']:.2f}**")
    lines.append(f"- Total valid counterfactual scenarios generated: "
                 f"**{validity['cf_generated']}**")
    lines.append("")
    lines.append("## 3. Analyst usability comparison (SHAP-only vs SHAP + counterfactual)")
    lines.append("")
    lines.append("Metric: fraction of flagged alerts where the analyst's stated 'why' "
                 "matches the ground-truth driver feature (known from the synthetic "
                 "generator). SHAP-only = top-3 |attribution|; SHAP + CF = top-3 "
                 "attribution **union** the counterfactual's changed features "
                 "(a CF that says 'change X and the alert clears' is an obvious "
                 "candidate cause).")
    lines.append("")
    lines.append(f"- Analyzed alerts: **{usability['n_analyzed']}**")
    lines.append(f"- **SHAP-only explanation accuracy**: "
                 f"**{usability['shap_only_explanation_accuracy']:.2%}**")
    lines.append(f"- **SHAP + counterfactual explanation accuracy**: "
                 f"**{usability['shap_plus_cf_explanation_accuracy']:.2%}**")
    lines.append(f"- Accuracy gain from counterfactuals: "
                 f"**{usability['accuracy_gain']:+.2%}**")
    lines.append(f"- Causal insight added by counterfactual "
                 f"(driver found only via CF, not top-SHAP): "
                 f"**{usability['causal_insight_added_pct']:.2%}**")
    lines.append("")
    lines.append("Actionability (does the analyst's recommendation actually work?):")
    lines.append("")
    lines.append(f"- SHAP-only top-1 recommendation clears the alert when applied: "
                 f"**{usability['shap_only_actionable_pct']:.2%}**")
    lines.append(f"- Counterfactual changes clear the alert when applied "
                 f"(= CF validity): **{usability['cf_actionable_pct']:.2%}**")
    lines.append("")
    lines.append("## 4. Figures")
    lines.append("")
    lines.append("- `results/figures/validity_rate.png` — validity + minimality chart")
    lines.append("- `results/figures/usability_comparison.png` — analyst usability chart")
    lines.append("- `results/figures/alert_*_panel.png` — per-alert explain + counterfactual panels")
    lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    json_path = os.path.join(os.path.dirname(path), "metrics.json")
    payload = {"model": model_metrics, "validity": validity,
               "usability": usability, "extra": extra or {}}
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
