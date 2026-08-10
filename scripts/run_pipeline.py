"""End-to-end pipeline for Explainable Anomaly Detection with Counterfactuals.

Steps
-----
1. generate synthetic log-anomaly dataset (data.py)
2. train gradient-boosted anomaly detector (model.py)
3. flag anomalous rows at P(anomalous) >= threshold
4. explain a sample of flagged rows with SHAP-style permutation attribution
5. generate DiCE-style counterfactuals (manual, no dice-ml)
6. evaluate: validity rate, edit distance, analyst usability comparison
7. save figures (per-alert panels, validity chart, usability chart)
8. write results/metrics.md + metrics.json with the real numbers

Run:  python scripts/run_pipeline.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from cfano import data  # noqa: E402
from cfano import model as mdl  # noqa: E402
from cfano import evaluate as ev  # noqa: E402
from cfano import counterfactuals as cf  # noqa: E402
from cfano import explain as exp  # noqa: E402

THRESHOLD = 0.5
N_SAMPLE_FLAGGED = 60
N_PANELS = 4
SEED = 42


def main() -> None:
    results_dir = os.path.join(REPO, "results")
    figures_dir = os.path.join(results_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    print("==> [1/7] generating synthetic log-anomaly dataset ...")
    df = data.generate_data(seed=SEED)
    X, y = df[data.FEATURES].values, df["label"].values
    print(f"    dataset: {X.shape}, anomalies={int(y.sum())}")

    print("==> [2/7] training anomaly detector (GradientBoosting) ...")
    model = mdl.train_gb(X, y, seed=SEED)
    model.fit(X, y)
    model_metrics = mdl.evaluate(model, X, y, threshold=THRESHOLD)
    print(f"    f1={model_metrics['f1']:.3f} accuracy={model_metrics['accuracy']:.3f}")

    print("==> [3/7] flagging anomalies (P(anomalous) >= 0.5) ...")
    prob = mdl.anomaly_proba(model, X)
    flagged_idx = np.where(prob >= THRESHOLD)[0]
    rng = np.random.default_rng(SEED)
    sample_idx = rng.choice(flagged_idx, size=min(N_SAMPLE_FLAGGED, len(flagged_idx)),
                            replace=False)
    X_flagged = X[sample_idx]
    print(f"    flagged={len(flagged_idx)}, evaluated sample={len(sample_idx)}")

    print("==> [4/7] generating counterfactuals + measuring validity ...")
    validity = cf.compute_validity_and_edits(
        model, X_flagged, X, y, data.FEATURES,
        threshold=THRESHOLD, n_cf=3, max_features=3, seed=SEED,
    )
    print(f"    validity_rate={validity['validity_rate']:.2%} "
          f"mean_features_changed={validity['mean_n_features_changed']:.2f}")

    print("==> [5/7] analyst usability comparison (SHAP-only vs SHAP+CF) ...")
    usability = ev.run_usability_comparison(
        model, X_flagged, X, y, data.FEATURES,
        threshold=THRESHOLD, n_cf=3, max_features=3, seed=SEED,
    )
    print(f"    shap_only={usability['shap_only_explanation_accuracy']:.2%} "
          f"shap+cf={usability['shap_plus_cf_explanation_accuracy']:.2%} "
          f"causal_insight={usability['causal_insight_added_pct']:.2%}")

    print("==> [6/7] saving figures ...")
    panel_paths = []
    for j, idx in enumerate(sample_idx[:N_PANELS]):
        x = X[idx]
        cfs = cf.generate_counterfactuals(
            model, x, X, y, data.FEATURES, threshold=THRESHOLD,
            n_cf=2, max_features=3, seed=SEED + j,
        )
        panel_paths.append(ev.plot_per_alert_panel(
            model, x, X, y, data.FEATURES, cfs, figures_dir, tag=f"{idx}"))
    ev.plot_validity_chart(validity, figures_dir)
    ev.plot_usability_chart(usability, figures_dir)
    print(f"    saved {len(panel_paths) + 2} figures to {figures_dir}")

    print("==> [7/7] writing results/metrics.md ...")
    extra = {
        "n_samples": int(X.shape[0]),
        "n_anomalous": int(y.sum()),
        "anomaly_rate": float(y.mean()),
        "threshold": THRESHOLD,
        "n_flagged": int(len(flagged_idx)),
    }
    ev.write_metrics(
        os.path.join(results_dir, "metrics.md"),
        model_metrics, validity, usability, extra,
    )
    print("    wrote results/metrics.md + results/metrics.json")

    print("\nDONE. Results summary:")
    print(f"  counterfactual validity rate     : {validity['validity_rate']:.2%}")
    print(f"  mean #features changed           : {validity['mean_n_features_changed']:.2f}")
    print(f"  SHAP-only explanation accuracy   : {usability['shap_only_explanation_accuracy']:.2%}")
    print(f"  SHAP+CF explanation accuracy     : {usability['shap_plus_cf_explanation_accuracy']:.2%}")
    print(f"  causal insight added by CF       : {usability['causal_insight_added_pct']:.2%}")


if __name__ == "__main__":
    main()
