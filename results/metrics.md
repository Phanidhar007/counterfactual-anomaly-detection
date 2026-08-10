# Metrics — Explainable Anomaly Detection with Counterfactuals

All numbers are **real**, produced by `python scripts/run_pipeline.py`.

## 1. Dataset & model

- Synthetic behaviour snapshots: **1840** rows, **240** anomalous (13.0%).
- Detector: gradient-boosted classifier over engineered normal-vs-anomalous labels.
- Anomaly threshold: P(anomalous) >= **0.50**.
- Flagged as anomalous: **240** rows.

| metric | value |
|---|---|
| accuracy | 1.000 |
| precision | 1.000 |
| recall | 1.000 |
| f1 | 1.000 |

## 2. Counterfactual validity & minimality

- Flagged anomalies evaluated for counterfactuals: **60**
- **Counterfactual validity rate**: **100.00%** (fraction of flagged alerts for which a valid flip was found)
- Mean number of features changed: **1.80**
- Mean L1 edit distance (standardized): **4.17**
- Total valid counterfactual scenarios generated: **140**

## 3. Analyst usability comparison (SHAP-only vs SHAP + counterfactual)

Metric: fraction of flagged alerts where the analyst's stated 'why' matches the ground-truth driver feature (known from the synthetic generator). SHAP-only = top-3 |attribution|; SHAP + CF = top-3 attribution **union** the counterfactual's changed features (a CF that says 'change X and the alert clears' is an obvious candidate cause).

- Analyzed alerts: **60**
- **SHAP-only explanation accuracy**: **95.00%**
- **SHAP + counterfactual explanation accuracy**: **100.00%**
- Accuracy gain from counterfactuals: **+5.00%**
- Causal insight added by counterfactual (driver found only via CF, not top-SHAP): **56.67%**

Actionability (does the analyst's recommendation actually work?):

- SHAP-only top-1 recommendation clears the alert when applied: **41.67%**
- Counterfactual changes clear the alert when applied (= CF validity): **100.00%**

## 4. Figures

- `results/figures/validity_rate.png` — validity + minimality chart
- `results/figures/usability_comparison.png` — analyst usability chart
- `results/figures/alert_*_panel.png` — per-alert explain + counterfactual panels
