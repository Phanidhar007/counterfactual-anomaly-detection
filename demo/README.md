# cfano demo — Streamlit triage console (AI Shield theme)

A **live results dashboard** is deployed at https://counterfactual-anomaly-detection.vercel.app (real metrics + figures, AI Shield theme). This Streamlit app is the full local version.

## Run

```bash
pip install -r ../requirements.txt
streamlit run app.py
```

Open the URL streamlit prints (default http://localhost:8501).

## What you see

Dark, Vercel-style "AI Shield" console. Top stat cards show live aggregate
metrics (flagged alert count, counterfactual validity rate, mean features
changed, mean L1 edit distance). Left panel: alert queue (every flagged row
with its P(anomalous)) + behaviour snapshot + the ground-truth driver
feature. Right panel for the selected alert:

1. **SHAP-style feature importance** — signed bars; red pushes toward
   anomalous, emerald pushes toward normal.
2. **Counterfactual scenarios** — 2-3 DiCE-style "if X had been Y, this alert
   would NOT fire" sentences with the probability change and edit distance.

All explanations are computed live on the synthetic dataset (no dice-ml, no
shap — manual implementations). The console mirrors `results/figures/*.png`
produced by `scripts/run_pipeline.py`.


## 🌐 Live demo

https://counterfactual-anomaly-detection.vercel.app — real metrics + figures dashboard (AI Shield theme).
