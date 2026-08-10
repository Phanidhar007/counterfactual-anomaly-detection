# Explainable Anomaly Detection with Counterfactuals

**cfano** — every flagged anomaly gets a SHAP-style feature-importance
explanation **and** an actionable counterfactual:

> *"if login_hour had been 9.0 (instead of 3.0), and weekend_flag had been 0
> (instead of 1), this alert would NOT fire — P(anomalous) 0.97 → 0.02."*

Local, dependency-light, AI-Shield-styled triage console (Streamlit). No
`dice-ml`, no `shap`, no `alibi` — both explanations are implemented manually
so the whole repo runs on the installed SciPy stack.

---

## 🌐 Live demo

**https://counterfactual-anomaly-detection.vercel.app** — live results dashboard: real metrics from `results/metrics.md` plus charts from `results/figures/` (AI Shield dark theme, no model executed server-side).

Interactive **local** demo (Streamlit): `streamlit run demo/app.py` — see [demo/README.md](demo/README.md).

## 1. Threat model

**Problem.** Insider threats and compromised accounts are *stealthy*: an
attacker who steals a legitimate user's credentials behaves "mostly normal"
and evades signature/rule detection. Log-anomaly detectors (e.g.
IsolationForest / supervised behaviour classifiers) catch the deviations, but
they produce only a score — a SOC analyst sees **"alert: anomalous"** with no
idea *why*, and every alert is a manual, expensive investigation. In a
large-enterprise SIEM this means alert fatigue, slow triage, and missed
attacks.

**Why counterfactuals fix this.** An importance chart says "feature X pushed
the score up 0.4". A counterfactual says *"if you change X to a normal value,
the alert clears."* That is a **verified, minimal, causal scenario** the
analyst can act on and can even test against the model. It converts a score
into a hypothesis about what behaviour needs to change — and (as measured in
section 4) importance bars alone often point at features that **do not** clear
the alert when actually changed, while the counterfactual is valid by
construction.

**Adversary capability assumptions.** The adversary has legitimate access to
a user's account (phished/stolen credentials or a malicious insider) and
operates through normal channels — off-hours logins, bulk reads of sensitive
shares, weekend automation, access from outside the VPN. The defender's
goal is not to stop any one action but to **surface each behaviour deviation
in terms an analyst can reason about**: *which* feature deviates, *how far*,
and *what minimal correction clears the alert*.

**What this repo demonstrates.**

1. A log-anomaly / insider-threat detector over synthetic per-user behaviour
   snapshots (off-hours logins, mass exfiltration, weekend automation,
   non-VPN access archetypes).
2. SHAP-style per-alert attribution via permutation importance (no `shap`).
3. DiCE-style **counterfactual generation via manual gradient-free local
   search** (no `dice-ml`): minimal feature changes that flip the prediction,
   with a proximity (edit-distance) objective and a diversity penalty like
   DiCE's "Diverse Counterfactual Explanations".
4. Concrete measurement of both claims — counterfactual validity rate and an
   analyst-usability comparison (SHAP-only vs SHAP + counterfactual).

---

## 2. Install

Requires Python ≥ 3.10 with the standard SciPy stack. Verified on Python
3.13 with numpy 2.4, scikit-learn 1.8, pandas 3.0, matplotlib 3.10,
streamlit 1.57.

```bash
git clone https://github.com/Phanidhar007/counterfactual-anomaly-detection
cd counterfactual-anomaly-detection
python -m venv .venv && .venv\Scripts\activate        # Windows
# .venv/bin/activate                                  # macOS / Linux
pip install -r requirements.txt
```

**Heavy libraries are optional.** `dice-ml`, `shap` and `alibi` are listed
(commented) in `requirements.txt` as drop-in alternatives; the repo runs
end-to-end without them.

---

## 3. Run

**End-to-end pipeline** (trains, flags, explains, generates counterfactuals,
evaluates, writes `results/metrics.md` + figures):

```bash
python scripts/run_pipeline.py
```

**Interactive triage console** (AI Shield dark theme; select an alert from
the queue → see SHAP bars + the counterfactual scenario):

```bash
streamlit run demo/app.py
```

**Notebook** (same pipeline, step by step):

```bash
jupyter notebook notebooks/counterfactual_experiment.ipynb
```

---

## 4. Results

Real numbers from a local run of `scripts/run_pipeline.py` — see
`results/metrics.md` for the full report.

| metric | value |
|---|---|
| Dataset (behaviour snapshots) | 1840 rows · 240 anomalous (13.0%) |
| Detector accuracy / F1 | 1.000 / 1.000 |
| Flagged as anomalous | 240 |
| **Counterfactual validity rate** | **100.0%** |
| Mean features changed per CF | 1.80 |
| Mean L1 edit distance (std) | 4.17 |
| SHAP-only explanation accuracy | 95.0% |
| **SHAP + CF explanation accuracy** | **100.0%** (+5.0%) |
| Causal insight added by CF | 56.7% |
| SHAP-only top-1 rec clears alert | 41.7% |
| **CF changes clear alert** | **100.0%** |

**Reading the numbers.**

- *Validity rate 100%* — for every flagged alert the local search found a
  small (≤3-feature) change that genuinely flips the model below threshold.
- *1.80 features / 4.17 L1* — the fixes are minimal: the counterfactual is
  close to the observed behaviour, so the "fix" is believable.
- *Explanation accuracy 95 → 100%* — on top of SHAP bars, the counterfactual
  recovered the true driver in the remaining alerts; and in **57%** of alerts
  the counterfactual changed a feature the SHAP bars didn't rank top-3 (it
  surfaces under-rated causes).
- *Actionability 41.7 → 100%* — the sharpest finding: when an analyst actually
  *applies* the SHAP top-1 recommendation, it clears the alert less than half
  the time (importance ≠ actionability); the counterfactual clears it 100% of
  the time **by construction** (it is verified against the model).

Figures saved to `results/figures/`: `validity_rate.png`,
`usability_comparison.png`, and per-alert `alert_<id>_panel.png`.

---

## 5. Layout

```
counterfactual-anomaly-detection/
  README.md
  requirements.txt
  .gitignore
  src/cfano/
    __init__.py
    data.py            # synthetic log-anomaly / insider-threat dataset generator
    model.py           # GradientBoosting + logistic + IsolationForest detectors
    explain.py         # SHAP-like permutation/local attribution (no shap)
    counterfactuals.py # manual DiCE-style gradient-free counterfactual search
    evaluate.py        # validity rate, edit distance, usability comparison, plots
  scripts/
    run_pipeline.py    # end-to-end pipeline -> results/metrics.md + figures
  notebooks/
    counterfactual_experiment.ipynb
  demo/
    app.py             # local Streamlit console (AI Shield dark theme)
    README.md
  results/
    metrics.md         # REAL numbers from an actual pipeline run
    metrics.json
    figures/           # validity chart, usability chart, per-alert panels
```

## 6. Notes & deviations from spec

- `dice-ml` / `alibi` / `shap` are **not** used; all three are implemented
  manually per the HARD RULE, and listed as optional in `requirements.txt`.
- The "analyst usability comparison" is a simulated evaluation against the
  synthetic generator's known ground-truth driver feature; the metric is
  defined precisely in `src/cfano/evaluate.py` (driver = largest standardized
  deviation from the normal median; SHAP+CF uses top-3 SHAP ∪ CF-changed).
- `torch` is available but unnecessary here — sklearn suffices for the
  counterfactual search, keeping the full run to a few seconds on CPU.
