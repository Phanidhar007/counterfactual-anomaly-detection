"""Local Streamlit demo — AI Shield dark theme.

Per-alert triage panel: pick a flagged alert from the sidebar → see the
SHAP-style importance bars and the generated counterfactual scenario
("if X had been Y, this alert would NOT fire") plus validity/edit stats.

Run:  streamlit run demo/app.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import streamlit as st

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from cfano import data  # noqa: E402
from cfano import evaluate as ev  # noqa: E402
from cfano import model as mdl  # noqa: E402
from cfano import counterfactuals as cf  # noqa: E402
from cfano import explain as exp  # noqa: E402

THRESHOLD = 0.5
ACCENT = "#10b981"
RED = "#ef4444"
BG = "#030303"

st.set_page_config(page_title="cfano — Counterfactual Anomaly Triage", page_icon="🛡️", layout="wide")

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300..700&family=Plus+Jakarta+Sans:wght@400..700&display=swap');
    :root {{ --bg:{BG}; --card:#09090b; --border:#18181b; --emerald:{ACCENT}; --red:{RED}; }}
    .stApp {{ background:{BG}; font-family:'Plus Jakarta Sans',sans-serif; }}
    h1,h2,h3 {{ font-family:'Space Grotesk',sans-serif; letter-spacing:-0.02em; color:#fff; }}
    .brand {{ display:flex; align-items:center; gap:10px; font-family:'Space Grotesk',sans-serif; font-weight:700; color:#fff; }}
    .brand .dot {{ width:10px; height:10px; border-radius:50%; background:{ACCENT}; box-shadow:0 0 12px {ACCENT}; }}
    .section-label {{ font-family:ui-monospace,monospace; font-size:11px; color:{ACCENT}; letter-spacing:.15em; text-transform:uppercase; }}
    .stat-card {{ padding:16px; border-radius:14px; border:1px solid #27272a; background:#09090b; box-shadow:0 8px 30px rgba(0,0,0,.8); }}
    .stat-card .label {{ font-family:ui-monospace,monospace; font-size:10px; color:#71717a; letter-spacing:.12em; text-transform:uppercase; }}
    .stat-card .value {{ font-family:ui-monospace,monospace; font-size:22px; font-weight:800; color:#fff; }}
    .badge {{ font-family:ui-monospace,monospace; font-size:10px; font-weight:700; text-transform:uppercase; padding:3px 8px; border-radius:4px; }}
    .badge.danger {{ background:rgba(239,68,68,.12); color:#f87171; }}
    .badge.ok {{ background:rgba(16,185,129,.12); color:{ACCENT}; }}
    .scenario {{ padding:14px; border-radius:12px; border:1px solid #27272a; background:rgba(0,0,0,.5); font-family:ui-monospace,monospace; font-size:13px; color:#d4d4d8; }}
    .alert-card {{ padding:12px 16px; border-radius:12px; border:1px solid #27272a; background:#09090b; margin-bottom:8px; cursor:pointer; }}
    .muted {{ color:#a1a1aa; }}
    .grad-title {{ background:linear-gradient(135deg,#fff,#f4f4f5 50%,#a1a1aa); -webkit-background-clip:text; background-clip:text; color:transparent; }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="brand"><span class="dot"></span>cfano / Explainable Anomaly Detection with Counterfactuals</div>', unsafe_allow_html=True)
st.markdown('<span class="section-label">AI Shield · local triage console</span>', unsafe_allow_html=True)
st.markdown('<h1 class="grad-title">Counterfactual Anomaly Triage</h1>', unsafe_allow_html=True)
st.caption("Every alert gets a SHAP-style explanation **and** an actionable counterfactual: *if X had been Y, this alert would NOT fire*.")


@st.cache_resource
def build():
    df = data.generate_data(seed=42)
    X, y = df[data.FEATURES].values, df["label"].values
    model = mdl.train_gb(X, y, seed=42)
    model.fit(X, y)
    prob = mdl.anomaly_proba(model, X)
    flagged = np.where(prob >= THRESHOLD)[0]
    return model, X, y, df, prob, flagged


model, X, y, df, prob, flagged = build()

# ---- aggregate stats ----
validity = cf.compute_validity_and_edits(
    model, X[flagged[:120]], X, y, data.FEATURES,
    threshold=THRESHOLD, n_cf=3, max_features=3, seed=42,
)

colA, colB, colC, colD = st.columns(4)
colA.markdown('<div class="stat-card"><div class="label">Flagged alerts</div><div class="value">{}</div></div>'.format(len(flagged)), unsafe_allow_html=True)
colB.markdown(f'<div class="stat-card"><div class="label">Counterfactual validity</div><div class="value">{validity["validity_rate"]:.0%}</div></div>', unsafe_allow_html=True)
colC.markdown(f'<div class="stat-card"><div class="label">Mean features changed</div><div class="value">{validity["mean_n_features_changed"]:.1f}</div></div>', unsafe_allow_html=True)
colD.markdown(f'<div class="stat-card"><div class="label">Mean L1 edit dist</div><div class="value">{validity["mean_l1_distance"]:.1f}</div></div>', unsafe_allow_html=True)

st.markdown("---")
left, right = st.columns([1, 2])

with left:
    st.markdown('<span class="section-label">Alert queue</span>', unsafe_allow_html=True)
    options = {}
    for idx in flagged[:120]:
        lbl = f"#{idx}  ·  P={prob[idx]:.3f}"
        options[lbl] = idx
    sel_label = st.selectbox("Select a flagged alert", list(options), label_visibility="collapsed")
    idx = options[sel_label]
    x = X[idx]
    driver = ev.ground_truth_driver(x, X, y, data.FEATURES)

    st.markdown(
        f'<div class="badge danger">FLAGGED · P={prob[idx]:.3f}</div> '
        f'<span class="muted"> driver feature: <b>{driver}</b></span>',
        unsafe_allow_html=True,
    )
    st.markdown("**Behaviour snapshot**")
    st.dataframe(pd.DataFrame([df.loc[idx, data.FEATURES].round(2)], index=[idx]), use_container_width=True)

with right:
    cfs = cf.generate_counterfactuals(
        model, x, X, y, data.FEATURES, threshold=THRESHOLD,
        n_cf=3, max_features=3, seed=42 + int(idx),
    )

    st.markdown('<span class="section-label">SHAP-style feature importance</span>', unsafe_allow_html=True)
    att = exp.local_attribution(model, X, y, x, data.FEATURES)
    imp_df = pd.DataFrame({
        "feature": data.FEATURES,
        "attribution (pushes toward anomaly)": att.values,
    }).sort_values("attribution (pushes toward anomaly)", ascending=False)
    st.bar_chart(imp_df.set_index("feature"))

    st.markdown('<span class="section-label">Counterfactual scenarios</span>', unsafe_allow_html=True)
    if cfs:
        for c in cfs[:2]:
            valid_badge = '<span class="badge ok">valid flip</span>' if c.valid else '<span class="badge danger">no flip</span>'
            st.markdown(
                f'<div class="scenario">{c.scenario_text()}<br>'
                f'<span class="muted">P(anomalous) {att.prediction:.3f} → {c.probability:.3f} · '
                f'{c.n_features_changed} feature(s) · L1={c.l1_distance:.2f}</span> {valid_badge}</div>',
                unsafe_allow_html=True,
            )
    else:
        st.markdown('<div class="scenario">No counterfactual within 3 feature changes flips this alert.</div>', unsafe_allow_html=True)

st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#71717a;font-size:12px;padding:1rem 0">'
    "AI Shield console · manual DiCE-style counterfactuals (no dice-ml) · "
    "SHAP-style via permutation attribution (no shap) · results/metrics.md carries the real numbers</div>",
    unsafe_allow_html=True,
)
