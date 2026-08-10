"""cfano — Explainable Anomaly Detection with Counterfactuals.

A local, dependency-light toolkit that flags anomalous user login/session
behaviour (insider-threat / log-anomaly style), explains the flag with
SHAP-style permutation feature importance, and generates actionable
counterfactuals ("if X had been Y, this alert would NOT fire") using a
manual gradient-free local search (DiCE-style, no dice-ml required).
"""

__version__ = "0.1.0"
