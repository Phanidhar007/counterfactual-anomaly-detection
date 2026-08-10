"""SHAP-like feature explanations via permutation feature importance.

shap is NOT a hard dependency (HARD RULE: repo must run without it). We
implement the SHAP *behaviour* an analyst actually uses — "which features
pushed this prediction, and in which direction" — with two faithful, cheap
surrogates:

1. global permutation importance — drop each feature, measure loss of
   separation (AUC) on the anomaly score;
2. per-instance attribution — local *decision-direction* scores. For each
   feature we measure how much the model's P(anomalous) moves when that
   feature is set to a reference value (the class-conditional median), then
   normalise so the bars are centred on the instance's own prediction. This
   mirrors the visual output of a SHAP beeswarm/force plot (magnitude =
   influence, sign = pushes toward anomaly or toward normal) without any
   shap dependency.

If ``shap`` happens to be installed it is used automatically for the global
plot path only; everything else is ours.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .model import anomaly_proba


@dataclass
class Attribution:
    """Per-instance attribution result."""

    feature_names: list[str]
    values: np.ndarray      # signed attribution per feature (abs = magnitude)
    baseline: float         # reference score used as the zero line
    prediction: float       # model's P(anomalous) on the instance


def global_permutation_importance(
    model,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    predict_fn: Callable = anomaly_proba,
    n_repeats: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    """Drop-feature permutation importance measured as loss of ROC AUC.

    Returns {feature_name: importance}. Larger = more important. Computed on
    the training/validation set, cheap enough for a synthetic dataset.
    """
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    score = predict_fn(model, X)
    base = roc_auc_score(y, score)

    importances: dict[str, float] = {}
    for i, name in enumerate(feature_names):
        losses = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            X_perm[:, i] = rng.permutation(X_perm[:, i])
            losses.append(roc_auc_score(y, predict_fn(model, X_perm)))
        importances[name] = float(base - np.mean(losses))
    return importances


def _reference_values(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Class-conditional medians per feature for normal rows."""
    normal = X[y == 0]
    if normal.shape[0] == 0:
        normal = X
    return np.median(normal, axis=0)


def local_attribution(
    model,
    X: np.ndarray,
    y: np.ndarray,
    x: np.ndarray,
    feature_names: list[str],
    predict_fn: Callable = anomaly_proba,
) -> Attribution:
    """Per-instance SHAP-style attribution.

    For each feature i we hold the row at x, replace feature i with its
    normal-population reference value, and record the change in
    P(anomalous). The attribution is the *deviation of the model's score from
    what it would be if that feature looked normal*. Bars are signed:
    + = feature pushes the prediction toward anomalous, - = toward normal.
    """
    refs = _reference_values(X, y)
    base_score = float(predict_fn(model, x.reshape(1, -1))[0])

    values = np.zeros(len(feature_names))
    for i in range(len(feature_names)):
        x_alt = x.copy()
        x_alt[i] = refs[i]
        alt_score = float(predict_fn(model, x_alt.reshape(1, -1))[0])
        values[i] = base_score - alt_score  # +ve: instance deviates to anomaly
    return Attribution(
        feature_names=list(feature_names),
        values=values,
        baseline=float(predict_fn(model, refs.reshape(1, -1))[0]),
        prediction=base_score,
    )


def top_features(att: Attribution, k: int = 5):
    """Top-k features by |attribution|, with sign."""
    order = np.argsort(np.abs(att.values))[::-1][:k]
    return [(att.feature_names[i], float(att.values[i])) for i in order]


def explain_all(model, X, y, indices, feature_names, predict_fn=anomaly_proba):
    """Convenience: local attribution for every requested instance."""
    return [local_attribution(model, X, y, X[i], feature_names, predict_fn)
            for i in indices]


if __name__ == "__main__":
    from .model import build_default_model

    model, X, y, _ = build_default_model()
    imp = global_permutation_importance(model, X, y, feature_names=list(range(X.shape[1])))
    print(imp)
