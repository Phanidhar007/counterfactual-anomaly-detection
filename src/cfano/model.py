"""Anomaly model (sklearn).

We train a supervised classifier over engineered normal-vs-anomalous labels
(a logistic-regression baseline plus a gradient-boosting model). Predictions
are probabilistic (predict_proba), so counterfactual search can act against a
decision threshold on P(anomalous).

A contamination-fitted IsolationForest is also provided as an unsupervised
baseline; the counterfactual machinery works with any object exposing a
``predict_proba`` returning [P(normal), P(anomalous)].
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import cfano.data as data


def train_logistic(X, y, seed: int = 42):
    """Linear baseline (coefficient attribution is meaningful for it)."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))


def train_gb(X, y, seed: int = 42):
    """Gradient boosting — stronger nonlinear model used as the main detector."""
    return GradientBoostingClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.1, random_state=seed
    )


def train_isolation(X, y=None, seed: int = 42, contamination: float = 0.1):
    """Unsupervised baseline fitted without labels (contamination assumed)."""
    return IsolationForest(n_estimators=200, contamination=contamination,
                           random_state=seed, n_jobs=1)


def anomaly_proba(model, X) -> np.ndarray:
    """P(anomalous) column vector, shape (n,)."""
    p = model.predict_proba(X)
    return p[:, 1]  # assumes classes are (0 normal, 1 anomalous)


def iso_anomaly_proba(model, X) -> np.ndarray:
    """Unsupervised fallback: map -score to a pseudo-probability via a logistic."""
    s = model.decision_function(X)
    return 1.0 / (1.0 + np.exp(s / np.std(s) + 0.5))  # low score -> high prob


def evaluate(model, X, y, threshold: float = 0.5) -> dict:
    prob = anomaly_proba(model, X)
    pred = (prob >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "anomaly_rate": float(y.mean()),
        "predicted_anomaly_rate": float(pred.mean()),
        "classification_report": classification_report(y, pred, digits=3, zero_division=0),
    }


def build_default_model(seed: int = 42):
    """One-call convenience: generate data, train GB detector, return artefacts."""
    df = data.generate_data(seed=seed)
    X = df[data.FEATURES].values
    y = df["label"].values
    model = train_gb(X, y, seed=seed)
    model.fit(X, y)
    return model, X, y, df


if __name__ == "__main__":
    df = data.generate_data()
    X, y = df[data.FEATURES].values, df["label"].values
    m = train_gb(X, y)
    m.fit(X, y)
    print(evaluate(m, X, y))
