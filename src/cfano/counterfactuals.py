"""Manual DiCE-style counterfactual search (gradient-free).

HARD RULE: dice-ml / alibi are NOT required. This module implements a
gradient-free local search that answers the analyst question:

    "what is the SMALLEST set of behaviour changes that would stop this
     alert from firing?"

Algorithm (a greedy, iterative feature-wise perturbation search):

1. Candidate values per feature are sampled from the *normal* population's
   distribution (quantiles 10/50/90 for continuous features, {0, 1} for
   binary ones). Changing a feature to one of these makes it "look normal".
2. We search over single-feature flips first, then two-feature combinations,
   then up to ``max_features`` features, keeping a beam of the best partial
   candidates. The objective to minimise is the standardized L1 edit
   distance to the original instance, subject to the constraint that the
   counterfactual flips the prediction below the anomaly threshold.
3. For diversity (the DiCE "Diverse Counterfactual Explanations" idea) we
   penalise candidates that are too close to counterfactuals already found,
   so the returned set contains genuinely different "what-if" scenarios.

Everything is deterministic given ``seed``. ``proximity`` (edit distance) and
``diversity`` are both explicit objectives like DiCE, but we never need the
dice-ml package.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .model import anomaly_proba


@dataclass
class Counterfactual:
    """One counterfactual explanation."""

    feature_names: list[str]
    original: np.ndarray        # original (flagged) feature vector
    counterfactual: np.ndarray  # minimal-changed, now-normal feature vector
    probability: float          # P(anomalous) after the change
    changed_features: list[str]
    n_features_changed: int
    l1_distance: float          # standardized L1 distance to original
    valid: bool                 # did the change actually flip the prediction?

    def scenario_text(self) -> str:
        """Human sentence: 'if X had been Y, this alert would NOT fire'."""
        parts = []
        for name in self.changed_features:
            i = self.feature_names.index(name)
            parts.append(f"{name} had been {self.counterfactual[i]:.1f}")
        return "if " + ", and ".join(parts) + ", this alert would NOT fire"


def _standard_scale(feature_col: np.ndarray) -> float:
    s = float(np.std(feature_col))
    return s if s > 1e-9 else 1.0


def _candidate_values_for_feature(X_norm: np.ndarray, i: int) -> np.ndarray:
    """Plausible 'normal' values for feature i, drawn from the normal pop."""
    col = X_norm[:, i]
    if np.all((col == 0) | (col == 1)):
        return np.array([0.0, 1.0])
    q = np.quantile(col, [0.1, 0.5, 0.9])
    # round count-like features to integers so scenarios read naturally
    if np.all(col == np.round(col)):
        q = np.round(q)
    return np.unique(q)


def generate_counterfactuals(
    model,
    x: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    threshold: float = 0.5,
    n_cf: int = 3,
    max_features: int = 3,
    beam_width: int = 20,
    seed: int = 42,
    predict_fn: Callable = anomaly_proba,
    candidate_budget: int = 3,
) -> list[Counterfactual]:
    """Generate up to ``n_cf`` diverse counterfactuals for a flagged row ``x``.

    Returns an empty list if no change within ``max_features`` flips the
    prediction (the search failed — that row is recorded as an invalid
    counterfactual by the evaluator).
    """
    rng = np.random.default_rng(seed)
    normal = X[y == 0]
    if normal.shape[0] == 0:
        normal = X

    scales = np.array([_standard_scale(X[:, i]) for i in range(X.shape[1])])
    orig_prob = float(predict_fn(model, x.reshape(1, -1))[0])
    if orig_prob < threshold:
        return []  # not flagged, nothing to explain

    # pre-build candidate value pool per feature (limited for speed)
    pool = [_candidate_values_for_feature(normal, i) for i in range(X.shape[1])]
    pool = [p[:candidate_budget] if len(p) > candidate_budget else p for p in pool]

    def l1_dist(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sum(np.abs(a - b) / scales))

    def flipped(prob: float) -> bool:
        return prob < threshold

    found: list[tuple[np.ndarray, float]] = []  # (candidate, distance)

    def diversity_penalty(cand: np.ndarray, alpha: float = 1.0) -> float:
        """DiCE-style diversity: penalise candidates near existing CFs."""
        if not found:
            return 0.0
        min_d = min(l1_dist(cand, f[0]) for f in found)
        return alpha * max(0.0, 1.0 / (min_d + 0.1))

    # ---- search ----
    n_feat = x.shape[0]

    # build list of (feature subset) combos, cheapest first
    subsets: list[tuple[int, ...]] = []
    for k in range(1, max_features + 1):
        from itertools import combinations

        combos = list(combinations(range(n_feat), k))
        rng.shuffle(combos)
        subsets.extend(combos)

    # greedy beam search over combinations
    best_per_subset: dict[int, tuple[np.ndarray, float]] = {}
    for combo in subsets:
        cand = x.copy()
        # choose the best candidate value per feature in the combo (beam)
        candidates = [cand]
        for fi in combo:
            new_candidates = []
            for base in candidates:
                for v in pool[fi]:
                    c = base.copy()
                    c[fi] = v
                    new_candidates.append(c)
            candidates = new_candidates[:beam_width]
        # keep the best flipping candidate from this subset
        best_flip: tuple[np.ndarray, float] | None = None
        best_score = np.inf
        for c in candidates:
            prob = float(predict_fn(model, c.reshape(1, -1))[0])
            if not flipped(prob):
                continue
            dist = l1_dist(c, x) + diversity_penalty(c)
            if dist < best_score:
                best_score = dist
                best_flip = (c, dist)
        if best_flip is not None:
            best_per_subset[len(combo)] = best_flip
        # early exit: if a single-feature flip exists we still try 2-feature
        # for diversity, but stop expanding beyond the first found count
        if len(found) >= max(n_cf, 1) and len(combo) >= 2 and len(best_per_subset) >= 2:
            break

    # collect candidates ordered by distance (diversity already penalised)
    ranked = sorted(best_per_subset.values(), key=lambda t: t[1])
    cf_results: list[Counterfactual] = []
    for cand, _dist in ranked:
        if len(cf_results) >= n_cf:
            break
        prob = float(predict_fn(model, cand.reshape(1, -1))[0])
        changed = [feature_names[i] for i in range(n_feat) if abs(cand[i] - x[i]) > 1e-9]
        cf_results.append(
            Counterfactual(
                feature_names=feature_names,
                original=x.copy(),
                counterfactual=cand,
                probability=prob,
                changed_features=changed,
                n_features_changed=len(changed),
                l1_distance=l1_dist(cand, x),
                valid=flipped(prob),
            )
        )
        found.append((cand, l1_dist(cand, x)))
    return cf_results


def compute_validity_and_edits(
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
) -> dict:
    """Batch metric: counterfactual validity rate + edit-distance stats.

    Runs the search on a sample of flagged anomalies and aggregates:
      validity_rate        : fraction of flagged rows with >= 1 valid CF
      mean_n_features      : mean number of features changed in the best CF
      mean_l1_distance     : mean standardized L1 distance of best CF
      failure_rate         : fraction where no CF within max_features flipped
      cf_generated         : total number of valid CF scenarios produced
    """
    per_row: list[dict] = []
    for i, x in enumerate(X_flagged):
        cfs = generate_counterfactuals(
            model, x, X, y, feature_names, threshold=threshold,
            n_cf=n_cf, max_features=max_features, seed=seed + i, predict_fn=predict_fn,
        )
        if cfs:
            valid_cfs = [c for c in cfs if c.valid]
        else:
            valid_cfs = []
        best = min(valid_cfs, key=lambda c: c.l1_distance) if valid_cfs else None
        per_row.append(
            {
                "has_cf": bool(valid_cfs),
                "n_features_changed": best.n_features_changed if best else max_features,
                "l1_distance": best.l1_distance if best else float("nan"),
                "cf_count": len(valid_cfs),
            }
        )

    n = len(per_row)
    valid = sum(r["has_cf"] for r in per_row)
    nfeat = [r["n_features_changed"] for r in per_row if r["has_cf"]]
    l1 = [r["l1_distance"] for r in per_row if r["has_cf"]]
    return {
        "n_flagged_evaluated": n,
        "validity_rate": float(valid / n) if n else 0.0,
        "failure_rate": float(1 - valid / n) if n else 0.0,
        "mean_n_features_changed": float(np.mean(nfeat)) if nfeat else 0.0,
        "mean_l1_distance": float(np.mean(l1)) if l1 else 0.0,
        "cf_generated": int(sum(r["cf_count"] for r in per_row)),
    }


if __name__ == "__main__":
    from .model import build_default_model

    model, X, y, df = build_default_model()
    flagged = X[(anomaly_proba(model, X) >= 0.5)][:5]
    print(compute_validity_and_edits(model, flagged, X, y, list(df.columns[:-1])))
