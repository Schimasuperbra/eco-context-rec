"""Explicit signed linear ranking directions selected by inner recipient AUC.

There is no pooled logistic fit in this module. A candidate is a fixed direction
on the ORIGINAL similarity scale, evaluated separately in each inner holdout.
Only rows supplied by the outer TRAINING call can enter this search. Intercepts
and positive overall scale are not identifiable from rankings: b0=0 and
max(abs(w))=1 fix these two conventions. Scores are not probabilities/logits.
"""
from __future__ import annotations

import math
from itertools import combinations, product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.base import BaseEstimator

from .recipient_cv import PROTOCOL, weighted_objectives, whole_recipient_plan

SEARCH_VERSION = "1.1.0"
BUDGETS = {
    "quick": {"angles": 144, "sphere_pairs": 128, "refine_rounds": 1, "refine_best": 4},
    "standard": {"angles": 1440, "sphere_pairs": 2048, "refine_rounds": 2, "refine_best": 8},
}
SYMBOL = {"local_fit": "F", "nearest_resident_similarity": "R", "vacancy": "V"}


def linear_scores(X, weights):
    """Shared arithmetic for search, deployment and the exact F-R anchor.

    Avoid sigmoid saturation and preserve ties. Summing columns in a fixed order
    also avoids batch-dependent BLAS accumulation differences at exact anchors.
    """
    x = np.asarray(X, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    single = w.ndim == 1
    if single:
        w = w[None, :]
    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[1]:
        raise ValueError("Input columns and direction dimensions disagree.")
    if not np.isfinite(x).all() or not np.isfinite(w).all():
        raise ValueError("Direction scores require finite features and weights.")
    s = np.zeros((len(x), len(w)), dtype=np.float64)
    for j in range(x.shape[1]):
        s += x[:, j, None] * w[None, :, j]
    return s[:, 0] if single else s


class LinearDirectionScore(BaseEstimator):
    """Serializable ranking rule, compatible with the existing Pipeline API.

    fit validates and stores a CV-selected direction. It performs NO second
    optimisation, logistic calibration, sign flip or classification fit.
    """

    score_kind = "linear_direction"

    def __init__(self, weights):
        self.weights = weights

    def fit(self, X, y=None):
        x = np.asarray(X, dtype=np.float64)
        w = np.asarray(self.weights, dtype=np.float64)
        if x.ndim != 2 or len(x) == 0 or w.shape != (x.shape[1],):
            raise ValueError("Invalid direction or training feature shape.")
        if not np.isfinite(x).all() or not np.isfinite(w).all() or (not np.any(w)):
            raise ValueError("A finite, nonzero linear direction is required.")
        if not np.isclose(np.max(np.abs(w)), 1.0, atol=1e-12, rtol=0):
            raise ValueError("Weights must use max(abs(raw weights)) = 1.")
        self.n_features_in_ = x.shape[1]
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.coef_ = w[None, :].copy()
        self.intercept_ = np.array([0.0])
        self.training_mean_ = x.mean(axis=0)
        self.training_scale_ = x.std(axis=0, ddof=0)
        self.n_seen_ = len(x)
        return self

    def decision_function(self, X):
        if not hasattr(self, "coef_"):
            raise ValueError("Direction model has not been fitted/initialised.")
        if isinstance(X, pd.DataFrame) and hasattr(self, "feature_names_in_"):
            if list(X.columns) != list(self.feature_names_in_):
                raise ValueError("Prediction feature names/order differ from the saved direction.")
        return linear_scores(X, self.coef_[0])


def _normalise(vector):
    v = np.asarray(vector, dtype=np.float64).copy()
    scale = float(np.max(np.abs(v)))
    if not np.isfinite(v).all() or scale == 0:
        raise ValueError("Cannot normalise a zero or nonfinite direction.")
    v /= scale
    v[np.abs(v) < 1e-14] = 0.0
    v[np.abs(v - 1.0) < 1e-14] = 1.0
    v[np.abs(v + 1.0) < 1e-14] = -1.0
    return v


class _Directions:
    def __init__(self, dimension):
        self.dimension = dimension
        self.weights = []
        self.sources = []
        self.keys = set()

    def add(self, vector, source):
        v = _normalise(vector)
        if v.shape != (self.dimension,):
            raise ValueError("Candidate dimension mismatch.")
        key = tuple(np.round(v, 12))
        if key not in self.keys:
            self.keys.add(key)
            self.weights.append(v)
            self.sources.append(source)

    def array(self):
        return np.asarray(self.weights, dtype=np.float64)


def initial_directions(features, budget="standard"):
    """Fixed, label-free starting grid; all signs and zero-weight subspaces.

    F/R explicitly include +(F-R), -(F-R), and +/- every individual input.
    FG/RG cannot contain F-R (one input is absent); they include both signed
    axes plus a full circle. FRG also contains the full grid of every pair.
    """
    if budget not in BUDGETS:
        raise ValueError("Direction budget must be quick or standard.")
    if len(features) not in (2, 3) or len(set(features)) != len(features):
        raise ValueError("Explicit direction search supports two or three distinct inputs.")
    b = BUDGETS[budget]
    d = len(features)
    grid = _Directions(d)
    if {"local_fit", "nearest_resident_similarity"}.issubset(features):
        w = np.zeros(d)
        w[features.index("local_fit")] = 1.0
        w[features.index("nearest_resident_similarity")] = -1.0
        grid.add(w, "anchor:F-R")
        grid.add(-w, "anchor:R-F")
    for (i, feature) in enumerate(features):
        w = np.zeros(d)
        w[i] = 1.0
        grid.add(w, "anchor:+" + SYMBOL.get(feature, feature))
        grid.add(-w, "anchor:-" + SYMBOL.get(feature, feature))
    for values in product((-1.0, 0.0, 1.0), repeat=d):
        if any(values):
            grid.add(values, "integer_direction")
    for (a, c) in combinations(range(d), 2):
        for angle in np.linspace(0.0, 2 * np.pi, b["angles"], endpoint=False):
            w = np.zeros(d)
            w[a] = np.cos(angle)
            w[c] = np.sin(angle)
            grid.add(w, "circle:" + str(a) + str(c))
    if d == 3:
        n = b["sphere_pairs"]
        golden = np.pi * (3.0 - np.sqrt(5.0))
        for i in range(n):
            z = 1.0 - 2.0 * (i + 0.5) / n
            radial = np.sqrt(max(0.0, 1.0 - z * z))
            w = [radial * np.cos(i * golden), radial * np.sin(i * golden), z]
            grid.add(w, "sphere")
            grid.add(-np.asarray(w), "sphere:opposite")
    return grid


def macro_auc_columns(y, scores, recipients):
    """Exact tie-aware within-recipient macro AUC for all candidate columns."""
    y = np.asarray(y, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    recipients = np.asarray(recipients)
    if s.ndim == 1:
        s = s[:, None]
    if s.shape[0] != len(y) or len(recipients) != len(y) or (not np.isfinite(s).all()):
        raise ValueError("Invalid rows for direction AUC.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Only explicit binary labels are accepted.")
    values = []
    for r in pd.unique(recipients):
        ids = np.flatnonzero(recipients == r)
        yy = y[ids]
        n1 = int(yy.sum())
        n0 = len(yy) - n1
        if not n0 or not n1:
            continue
        ranks = rankdata(s[ids], method="average", axis=0)
        values.append((ranks[yy == 1].sum(axis=0) - n1 * (n1 + 1) / 2.0) / (n1 * n0))
    if not values:
        raise ValueError(
            "Inner holdout has no recipient with both labels; use country grouping or fewer folds."
        )
    return np.mean(values, axis=0)


def _score_holdout(X, y, recipients, weights, ids):
    ids = np.asarray(ids, dtype=int)
    x = X[ids]
    yy = y[ids]
    rr = recipients[ids]
    blocks = []
    for start in range(0, len(weights), 256):
        blocks.append(macro_auc_columns(yy, linear_scores(x, weights[start : start + 256]), rr))
    return np.concatenate(blocks)


def _evaluate(X, y, recipients, weights, folds, n_jobs):
    if n_jobs == 0:
        raise ValueError("n_jobs cannot be zero.")
    if n_jobs == 1:
        values = [_score_holdout(X, y, recipients, weights, hold) for (_, hold) in folds]
    else:
        values = Parallel(n_jobs=n_jobs, prefer="threads")(
            (delayed(_score_holdout)(X, y, recipients, weights, hold) for (_, hold) in folds)
        )
    return np.asarray(values, dtype=float).T


def _refine(grid, scores, budget, round_index, split_weights):
    b = BUDGETS[budget]
    w = grid.array()
    d = grid.dimension
    (means, _) = weighted_objectives(scores, split_weights)
    order = np.lexsort((np.arange(len(w)), np.count_nonzero(w, axis=1), -means))
    if d == 2:
        step = 2 * np.pi / b["angles"] / 4 ** (round_index + 1)
        for i in order[: b["refine_best"]]:
            angle = np.arctan2(w[i, 1], w[i, 0])
            for k in (-2, -1, 1, 2):
                t = angle + k * step
                grid.add([np.cos(t), np.sin(t)], f"refine_{round_index + 1}:{i}")
    else:
        radius = (0.1 if budget == "quick" else 0.035) / 4**round_index
        for i in order[: b["refine_best"]]:
            unit = w[i] / np.linalg.norm(w[i])
            axis = np.zeros(3)
            axis[np.argmin(np.abs(unit))] = 1.0
            u = np.cross(unit, axis)
            u /= np.linalg.norm(u)
            v = np.cross(unit, u)
            for angle in np.linspace(0.0, 2 * np.pi, 16, endpoint=False):
                new = unit + radius * (np.cos(angle) * u + np.sin(angle) * v)
                grid.add(new, f"refine_{round_index + 1}:{i}")


def search_directions(
    d, features, folds, *, budget="standard", n_jobs=1, selection="best", extra_directions=()
):
    """Select a finite signed direction using the SAME provided inner folds.

    The objective gives each complete recipient equal weight across internal
    holdouts, matching the nonlinear selection branch. No fit occurs in a holdout, because
    each direction is fixed before its scores are assessed; these are tuning
    statistics, not validation evidence. The enclosing outer comparison remains
    the generalisation test.
    """
    if selection not in {"best", "one-se"}:
        raise ValueError("Unknown selection rule.")
    X = d[features].to_numpy(np.float64)
    y = d.label.to_numpy(int)
    r = d.recipient.to_numpy()
    if not np.isfinite(X).all() or len(np.unique(y)) != 2:
        raise ValueError("Direction search needs finite complete features and both labels.")
    if len(folds) < 2:
        raise ValueError("Direction selection requires at least two inner folds.")
    for (train, hold) in folds:
        train = np.asarray(train, dtype=int)
        hold = np.asarray(hold, dtype=int)
        if (
            not len(train)
            or not len(hold)
            or len(np.intersect1d(train, hold))
            or (len(hold) != len(np.unique(hold)))
        ):
            raise ValueError("Invalid or overlapping inner split.")
        if min(train.min(), hold.min()) < 0 or max(train.max(), hold.max()) >= len(d):
            raise ValueError("Inner fold indexes exceed the supplied outer-training rows.")
    (split_weights, support_table, _, protocol) = whole_recipient_plan(d, folds)
    grid = initial_directions(list(features), budget)
    seeded = []
    for (name, weights) in extra_directions:
        grid.add(weights, "inner_selected:" + name)
        seeded.append(name)
    initial_n = len(grid.weights)
    scores = _evaluate(X, y, r, grid.array(), folds, n_jobs)
    for stage in range(BUDGETS[budget]["refine_rounds"]):
        old_n = len(grid.weights)
        _refine(grid, scores, budget, stage, split_weights)
        if len(grid.weights) > old_n:
            more = _evaluate(X, y, r, grid.array()[old_n:], folds, n_jobs)
            scores = np.vstack([scores, more])
    W = grid.array()
    (means, sd) = weighted_objectives(scores, split_weights)
    if not np.isfinite(scores).all():
        raise ValueError("A candidate failed an inner fold; no partial-fold average is allowed.")
    best = int(np.argmax(means))
    threshold = float(means[best])
    anchor_ids = [i for (i, s) in enumerate(grid.sources) if s.startswith("anchor:")]
    best_anchor = float(means[anchor_ids].max())
    if selection == "one-se":
        threshold = max(threshold - float(sd[best]) / math.sqrt(len(folds)), best_anchor)
    eligible = np.flatnonzero(means >= threshold - 1e-12)
    selected = min(eligible, key=lambda i: (int(np.count_nonzero(W[i])), -float(means[i]), int(i)))
    if means[selected] < best_anchor - 1e-12:
        raise AssertionError("Internal selection lost an explicitly included anchor.")
    table = pd.DataFrame(
        {
            "candidate_id": np.arange(len(W)),
            "source": grid.sources,
            "internal_objective_mean": means,
            "internal_objective_sd": sd,
            "n_nonzero_weights": np.count_nonzero(W, axis=1),
            "selected": np.arange(len(W)) == selected,
        }
    )
    for (j, name) in enumerate(features):
        table["weight_" + name] = W[:, j]
    for j in range(scores.shape[1]):
        table[f"split{j}_test_score"] = scores[:, j]
    support = []
    for (j, (_, hold)) in enumerate(folds):
        dd = d.iloc[hold]
        counts = dd.groupby("recipient").label.nunique()
        support.append(
            {"split": j, "n_rows": len(dd), "n_comparable_recipients": int((counts == 2).sum())}
        )
    anchors = {grid.sources[i]: float(means[i]) for i in anchor_ids}
    audit_ids = [selected] + anchor_ids
    full_auc = macro_auc_columns(y, linear_scores(X, W[audit_ids]), r)
    if not np.allclose(full_auc, means[audit_ids], atol=1e-12, rtol=0):
        raise AssertionError(
            "Internal direction objective differs from full-training recipient AUC."
        )
    if full_auc[0] < np.max(full_auc[1:]) - 1e-12:
        raise AssertionError(
            "Selected direction lost a fixed anchor on complete training recipients."
        )
    meta = {
        "search_version": SEARCH_VERSION,
        "backend": "explicit_signed_direction_search",
        "objective": "macro_auc",
        "aggregation": protocol["aggregation"],
        "selection_protocol": PROTOCOL,
        "recipient_coverage": protocol,
        "selected_full_training_auc": float(full_auc[0]),
        "best_anchor_full_training_auc": float(np.max(full_auc[1:])),
        "full_training_minus_inner_auc": float(full_auc[0] - means[selected]),
        "full_training_anchor_guard_passed": True,
        "weight_coordinates": "original input similarity scale",
        "normalisation": "max_abs_raw_weight_1",
        "intercept": 0.0,
        "intercept_reason": "constant offsets do not affect ranking",
        "score_link": "identity",
        "calibrated_probability": False,
        "features": list(features),
        "weights": W[selected].tolist(),
        "candidate_id": int(selected),
        "candidate_source": grid.sources[selected],
        "budget": budget,
        "grid": BUDGETS[budget],
        "initial_candidates": initial_n,
        "total_candidates": len(W),
        "same_inner_cv_pair_seeds": seeded,
        "selection_rule": selection,
        "tie_rule": "fewer nonzero weights, higher inner score, candidate ID",
        "selected_inner_mean": float(means[selected]),
        "selected_inner_sd": float(sd[selected]),
        "best_searched_inner_mean": float(means[best]),
        "best_anchor_inner_mean": best_anchor,
        "anchor_inner_scores": anchors,
        "selected_minus_best_anchor": float(means[selected] - best_anchor),
        "internal_anchor_guard_passed": True,
        "inner_support": support_table.to_dict("records"),
        "signs": "unrestricted; both signs retained",
        "label_scope": "supplied outer-training rows only",
        "refinement_scope": "same inner CV only; never outer-test rows or labels",
        "scope": "finite grid plus inner-only refinement, not a proof of the global linear optimum",
        "heldout_superiority_guaranteed": False,
    }
    return (W[selected].copy(), table, meta)
