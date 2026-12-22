"""Evaluate the four fitted F/R controls from numerical parameters alone.

The direction score is uncalibrated. All nonlinear controls return the class-1
probability on the original estimator scale. Inputs here never contain missing values.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline
from scipy.special import expit


def spline_basis(x, spec):
    k = spec["degree"]
    t = np.asarray(spec["knots"])
    b = BSpline(t, spec["coefficients"], k, extrapolate=False)
    lo, hi = t[k], t[-k - 1]
    result = b(np.clip(x, lo, hi))
    # Linear extrapolation on both ends. The bias column was dropped at fit.
    for mask, endpoint in ((x < lo, lo), (x > hi, hi)):
        if mask.any():
            result[mask] = b(endpoint) + (x[mask, None] - endpoint) * b(endpoint, nu=1)
    return result[:, :-1]


def histogram_scores(x, params):
    # All rows within a joint threshold bin take identical paths. Evaluate each
    # occupied bin just once for one-dimensional and two-dimensional controls.
    borders = [set() for _ in range(x.shape[1])]
    for tree in params["trees"]:
        for node in tree:
            if not node["is_leaf"]:
                borders[node["feature_idx"]].add(node["num_threshold"])
    keys = np.zeros(len(x), dtype=np.int64)
    for i, cut in enumerate(borders):
        keys = keys * (len(cut) + 1) + np.searchsorted(sorted(cut), x[:, i], side="left")
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    data = x[first]
    values = np.full(len(data), params["intercept"], dtype=np.float64)
    for tree in params["trees"]:
        queue = [(0, np.arange(len(data)))]
        while queue:
            ix, rows = queue.pop()
            node = tree[ix]
            if node["is_leaf"]:
                values[rows] += node["value"]
            else:
                left = data[rows, node["feature_idx"]] <= node["num_threshold"]
                queue.append((node["right"], rows[~left]))
                queue.append((node["left"], rows[left]))
    return expit(values[inverse])


def score_control(frame, params):
    x = frame[params["inputs"]].to_numpy(dtype=np.float64, copy=True)
    if not np.isfinite(x).all():
        raise ValueError("Indicator model inputs must be finite.")
    family = params["family"]
    if family == "direction":
        score = np.zeros(len(x), dtype=np.float64)
        for j, weight in enumerate(params["weights"]):
            score += x[:, j] * weight
        return score
    if family == "hist":
        return histogram_scores(x, params)
    if family == "interaction":
        features = []
        for powers in params["powers"]:
            v = np.ones(len(x))
            for j, power in enumerate(powers):
                for _ in range(power):
                    v *= x[:, j]
            features.append(v)
        expanded = np.column_stack(features)
    elif family == "spline":
        expanded = np.column_stack(
            [spline_basis(x[:, j], spec) for j, spec in enumerate(params["splines"])]
        )
    else:
        raise ValueError(f"Unknown control family {family!r}.")
    scaled = (expanded - params["mean"]) / params["scale"]
    return expit(scaled @ np.asarray(params["coefficient"]) + params["intercept"])


def parameters(art):
    """Convert an in-memory refit to the portable numerical representation."""
    est = art["estimator"]
    k = art["family"]
    base = dict(
        family=k,
        inputs=[{"local_fit": "F", "nearest_resident_similarity": "R"}[n] for n in art["features"]],
    )
    model = est.named_steps["model"]
    if k == "direction":
        base.update(weights=model.coef_.ravel().tolist())
    elif k in ("spline", "interaction"):
        trans = est.named_steps["expand"]
        scaler = est.named_steps["scale"]
        base.update(
            mean=scaler.mean_.tolist(),
            scale=scaler.scale_.tolist(),
            coefficient=model.coef_[0].tolist(),
            intercept=float(model.intercept_[0]),
        )
        if k == "spline":
            assert trans.extrapolation == "linear" and not trans.include_bias
            base["splines"] = [
                dict(knots=b.t.tolist(), coefficients=b.c.tolist(), degree=int(b.k))
                for b in trans.bsplines_
            ]
        else:
            base["powers"] = trans.powers_.tolist()
    elif k == "hist":
        assert model.is_categorical_ is None or not model.is_categorical_.any()
        trees = []
        for group in model._predictors:
            assert len(group) == 1 and not group[0].nodes["is_categorical"].any()
            nodes = group[0].nodes
            trees.append(
                [
                    {
                        col: (
                            int(a[col])
                            if col in ("feature_idx", "left", "right", "is_leaf")
                            else float(a[col])
                        )
                        for col in [
                            "feature_idx",
                            "num_threshold",
                            "left",
                            "right",
                            "is_leaf",
                            "value",
                        ]
                    }
                    for a in nodes
                ]
            )
        base.update(intercept=float(model._baseline_prediction[0, 0]), trees=trees)
    else:
        raise ValueError(k)
    return base
