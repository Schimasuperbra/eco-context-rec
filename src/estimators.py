"""
Logistic likelihoods, country-block uncertainty and tie-aware comparisons.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata, t


def bins(frame, axis, outcome, n_bins):
    d = frame[[axis, outcome]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    if d.empty:
        return pd.DataFrame(
            columns=["axis", "bin", "x", "percentile", "n", "n_positive", "p", "lo", "hi"]
        )
    if d[axis].nunique() == 1:
        group = pd.Series(0, index=d.index)
    else:
        group = pd.qcut(d[axis], min(n_bins, len(d)), labels=False, duplicates="drop")
    percentiles = 100 * d[axis].rank(method="average", pct=True)
    rows = []
    for g in sorted(group.dropna().unique()):
        keep = group.eq(g)
        v = d[keep]
        n = len(v)
        k = int(v[outcome].sum())
        p = k / n
        z = 1.959963984540054
        den = 1 + z * z / n
        middle = (p + z * z / (2 * n)) / den
        half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        rows.append(
            dict(
                axis=axis,
                bin=int(g),
                x=float(v[axis].median()),
                percentile=float(percentiles[keep].mean()),
                n=n,
                n_positive=k,
                p=p,
                lo=max(0, middle - half),
                hi=min(1, middle + half),
            )
        )
    return pd.DataFrame(rows)


def logistic(frame, axis, outcome, grid):
    """Individual binary-outcome logistic MLE and pointwise Wald mean interval.

    The display curve is never fitted to binned proportions. Degenerate or
    separated data produce an explicit status, not a fabricated fitted curve.
    """
    d = frame[[axis, outcome]].replace([np.inf, -np.inf], np.nan).dropna()
    (x, y) = (d[axis].to_numpy(float), d[outcome].to_numpy(float))
    summary = dict(axis=axis, n=len(d), n_positive=int(y.sum()), fit_status="unavailable")
    if len(np.unique(y)) < 2 or len(d) < 3 or np.std(x) < 1e-12:
        summary["fit_status"] = "no_response_or_predictor_variation"
        return (pd.DataFrame(), summary)
    (mean, sd) = (x.mean(), x.std(ddof=0))
    X = np.column_stack([np.ones(len(x)), (x - mean) / sd])

    def fun(beta):
        eta = X @ beta
        return np.logaddexp(0, eta).sum() - y @ eta

    def jac(beta):
        return X.T @ (expit(X @ beta) - y)

    p = np.clip(y.mean(), 1e-08, 1 - 1e-08)
    opt = minimize(
        fun,
        [np.log(p / (1 - p)), 0],
        jac=jac,
        method="BFGS",
        options={"maxiter": 500, "gtol": 1e-06},
    )
    fitted = expit(X @ opt.x)
    H = X.T @ (X * (fitted * (1 - fitted))[:, None])
    if (
        not opt.success
        and np.max(np.abs(jac(opt.x))) > 0.0001
        or np.linalg.cond(H) > 1000000000000.0
        or np.max(np.abs(opt.x)) > 30
    ):
        summary["fit_status"] = "nonconvergence_or_separation"
        return (pd.DataFrame(), summary)
    cov = np.linalg.inv(H)
    Xg = np.column_stack([np.ones(len(grid)), (np.asarray(grid) - mean) / sd])
    eta = Xg @ opt.x
    se = np.sqrt(np.maximum(0, np.einsum("ij,jk,ik->i", Xg, cov, Xg)))
    curve = pd.DataFrame(
        {"x": grid, "p": expit(eta), "lo": expit(eta - 1.96 * se), "hi": expit(eta + 1.96 * se)}
    )
    (b, bse) = (float(opt.x[1]), float(np.sqrt(cov[1, 1])))
    summary.update(
        fit_status="ok",
        log_odds_per_sd=b,
        or_per_sd=np.exp(b),
        or_lo=np.exp(b - 1.96 * bse),
        or_hi=np.exp(b + 1.96 * bse),
        x_mean=float(mean),
        x_sd=float(sd),
        method="individual-outcome unpenalised logistic maximum likelihood",
    )
    return (curve, summary)


def auc(y, score):
    (y, score) = (np.asarray(y, int), np.asarray(score, float))
    ok = np.isfinite(score)
    (y, score) = (y[ok], score[ok])
    (pos, neg) = (int(y.sum()), int((y == 0).sum()))
    if pos == 0 or neg == 0:
        return np.nan
    return float((rankdata(score)[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def fit_logistic(x, y, country, grid):
    """Same unpenalized individual-outcome logistic likelihood as Figure 2.

    Solve the two-parameter score equations directly. Account for countries
    with a cluster sandwich covariance (CR1); no bin-level curve fitting.
    """
    n = len(x)
    mean = float(x.mean())
    sd = float(x.std())
    z = (x - mean) / sd
    beta = np.array([np.log(y.mean() / (1 - y.mean())), 0.0])
    for iteration in range(100):
        eta = beta[0] + beta[1] * z
        p = expit(eta)
        w = p * (1 - p)
        resid = y - p
        score = np.array([resid.sum(), z @ resid])
        hessian = np.array([[w.sum(), w @ z], [w @ z, (w * z) @ z]])
        if np.max(np.abs(score)) / n < 1e-12:
            break
        step = np.linalg.solve(hessian, score)
        old_loss = float((np.logaddexp(0, eta) - y * eta).sum())
        scale = 1.0
        while scale > 2**-20:
            candidate = beta + scale * step
            ee = candidate[0] + candidate[1] * z
            if float((np.logaddexp(0, ee) - y * ee).sum()) <= old_loss + 1e-8:
                break
            scale *= 0.5
        if scale <= 2**-20:
            raise RuntimeError("Descriptive logistic line search failed")
        beta = candidate
    else:
        raise RuntimeError("Descriptive logistic did not converge")
    p = expit(beta[0] + beta[1] * z)
    w = p * (1 - p)
    resid = y - p
    score = np.array([resid.sum(), z @ resid])
    assert np.max(np.abs(score)) / n < 1e-10
    hessian = np.array([[w.sum(), w @ z], [w @ z, (w * z) @ z]])
    bread = np.linalg.inv(hessian)
    groups = int(country.max()) + 1
    scores = np.column_stack(
        [
            np.bincount(country, weights=resid, minlength=groups),
            np.bincount(country, weights=resid * z, minlength=groups),
        ]
    )
    covariance = bread @ (scores.T @ scores) @ bread * (groups / (groups - 1)) * ((n - 1) / (n - 2))
    design = np.column_stack([np.ones(len(grid)), (grid - mean) / sd])
    eta = design @ beta
    se = np.sqrt(np.maximum(0, np.einsum("ij,jk,ik->i", design, covariance, design)))
    critical = float(t.ppf(0.975, groups - 1))
    curve = pd.DataFrame(
        dict(x=grid, p=expit(eta), lo=expit(eta - critical * se), hi=expit(eta + critical * se))
    )
    slope_se = float(np.sqrt(covariance[1, 1]))
    stats = dict(
        n=n,
        n_positive=int(y.sum()),
        n_countries=groups,
        fit_status="ok",
        x_mean=mean,
        x_sd=sd,
        intercept_standardized=float(beta[0]),
        log_odds_per_sd=float(beta[1]),
        or_per_sd=float(np.exp(beta[1])),
        or_lo=float(np.exp(beta[1] - critical * slope_se)),
        or_hi=float(np.exp(beta[1] + critical * slope_se)),
        iterations=iteration + 1,
        score_max_abs=float(np.max(np.abs(score))),
        fit="unpenalized species-country binary-outcome logistic MLE",
        interval="country-cluster CR1 sandwich; t with 82 degrees of freedom",
        interpretation="record association, not a calibrated probability of establishment",
    )
    return curve, stats


def make_bins(x, y, country, bootstrap):
    groups, edges = pd.qcut(x, 15, labels=False, retbins=True, duplicates="drop")
    assert np.isfinite(groups).all()
    groups = np.asarray(groups, int)
    nb = len(edges) - 1
    nc = bootstrap.shape[1]
    counts = np.bincount(country * nb + groups, minlength=nc * nb).reshape(nc, nb)
    positives = np.bincount(country * nb + groups, weights=y, minlength=nc * nb).reshape(nc, nb)
    draws = (bootstrap @ positives) / np.maximum(bootstrap @ counts, 1)
    bounds = np.quantile(draws, [0.025, 0.975], axis=0)
    rows = []
    for k in range(nb):
        chosen = groups == k
        n = int(counts[:, k].sum())
        positive = int(positives[:, k].sum())
        rows.append(
            dict(
                bin=k,
                x=float(np.median(x[chosen])),
                lower_edge=float(edges[k]),
                upper_edge=float(edges[k + 1]),
                n=n,
                n_positive=positive,
                p=positive / n,
                lo=float(bounds[0, k]),
                hi=float(bounds[1, k]),
                n_countries=int((counts[:, k] > 0).sum()),
            )
        )
    return pd.DataFrame(rows)


def box_stats(values, label):
    q1, med, q3 = np.quantile(values, [0.25, 0.5, 0.75])
    iqr = q3 - q1
    inside = values[(values >= q1 - 1.5 * iqr) & (values <= q3 + 1.5 * iqr)]
    return dict(
        label=label,
        q1=float(q1),
        med=float(med),
        q3=float(q3),
        whislo=float(inside.min()),
        whishi=float(inside.max()),
        fliers=[],
    )


def country_u_matrix(score, label, country, n_countries):
    """U[a,b] is positive-in-a wins against unlabelled-in-b, with half ties."""
    positive = label == 1
    positive_score = score[positive]
    positive_country = country[positive]
    matrix = np.zeros((n_countries, n_countries), dtype=np.float64)
    for b in range(n_countries):
        negative_score = np.sort(score[(country == b) & ~positive])
        left = np.searchsorted(negative_score, positive_score, side="left")
        right = np.searchsorted(negative_score, positive_score, side="right")
        matrix[:, b] = np.bincount(
            positive_country, weights=(left + right) * 0.5, minlength=n_countries
        )
    return matrix


def bootstrap_auc(matrix, positive_counts, negative_counts, weights):
    denominator = (weights @ positive_counts) * (weights @ negative_counts)
    assert (denominator > 0).all()
    return np.einsum("bi,ij,bj->b", weights, matrix, weights) / denominator


def verify_exact_bootstrap():
    # Ties, unequal country sizes and repeated countries are all intentional.
    score = np.array([0.2, 0.2, 0.8, 0.5, 0.1, 0.5, 0.3, 0.9, 0.9, 0.2, 0.4, 0.4])
    label = np.array([1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1])
    country = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2])
    draws = np.random.default_rng(0).integers(0, 3, (60, 3))
    weights = np.array([np.bincount(x, minlength=3) for x in draws], float)
    positive = np.bincount(country, weights=label, minlength=3)
    negative = np.bincount(country, weights=1 - label, minlength=3)
    fast = bootstrap_auc(country_u_matrix(score, label, country, 3), positive, negative, weights)
    naive = []
    for draw in draws:
        index = np.concatenate([np.flatnonzero(country == j) for j in draw])
        naive.append(auc(label[index], score[index]))
    np.testing.assert_allclose(fast, naive, rtol=0, atol=1e-14)
    return dict(
        draws=60,
        ties_included=True,
        duplicate_countries_included=True,
        maximum_absolute_difference=float(np.max(np.abs(fast - naive))),
    )


def matched_auc(frame, axes, bootstrap=2000, seed=0):
    """Same pooled assessed-pair AUC as the previous analysis; resample countries."""
    data = frame.reset_index(drop=True)
    groups = [np.asarray(v) for v in data.groupby("country").indices.values()]
    if not groups:
        raise ValueError("The matched regional cohort has no country labels.")
    rng = np.random.default_rng(seed)
    scores = {axis: [] for axis in axes}
    for _ in range(bootstrap):
        selected = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        y = data.y.to_numpy()[selected]
        if len(np.unique(y)) < 2:
            continue
        for axis in axes:
            scores[axis].append(auc(y, data[axis].to_numpy()[selected]))
    res = []
    for axis in axes:
        boots = np.asarray(scores[axis], float)
        (lo, hi) = np.quantile(boots, [0.025, 0.975]) if len(boots) >= 20 else (np.nan, np.nan)
        res.append(
            dict(
                axis=axis,
                auc=auc(data.y, data[axis]),
                lo=lo,
                hi=hi,
                n_countries=len(groups),
                n_pairs=len(data),
                n_valid_bootstraps=len(boots),
                estimand="pooled assessed-pair AUC on the same records as the preceding local analysis",
                interval="country-cluster percentile bootstrap 95%",
            )
        )
    return pd.DataFrame(res)
