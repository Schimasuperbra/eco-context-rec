"""Country-weighted performance and paired contrasts on matched pools."""
import numpy as np
import pandas as pd


def recovery_summary(positions):
    positions = positions.copy()
    positions["country"] = positions.recipient.str.split(".").str[0]
    if "repeat" not in positions:
        positions["repeat"] = 0
    result = []
    for k in [1, 3, 5, 10, 25, 50, 100, 250, 500, 1000, 5000, 10000]:
        positions["recall"] = np.clip((k - positions.above) / positions.ties, 0, 1)
        positions["random"] = np.minimum(k / positions.n_candidates, 1)
        q = (
            positions.groupby(["country", "recipient", "repeat", "method"])[["recall", "random"]]
            .mean()
            .reset_index()
        )
        q = q.groupby(["country", "recipient", "method"])[["recall", "random"]].mean().reset_index()
        q = q.groupby(["country", "method"])[["recall", "random"]].mean().reset_index()
        for (method, d) in q.groupby("method"):
            v = d.recall.to_numpy()
            rng = np.random.default_rng(0)
            boot = v[rng.integers(len(v), size=(2000, len(v)))].mean(axis=1)
            (lo, hi) = np.quantile(boot, [0.025, 0.975])
            result.append(
                dict(
                    method=method,
                    k=k,
                    mean=v.mean(),
                    ci_low=lo,
                    ci_high=hi,
                    random=d.random.mean(),
                    n_countries=len(v),
                )
            )
    return pd.DataFrame(result)


def summarise(frame):
    fields = ["auc_explicit", "pu_auc", "recall_at_10", "recall_at_50", "recall_at_100"]
    mean = frame.groupby(["recipient", "target", "method", "condition"], as_index=False)[
        fields
    ].mean()
    summary = []
    contrasts = []
    for ((target, condition), group) in mean.groupby(["target", "condition"], sort=True):
        for metric in fields:
            matrix = group.pivot(index="recipient", columns="method", values=metric).dropna()
            if matrix.empty:
                continue
            a = matrix.to_numpy()
            rng = np.random.default_rng(0)
            boot = a[rng.integers(len(a), size=(2000, len(a)))].mean(1)
            for (j, m) in enumerate(matrix.columns):
                (lo, hi) = np.quantile(boot[:, j], [0.025, 0.975])
                summary.append(
                    dict(
                        target=target,
                        condition=condition,
                        method=m,
                        metric=metric,
                        mean=float(a[:, j].mean()),
                        ci_low=float(lo),
                        ci_high=float(hi),
                        n_countries=len(a),
                        bootstrap_draws=2000,
                    )
                )
            if target == "invasion" and condition == "focal_excluded":
                for ref in [
                    "fr_linear",
                    "fr_nonlinear",
                    "naturalisation_transfer",
                    "local_fit",
                    "negative_resident",
                    "subtract",
                ]:
                    if ref not in matrix or "invasion_neural" not in matrix:
                        continue
                    i = matrix.columns.get_loc("invasion_neural")
                    j = matrix.columns.get_loc(ref)
                    delta = boot[:, i] - boot[:, j]
                    (lo, hi) = np.quantile(delta, [0.025, 0.975])
                    contrasts.append(
                        dict(
                            method="invasion_neural",
                            reference=ref,
                            metric=metric,
                            difference=float((a[:, i] - a[:, j]).mean()),
                            ci_low=float(lo),
                            ci_high=float(hi),
                            n_countries=len(a),
                        )
                    )
    return (pd.DataFrame(summary), pd.DataFrame(contrasts))


def regional_summary(d):
    summary = []
    fields = ["pu_auc", "recall_at_10", "recall_at_50", "recall_at_100"]
    for (keys, g) in d.groupby(["tier", "split", "method", "condition"], sort=True):
        values = g.groupby("country")[fields].mean().dropna()
        a = values.to_numpy()
        rng = np.random.default_rng(0)
        draws = a[rng.integers(len(a), size=(2000, len(a)))].mean(axis=1)
        for (i, field) in enumerate(fields):
            (lo, hi) = np.quantile(draws[:, i], [0.025, 0.975])
            summary.append(
                dict(
                    tier=keys[0],
                    split=keys[1],
                    method=keys[2],
                    condition=keys[3],
                    metric=field,
                    mean=float(a[:, i].mean()),
                    ci_low=float(lo),
                    ci_high=float(hi),
                    n_countries=len(a),
                    n_recipients=g.recipient.nunique(),
                )
            )
    return pd.DataFrame(summary)
