"""Naturalisation associations for Figs. 2a–d and 3a,b.

Use one record per candidate and country. The same F and R recur across
model repetitions, so no repetition-specific prediction enters this analysis.
"""
import numpy as np
import pandas as pd
from estimators import (
    auc,
    bins,
    bootstrap_auc,
    box_stats,
    country_u_matrix,
    fit_logistic,
    make_bins,
    verify_exact_bootstrap,
)
from replay import Comparisons
from runtime import DATA, output
from threadpoolctl import threadpool_limits


def load():
    paths = sorted((DATA / "country/scores").glob("*.parquet"))
    if len(paths) != 83:
        raise ValueError(f"Expected 83 countries, found {len(paths)}")
    fields = ["species_index", "F", "R", "naturalisation_label"]
    records = []
    metrics = []
    for j, path in enumerate(paths):
        frame = pd.read_parquet(path, columns=fields)
        if not frame.species_index.is_unique or not np.isfinite(frame[["F", "R"]]).all().all():
            raise ValueError(f"Incomplete or duplicated scores for {path.stem}.")
        frame["country_index"] = np.uint16(j)
        for field in ("F", "R"):
            metrics.append(
                dict(
                    country=path.stem,
                    indicator=field,
                    n=len(frame),
                    n_positive=int(frame.naturalisation_label.sum()),
                    pu_auc=auc(frame.naturalisation_label, frame[field]),
                )
            )
        records.append(frame.drop(columns=["species_index"]))
    df = pd.concat(records, ignore_index=True)
    if len(df) != 8273654 or df.naturalisation_label.sum() != 46737:
        raise ValueError("Unexpected naturalisation candidate cohort.")
    return df, pd.DataFrame(metrics)


def run():
    check = Comparisons(output("naturalisation"))
    frame, metrics = load()
    check.export(
        metrics, "naturalisation_country_raw_indicator_PU_AUC.csv", ["country", "indicator"]
    )
    label = frame.naturalisation_label.to_numpy(dtype=np.float64)
    country = frame.country_index.to_numpy(dtype=np.int32)
    n = metrics.country.nunique()
    positive = np.bincount(country, weights=label, minlength=n)
    negative = np.bincount(country, weights=1 - label, minlength=n)
    # The original bin intervals used multinomial country multiplicities.
    # The pooled AUC intervals used ordered integer draws, with the same seed.
    counts = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=2000)
    draws = np.random.default_rng(0).integers(0, n, (2000, n))
    weights = np.array([np.bincount(x, minlength=n) for x in draws], dtype=float)
    verify_exact_bootstrap()
    models = []
    boxes = []
    performance = []
    aucs = {}
    with threadpool_limits(limits=1):
        for field in ("F", "R"):
            print(f"Fitting {field} to {len(frame):,} pairs", flush=True)
            x = frame[field].to_numpy(dtype=np.float64)
            grid = np.linspace(x.min(), x.max(), 200)
            curve, result = fit_logistic(x, label, country, grid)
            models.append(dict(**result, indicator=field))
            check.export(curve, f"naturalisation_{field}_curve.csv")
            check.export(make_bins(x, label, country, counts), f"naturalisation_{field}_bins.csv")
            for status in (0, 1):
                group = x[label == status]
                row = box_stats(group, str(status))
                keep = {key: row[key] for key in ("q1", "med", "q3", "whislo", "whishi")}
                boxes.append(
                    dict(indicator=field, recorded_naturalisation=status, n=len(group), **keep)
                )
                del group
            matrix = country_u_matrix(x, label, country, n)
            point = matrix.sum() / (positive.sum() * negative.sum())
            np.testing.assert_allclose(point, auc(label, x), rtol=0, atol=1e-12)
            boot = bootstrap_auc(matrix, positive, negative, weights)
            aucs[field] = boot
            lo, hi = np.quantile(boot, [0.025, 0.975])
            performance.append(
                dict(
                    indicator=field,
                    auc=point,
                    lo=lo,
                    hi=hi,
                    n=len(x),
                    n_positive=int(label.sum()),
                    n_countries=n,
                    draws=len(boot),
                    estimand="pooled positive-unlabelled raw-score AUC",
                    direction="raw; not inverted",
                )
            )
            q = bins(
                frame[[field, "naturalisation_label"]].astype({field: "float64"}),
                field,
                "naturalisation_label",
                5,
            )
            q["difference_percentage_points"] = 100 * (q.p - label.mean())
            check.export(q, f"naturalisation_{field}_quintiles.csv")
    check.export(pd.DataFrame(models), "naturalisation_associations.csv", atol=5e-8)
    check.export(pd.DataFrame(boxes), "naturalisation_boxplot_statistics.csv")
    check.export(pd.DataFrame(performance), "naturalisation_pooled_country_PU_AUC.csv")
    pd.DataFrame(aucs).to_csv(check.path / "naturalisation_country_bootstrap_AUC.csv", index=False)
    check.done()
