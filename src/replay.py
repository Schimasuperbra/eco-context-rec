"""Recalculate the numerical evidence and check it against the release tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
from estimators import bins, logistic, matched_auc
from global_status_effects import analyse, read_source
from performance import recovery_summary, regional_summary, summarise
from runtime import output, reference, write_json
from scipy.stats import gaussian_kde
from threadpoolctl import threadpool_limits


def table(name):
    return pd.read_csv(reference(name), float_precision="round_trip")


class Comparisons:
    """Compare every column and row, keeping diagnostics separate from the source."""

    def __init__(self, path):
        self.path = path
        self.checks = []

    def export(self, frame, name, keys=None, rtol=2e-8, atol=2e-10):
        expected = table(name)
        if set(frame.columns) != set(expected.columns):
            raise AssertionError((name, frame.columns, expected.columns))
        frame = frame[expected.columns]
        if keys:
            frame = frame.sort_values(keys, kind="stable")
            expected = expected.sort_values(keys, kind="stable")
        frame = frame.reset_index(drop=True)
        expected = expected.reset_index(drop=True)
        pd.testing.assert_frame_equal(
            frame, expected, check_dtype=False, check_exact=False, rtol=rtol, atol=atol, obj=name
        )
        frame.to_csv(self.path / name, index=False)
        self.checks.append({"file": name, "rows": len(frame), "columns": len(frame.columns)})
        print("Matched", name, len(frame), flush=True)

    def done(self):
        write_json(self.path / "checks.json", {"tables": self.checks, "count": len(self.checks)})


def country_tables(check, metrics, positions):
    """Average repetitions inside countries and apply the original common bootstrap."""
    if len(metrics) != 83 * 3 * 11:
        raise ValueError(
            "Expected 9 invasion and 2 naturalisation comparisons per country and repeat."
        )
    summary, contrasts = summarise(metrics)
    for target, number in (("invasion", 6), ("naturalisation", 7)):
        check.export(
            summary[summary.target == target],
            f"Supplementary_Table_{number}_{target}_screening.csv",
            ["method", "metric"],
        )
    check.export(contrasts, "Supplementary_Table_8_paired_contrasts.csv", ["reference", "metric"])
    curves = []
    selected = {
        "invasion": ["invasion_neural", "naturalisation_transfer", "fr_nonlinear"],
        "naturalisation": ["embedding", "local_fit"],
    }
    for target, methods in selected.items():
        subset = positions[(positions.target == target) & positions.method.isin(methods)]
        curves.append(recovery_summary(subset).assign(target=target))
    check.export(
        pd.concat(curves), "Supplementary_Figure_5_retrieval_curves.csv", ["target", "method", "k"]
    )


def benchmark(check):
    support = []
    for family, name in (
        ("environment", "Supplementary_Table_3_environmental_comparison.csv"),
        ("full", "Supplementary_Table_4_naturalisation_validation.csv"),
    ):
        metrics = table(family + "_metrics.csv")
        keys = [
            "tier",
            "recipient",
            "country",
            "split",
            "n_candidates",
            "n_positive",
            "original_test_positives",
            "test_positives_outside_shared_pool",
        ]
        frame = metrics[keys].drop_duplicates()
        if frame.duplicated(keys[:4]).any():
            raise ValueError("Methods have inconsistent candidate or test pools.")
        support.append(frame.assign(analysis=family))
        check.export(regional_summary(metrics), name, ["tier", "split", "method", "metric"])
    countries = table("country_metrics.csv")
    support.append(
        countries.loc[
            countries.target.eq("invasion"), ["recipient", "country", "n_candidates", "n_positive"]
        ]
        .drop_duplicates()
        .assign(analysis="country_invasion")
    )
    check.export(
        pd.concat(support),
        "Supplementary_Table_1_candidate_support.csv",
        ["analysis", "tier", "recipient", "split"],
    )
    country_tables(check, countries, table("positive_positions.csv.gz"))


def catalogue(check, replicates=5000, seed=20261111):
    path = reference("all_candidates_FR.csv")
    full = read_source(path)
    groups = ["Neither register", "Other naturalised", "Invasive"]
    counts = []
    densities = []
    for field in ("F", "R"):
        grid = np.linspace(full[field].min(), full[field].max(), 650)
        for group in ["All candidates", *groups, "All GloNAF naturalised"]:
            if group == "All candidates":
                values = full[field].to_numpy()
            elif group == "All GloNAF naturalised":
                values = full.loc[full.glonaf_naturalised_anywhere, field].to_numpy()
            else:
                values = full.loc[full.figure_group.eq(group), field].to_numpy()
                density = gaussian_kde(values, bw_method="scott")(grid)
                density[(grid < values.min()) | (grid > values.max())] = 0
                densities.append(
                    pd.DataFrame(dict(indicator=field, group=group, value=grid, density=density))
                )
            lo, q1, median, q3, hi = np.quantile(values, [0, 0.25, 0.5, 0.75, 1])
            counts.append(
                dict(
                    indicator=field,
                    group=group,
                    n=len(values),
                    minimum=lo,
                    q25=q1,
                    median=median,
                    q75=q3,
                    maximum=hi,
                    mean=values.mean(),
                )
            )
    check.export(pd.DataFrame(counts), "FR_group_summaries.csv")
    check.export(pd.concat(densities), "full_candidate_density_curves.csv", atol=2e-9)
    analyse(path, check.path, replicates, seed)
    if (replicates, seed) == (5000, 20261111):
        for name in (
            "Table_S5d_global_status_effects.csv",
            "Table_S5e_top_decile_enrichment.csv",
            "global_status_enrichment_cutoffs.csv",
        ):
            check.export(pd.read_csv(check.path / name, float_precision="round_trip"), name)


def invasion(check):
    global_scores = table("invasion_global_scores.csv")
    local_scores = table("invasion_local_scores.csv")
    if len(global_scores) != 11899 or len(local_scores) != 1396:
        raise ValueError("Invasion cohort size mismatch.")
    global_scores = global_scores.rename(columns={"F": "fit", "R": "analogue"})
    local_scores = local_scores.rename(columns={"F": "fit", "R": "analogue"})
    definitions = {"fit": "F", "analogue": "R"}
    alternative = {
        name: name
        for name in (
            "plot_mean_similarity",
            "plot_mean_nearest",
            "mean_vector_similarity",
            "pooled_nearest",
        )
    }
    for frame, fields, prefix in (
        (global_scores, definitions, "invasion_"),
        (table("scores.csv"), alternative, ""),
    ):
        summary = []
        for field, indicator in fields.items():
            curve, row = logistic(
                frame, field, "invasive", np.linspace(frame[field].min(), frame[field].max(), 200)
            )
            row["indicator"] = indicator
            summary.append(row)
            check.export(curve, prefix + field + "_curve.csv", rtol=5e-7, atol=2e-8)
            check.export(bins(frame, field, "invasive", 15), prefix + field + "_bins.csv")
        check.export(
            pd.DataFrame(summary),
            "Supplementary_Table_5a_invasion_associations.csv" if prefix else "associations.csv",
            rtol=5e-7,
            atol=2e-8,
        )
    for axis in definitions:
        check.export(bins(local_scores, axis, "y", 5), f"invasion_country_{axis}_bins.csv")
    check.export(
        matched_auc(local_scores, list(definitions), 2000, 0),
        "Supplementary_Table_5b_invasion_AUC.csv",
    )


def application(check):
    pairs = table("method_agreement_per_region.csv")
    pairs = pairs[pairs.corpus.eq("all_known")]
    sources = table("source_agreement_per_region.csv")
    lists = table("regional_top10_reference_lists.csv")
    if len(pairs) != 957 or sources.unit.nunique() != 478 or len(lists) != 19140:
        raise ValueError("Regional application support mismatch.")
    summary = pd.DataFrame(
        [
            dict(
                n_regions=len(pairs),
                mean_top10_shared=pairs.top10_shared.mean(),
                mean_top10_jaccard=pairs.top10_jaccard.mean(),
                median_rank_spearman=pairs.rank_spearman.median(),
            )
        ]
    )
    source = (
        sources.groupby("method")
        .agg(
            n_regions=("unit", "nunique"),
            mean_top10_shared=("top10_shared", "mean"),
            mean_top10_jaccard=("top10_jaccard", "mean"),
            median_rank_spearman=("rank_spearman", "median"),
        )
        .reset_index()
    )
    check.export(summary, "method_agreement_summary.csv")
    check.export(source, "source_agreement_summary.csv")
    groups = np.where(
        lists.gisd_invasive_anywhere,
        "GISD invasive",
        np.where(lists.glonaf_naturalised_anywhere, "Other GloNAF naturalised", "Neither register"),
    )
    if not np.array_equal(groups, lists.register_group):
        raise ValueError("Incorrect register precedence in a top-ten entry.")
    counts = lists.groupby(["method", "register_group"]).size().rename("n_positions").reset_index()
    counts["percent"] = (
        100 * counts.n_positions / counts.groupby("method").n_positions.transform("sum")
    )
    check.export(counts, "register_composition.csv")
    wide = lists.groupby(["unit", "method"]).species.agg(set).unstack()
    matches = np.array([len(row.invasion & row.naturalisation) for row in wide.itertuples()])
    np.testing.assert_array_equal(matches, pairs.set_index("unit").loc[wide.index, "top10_shared"])


def run():
    check = Comparisons(output("tables"))
    with threadpool_limits(limits=1):
        benchmark(check)
        application(check)
        invasion(check)
        catalogue(check)
    check.done()
