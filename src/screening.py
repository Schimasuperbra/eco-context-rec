"""Reproduce the 83-country screening analysis from the frozen scores.

Each file stores F and R once, with focal-excluded neural outputs for three
outer repetitions. Fitted indicator controls are evaluated from portable
parameters. Unassessed candidates stay in retrieval and are omitted from
the two-class AUC.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from controls import score_control
from estimators import auc
from replay import Comparisons, country_tables, table
from runtime import DATA, output, read_json
from threadpoolctl import threadpool_limits


def retrieval(positive, scores, ks=(10, 50, 100)):
    """Expected recovery and NDCG under uniform permutations of tied scores."""
    positive = np.asarray(positive, bool)
    scores = np.asarray(scores, float)
    if len(positive) != len(scores) or not positive.any() or not np.isfinite(scores).all():
        raise ValueError("Invalid labels or scores")
    ordered = np.sort(scores)
    p = scores[positive]
    left = np.searchsorted(ordered, p, side="left")
    right = np.searchsorted(ordered, p, side="right")
    above = len(scores) - right
    ties = right - left
    return retrieval_from_ranks(len(scores), above, ties, ks), above, ties


def retrieval_from_ranks(n, above, ties, ks=(10, 50, 100)):
    """Each positive carries the count strictly above and its entire tie size."""
    above = np.asarray(above, np.int64)
    ties = np.asarray(ties, np.int64)
    if (
        not len(above)
        or len(ties) != len(above)
        or np.any((above < 0) | (ties < 1) | (above + ties > n))
    ):
        raise ValueError("Invalid positive rank intervals")
    left = n - above - ties
    hits = len(above)
    unlabelled = n - hits
    wins = (left + 0.5 * (ties + 1)).sum() - hits * (hits + 1) / 2
    result = dict(
        n_candidates=n, n_positive=hits, pu_auc=wins / (hits * unlabelled) if unlabelled else np.nan
    )
    discount = np.r_[0, np.cumsum(1 / np.log2(np.arange(2, max(ks) + 2)))]
    for cutoff in ks:
        k = min(cutoff, n)
        recovered = np.clip((k - above) / ties, 0, 1).sum()
        result[f"recall_at_{cutoff}"] = recovered / hits
        result[f"precision_at_{cutoff}"] = recovered / k
        dcg = (discount[np.minimum(above + ties, k)] - discount[np.minimum(above, k)]) / ties
        result[f"ndcg_at_{cutoff}"] = dcg.sum() / discount[min(k, hits)]
    return result


def evaluate(country, frame, folds):
    explicit = frame.explicit_label.to_numpy()
    assessed = explicit >= 0
    known = frame.naturalisation_label.to_numpy(dtype=bool)
    ids = frame.species_index.to_numpy()
    F = frame.F.to_numpy(float)
    R = frame.R.to_numpy(float)
    rows = []
    positions = []

    def record(target, method, scores):
        truth = explicit == 1 if target == "invasion" else known
        result, above, ties = retrieval(truth, scores)
        result["auc_explicit"] = np.nan
        if target == "invasion":
            result["auc_explicit"] = auc(explicit[assessed], scores[assessed])
            result["pu_auc"] = np.nan
        info = dict(
            recipient=country, repeat=int(rep), outer_fold=int(fold), target=target, method=method
        )
        rows.append(dict(**info, country=country, condition="focal_excluded", **result))
        positions.append(
            pd.DataFrame(
                dict(
                    above=above, ties=ties, species_index=ids[truth], n_candidates=len(ids), **info
                )
            )
        )

    for rep, fold in folds[["repeat", "outer_fold"]].itertuples(index=False, name=None):
        params = read_json(DATA / f"models/country/repeat{rep}_fold{fold}/controls.json")
        for method, scores in (("local_fit", F), ("negative_resident", -R), ("subtract", F - R)):
            record("invasion", method, scores)
        for method, control in params.items():
            record("invasion", method, score_control(frame, control))
        record("naturalisation", "local_fit", F)
        for method in ("invasion_neural", "naturalisation_transfer"):
            scores = frame[f"{method}_{rep}"].to_numpy()
            record("invasion", method, scores)
            if method == "naturalisation_transfer":
                record("naturalisation", "embedding", scores)
    return pd.DataFrame(rows), pd.concat(positions, ignore_index=True)


def run():
    check = Comparisons(output("screening"))
    folds = pd.read_csv(DATA / "country/folds.csv")
    if len(folds) != 249 or folds.duplicated(["country", "repeat"]).any():
        raise ValueError("Incomplete country folds.")
    metrics = []
    ranks = []
    with threadpool_limits(limits=1):
        for i, (code, split) in enumerate(folds.groupby("country"), 1):
            frame = pd.read_parquet(DATA / "country/scores" / f"{code}.parquet")
            rows, positions = evaluate(code, frame, split)
            metrics.append(rows)
            ranks.append(positions)
            if i % 10 == 0 or i == 83:
                print(f"Evaluated {i}/83 countries", flush=True)
    data = pd.concat(metrics, ignore_index=True)
    positive = pd.concat(ranks, ignore_index=True)
    keys = ["recipient", "repeat", "outer_fold", "target", "method"]
    check.export(data, "country_metrics.csv", keys)
    # Check all positive tie intervals, including ranks beyond the plotted range.
    expected = table("positive_positions.csv.gz")
    order = keys + ["species_index"]
    pd.testing.assert_frame_equal(
        positive[expected.columns].sort_values(order).reset_index(drop=True),
        expected.sort_values(order).reset_index(drop=True),
        check_dtype=False,
        check_exact=True,
    )
    positive.to_csv(check.path / "positive_positions.csv.gz", index=False)
    country_tables(check, data, positive)
    check.done()
    print(f"Verified the exact tie intervals for {len(positive):,} positive ranks.")
