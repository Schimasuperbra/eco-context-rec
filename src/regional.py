"""Reproduce the regional results from scores and positive rank intervals."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from performance import regional_summary
from replay import Comparisons, table
from runtime import DATA, output, read_json
from screening import retrieval, retrieval_from_ranks


def calculate(family, tier, units=None):
    """Stream one recipient and partition per row group, without fitting a model."""
    root = DATA / "regional" / family
    matched = family == "environment"
    item = "scores.parquet" if matched else "positive_ranks.parquet"
    path = root / f"tier{tier}" / item
    parts = pq.ParquetFile(path)
    rows = []
    tests = {}
    for i in range(parts.num_row_groups):
        chunk = parts.read_row_group(i)
        code = chunk["recipient"][0].as_py()
        if units and code not in units:
            continue
        x = chunk.to_pandas()
        split = x.split.iat[0]
        if x.recipient.nunique() != 1 or x.split.nunique() != 1:
            raise ValueError("Expected one partition and recipient per row group.")
        if split not in tests:
            file = root / f"tier{min(tier,2)}" / (split + "_labels.json")
            tests[split] = read_json(file)["te"]
        truth = set(tests[split][code])
        ids = x.species_index.to_numpy()
        if np.any(np.diff(ids) <= 0):
            raise ValueError("Repeated or unordered species indices")
        if matched:
            y = x.label.to_numpy(bool)
            np.testing.assert_array_equal(y, np.isin(ids, list(truth)))
            if x.n_valid_plots.min() < 20:
                raise ValueError("A candidate has insufficient remaining support.")
            methods = {
                method: retrieval(y, x[method])[0] for method in ("embedding", "climate", "both")
            }
        else:
            assert set(ids) <= truth and x.n_candidates.nunique() == 1
            methods = {
                "embedding": retrieval_from_ranks(int(x.n_candidates.iat[0]), x.above, x.ties)
            }
        for method, stats in methods.items():
            rows.append(
                dict(
                    tier=tier,
                    recipient=code,
                    country=code.split(".")[0],
                    split=split,
                    method=method,
                    condition="focal_excluded",
                    original_test_positives=len(truth),
                    test_positives_outside_shared_pool=len(truth) - stats["n_positive"],
                    **stats,
                )
            )
    return pd.DataFrame(rows)


def run():
    check = Comparisons(output("regional"))
    for family, name in (
        ("environment", "Supplementary_Table_3_environmental_comparison.csv"),
        ("full", "Supplementary_Table_4_naturalisation_validation.csv"),
    ):
        metrics = pd.concat([calculate(family, tier) for tier in (1, 2, 3)], ignore_index=True)
        keys = ["tier", "recipient", "split", "method"]
        # Preserve the input row order for country-block resampling.
        order = table(family + "_metrics.csv")[keys]
        metrics = order.merge(metrics, on=keys, how="left", validate="one_to_one")
        check.export(metrics, family + "_metrics.csv", keys)
        check.export(regional_summary(metrics), name, ["tier", "split", "method", "metric"])
    check.done()


def example():
    """Use saved scores to check all three methods and all three partitions in Albania."""
    actual = calculate("environment", 1, ["ALB"])
    expected = table("environment_metrics.csv")
    expected = expected[(expected.recipient == "ALB") & (expected.tier == 1)]

    def ordered(data):
        return data[expected.columns].sort_values(["split", "method"]).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        ordered(actual), ordered(expected), check_dtype=False, rtol=0, atol=2e-10
    )
    path = output("demo") / "Albania_saved_scores.csv"
    actual.to_csv(path, index=False)
    print("Matched all nine evaluations from the recorded scores.")
    print(
        actual.loc[
            actual.split == "cold_species", ["method", "n_candidates", "n_positive", "pu_auc"]
        ].to_string(index=False)
    )
