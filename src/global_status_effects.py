"""Descriptive F/R contrasts for Figure 2i,j and Supplementary Tables 5d,e.

No models are fitted. Ranks and cutoffs refer to the fixed 99,715-entry catalogue.
Bootstrap draws jointly resample recorded-name genera across both status groups.
"""
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ("F", "R")
CUTOFFS = (0.01, 0.05, 0.10, 0.20)
EXPECTED_GROUPS = {"Neither register": 87777, "Other naturalised": 11539, "Invasive": 399}


def weighted_superiority(values, positive, negative, weights):
    """Entry-weighted P(positive > negative) + half the probability of a tie."""
    values = np.asarray(values)
    positive, negative = np.asarray(positive, bool), np.asarray(negative, bool)
    weights = np.asarray(weights)
    if np.any(positive & negative):
        raise ValueError("The comparison groups must be mutually exclusive.")
    order = np.argsort(values, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(values[order])) + 1]
    bins = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(values)]))
    wi, wn = weights[order] * positive[order], weights[order] * negative[order]
    if wi.sum() <= 0 or wn.sum() <= 0:
        raise ValueError("Both groups must have positive weight.")
    tied = np.add.reduceat(wn, starts)
    lower = np.cumsum(tied) - tied
    return float(np.sum(wi * (lower[bins] + 0.5 * tied[bins])) / (wi.sum() * wn.sum()))


def read_source(path):
    frame = pd.read_csv(path, float_precision="round_trip")
    if len(frame) != 99715 or frame.species_index.nunique() != 99715:
        raise ValueError("Expected 99,715 distinct named vocabulary entries.")
    if frame.figure_group.value_counts().to_dict() != EXPECTED_GROUPS:
        raise ValueError("Unexpected register-group counts.")
    expected = np.where(
        frame.gisd_invasive_anywhere,
        "Invasive",
        np.where(frame.glonaf_naturalised_anywhere, "Other naturalised", "Neither register"),
    )
    if not np.array_equal(expected, frame.figure_group):
        raise ValueError("Group labels disagree with the underlying status flags.")
    if not np.isfinite(frame[list(METRICS)].to_numpy()).all():
        raise ValueError("Non-finite F/R values.")
    for metric in METRICS:
        ranks = frame[metric].rank(ascending=False, method="average").to_numpy()
        if not np.array_equal(ranks, frame[metric + "_rank"].to_numpy()):
            raise ValueError("Stored ranks do not match descending average-tie ranks.")
    if int((frame.gisd_invasive_anywhere & frame.glonaf_naturalised_anywhere).sum()) != 363:
        raise ValueError("Unexpected GloNAF/GISD overlap.")
    return frame


def analyse(source, out, replicates=5000, seed=20261111):
    source, out = Path(source), Path(out)
    full = read_source(source)
    frame = full[full.figure_group.isin(["Invasive", "Other naturalised"])].copy()
    genus_codes, genera = pd.factorize(frame.species.str.split().str[0], sort=True)
    invasive = frame.figure_group.eq("Invasive").to_numpy()
    other = ~invasive
    n_catalogue = len(full)
    masks = {
        "full_catalogue_groups": np.ones(len(frame), bool),
        "glonaf_restricted": frame.glonaf_naturalised_anywhere.to_numpy(),
    }
    specs, effects, tails = [], [], []
    for comparison, mask in masks.items():
        for metric in METRICS:
            x = frame[metric].to_numpy()
            order = np.argsort(x, kind="stable")
            starts = np.r_[0, np.flatnonzero(np.diff(x[order])) + 1]
            bins = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(x)]))
            im, om = invasive & mask, other & mask
            pi, pn = x[im], x[om]
            ranks = frame[metric + "_rank"].to_numpy()
            flags = np.asarray([ranks[order] <= q * n_catalogue for q in CUTOFFS])
            specs.append((order, starts, bins, im[order], om[order], flags))
            a = weighted_superiority(x, im, om, np.ones(len(x)))
            effects.append(
                dict(
                    comparison=comparison,
                    indicator=metric,
                    n_invasive=int(im.sum()),
                    n_other_naturalised=int(om.sum()),
                    median_invasive=float(np.median(pi)),
                    median_other_naturalised=float(np.median(pn)),
                    median_difference=float(np.median(pi) - np.median(pn)),
                    probability_superiority=a,
                    cliffs_delta=2 * a - 1,
                    median_rank_invasive=float(np.median(ranks[im])),
                    median_rank_other_naturalised=float(np.median(ranks[om])),
                    median_top_percent_invasive=float(100 * np.median(ranks[im]) / n_catalogue),
                    median_top_percent_other_naturalised=float(
                        100 * np.median(ranks[om]) / n_catalogue
                    ),
                )
            )
            for q in CUTOFFS:
                top = ranks <= q * n_catalogue
                ci, cn = int((top & im).sum()), int((top & om).sum())
                tails.append(
                    dict(
                        comparison=comparison,
                        indicator=metric,
                        top_fraction=q,
                        rank_cutoff=q * n_catalogue,
                        catalogue_count_in_top=int(
                            (full[metric + "_rank"] <= q * n_catalogue).sum()
                        ),
                        n_invasive=int(im.sum()),
                        n_other_naturalised=int(om.sum()),
                        invasive_in_top=ci,
                        other_naturalised_in_top=cn,
                        invasive_proportion=ci / im.sum(),
                        other_naturalised_proportion=cn / om.sum(),
                        proportion_ratio=(ci / im.sum()) / (cn / om.sum()),
                    )
                )
    rng = np.random.default_rng(seed)
    draws = np.empty((replicates, len(specs), 1 + len(CUTOFFS)))
    for rep in range(replicates):
        # Shared genus weights retain cross-status dependence within a genus.
        counts = np.bincount(rng.integers(0, len(genera), size=len(genera)), minlength=len(genera))
        for j, (order, starts, bins, im, om, flags) in enumerate(specs):
            weights = counts[genus_codes[order]]
            wi, wn = weights * im, weights * om
            tied = np.add.reduceat(wn, starts)
            lower = np.cumsum(tied) - tied
            draws[rep, j, 0] = np.sum(wi * (lower[bins] + 0.5 * tied[bins])) / (wi.sum() * wn.sum())
            for k, top in enumerate(flags):
                draws[rep, j, k + 1] = (wi[top].sum() / wi.sum()) / (wn[top].sum() / wn.sum())
    if not np.isfinite(draws).all():
        raise ValueError(
            "A bootstrap group or cutoff denominator was zero; inspect the resampling design."
        )
    intervals = np.quantile(draws, [0.025, 0.975], axis=0)
    for j, row in enumerate(effects):
        row.update(
            A_ci_low=float(intervals[0, j, 0]),
            A_ci_high=float(intervals[1, j, 0]),
            delta_ci_low=float(2 * intervals[0, j, 0] - 1),
            delta_ci_high=float(2 * intervals[1, j, 0] - 1),
        )
        for k in range(len(CUTOFFS)):
            tails[j * len(CUTOFFS) + k].update(
                ratio_ci_low=float(intervals[0, j, k + 1]),
                ratio_ci_high=float(intervals[1, j, k + 1]),
            )
    metadata = dict(
        source_name=source.name,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        catalogue_entries=n_catalogue,
        groups=EXPECTED_GROUPS,
        bootstrap_replicates=replicates,
        seed=seed,
        bootstrap_genera=len(genera),
        interval_method="2.5th and 97.5th percentiles",
        estimand="Entry-weighted descriptive contrast conditional on fixed scores, catalogue ranks and recorded status",
        resampling="Jointly resample the 2,957 recorded-name genera in the full two-group comparison; retain every entry per sampled genus; reuse draws for F, R and the GloNAF-restricted contrast",
        genus_definition="First whitespace-delimited token of the recorded vocabulary name",
        ties="Average descending full-catalogue ranks; half credit in probability of superiority",
        cutoff_definition="rank <= top_fraction * 99,715; fixed across bootstrap replicates",
        scope="Full catalogue groups: 399 vs 11,539; GloNAF restricted: 363 vs 11,539; 36 GISD-only entries excluded in the latter",
        limitations="Exploratory comparisons. Synonym-linked name entries retain separate vectors. Genus blocks are not a full phylogenetic correction. No embedding/refit uncertainty, causal effect or prospectively validated prediction is estimated. Intervals are marginal, not simultaneous.",
        F_R_pearson_r=float(frame[["F", "R"]].corr().iloc[0, 1]),
        software=dict(
            python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__
        ),
        effects=effects,
        tail_enrichment=tails,
    )
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(effects).to_csv(out / "Table_S5d_global_status_effects.csv", index=False)
    tail_frame = pd.DataFrame(tails)
    tail_frame[tail_frame.top_fraction.eq(0.10)].to_csv(
        out / "Table_S5e_top_decile_enrichment.csv", index=False
    )
    tail_frame.to_csv(out / "global_status_enrichment_cutoffs.csv", index=False)
    np.savez_compressed(out / "genus_bootstrap_draws.npz", draws=draws)
    (out / "GLOBAL_STATUS_EFFECTS.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata
