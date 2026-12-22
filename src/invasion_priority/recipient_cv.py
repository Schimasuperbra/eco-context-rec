"""Whole-recipient internal scoring, with equal weight per recipient.

This is a selection protocol, NOT independent performance evidence. The outer
country-held-out comparison is unchanged. Never combine raw OOF scores produced
by different fitted models to form a within-recipient ranking.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PROTOCOL = "whole_recipient_equal_weight_v1"


def weighted_objectives(scores, weights):
    """Aggregate genuine fold AUCs by their number of eligible recipients.

    Rows are candidates and columns are internal splits. Standard deviation is
    descriptive weighted between-split variation, not an uncertainty interval.
    A failed split makes the entire candidate ineligible (no nanmean).
    """
    scores = np.asarray(scores, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if scores.ndim != 2 or weights.shape != (scores.shape[1],):
        raise ValueError("Candidate scores and internal split weights disagree.")
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Every internal split must have positive recipient support.")
    w = weights / weights.sum()
    mean = np.sum(scores * w[None, :], axis=1)
    sd = np.sqrt(np.sum((scores - mean[:, None]) ** 2 * w[None, :], axis=1))
    return (mean, sd)


def whole_recipient_plan(frame, folds):
    """Validate complete held-out recipient lists and record all pair coverage.

    Every row must be held out equally often. A recipient with both labels is
    scored in full every time it is held out, including all its positive-negative
    pairs. Countries with only one label stay available for fitting but are not
    turned into artificially comparable recipients.
    """
    n = len(frame)
    if n == 0 or len(folds) < 2:
        raise ValueError("Whole-recipient selection needs data and at least two splits.")
    y = frame.label.to_numpy(int)
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Only explicit 0/1 labels are accepted.")
    recipients = frame.recipient.astype(str).to_numpy()
    (r_codes, names) = pd.factorize(recipients, sort=True)
    size = np.bincount(r_codes, minlength=len(names))
    positive = np.bincount(r_codes, weights=y, minlength=len(names)).astype(np.int64)
    negative = size - positive
    pairs = positive * negative
    eligible = pairs > 0
    if eligible.sum() < 2:
        raise ValueError(
            "At least two complete two-class recipients are needed for internal selection."
        )
    held_counts = np.zeros(n, dtype=np.int64)
    placements = np.zeros(len(names), dtype=np.int64)
    rows = []
    for (j, (training, held)) in enumerate(folds):
        train = np.asarray(training, dtype=int)
        hold = np.asarray(held, dtype=int)
        if (
            not len(train)
            or not len(hold)
            or len(np.unique(train)) != len(train)
            or (len(np.unique(hold)) != len(hold))
            or np.intersect1d(train, hold).size
            or (not np.array_equal(np.sort(np.r_[train, hold]), np.arange(n)))
        ):
            raise ValueError(
                "Internal training/held-out rows must partition the supplied training table."
            )
        counts = np.bincount(r_codes[hold], minlength=len(names))
        cut = (counts > 0) & (counts != size)
        if cut.any():
            bad = ", ".join((str(x) for x in names[cut][:5]))
            raise ValueError(
                "Internal fold splits recipient candidate lists: "
                + bad
                + ". Use --inner-group country (or recipient), not species/rows."
            )
        used = counts > 0
        m = int(np.sum(used & eligible))
        if m == 0:
            raise ValueError(
                "Internal fold has no complete recipient with both labels; reduce folds."
            )
        held_counts[hold] += 1
        placements[used] += 1
        rows.append(
            dict(
                split=j,
                n_rows=len(hold),
                n_recipients=int(used.sum()),
                n_comparable_recipients=m,
                n_positive=int(y[hold].sum()),
                n_negative=int(len(hold) - y[hold].sum()),
                n_within_recipient_pairs=int(pairs[used].sum()),
            )
        )
    if held_counts.min() < 1 or not np.all(held_counts == held_counts[0]):
        raise ValueError("Every training row must occur equally often in internal holdouts.")
    repeat = int(held_counts[0])
    if not np.all(placements == repeat):
        raise AssertionError("Recipient placement counts are inconsistent.")
    support = pd.DataFrame(rows)
    weights = support.n_comparable_recipients.to_numpy(float)
    support["selection_weight"] = weights / weights.sum()
    expected = int(pairs.sum()) * repeat
    evaluated = int(support.n_within_recipient_pairs.sum())
    if expected != evaluated:
        raise AssertionError("Internal selection lost within-recipient comparison pairs.")
    per_recipient = pd.DataFrame(
        dict(
            recipient=names,
            n_rows=size,
            n_positive=positive,
            n_negative=negative,
            n_pairs=pairs,
            eligible=eligible,
            complete_holdout_appearances=placements,
        )
    )
    meta = dict(
        protocol=PROTOCOL,
        aggregation="equal_recipient_across_complete_holdouts",
        n_rows=n,
        n_recipients=len(names),
        n_comparable_recipients=int(eligible.sum()),
        repeats=repeat,
        n_splits=len(folds),
        all_within_recipient_pairs=int(pairs.sum()),
        expected_pair_evaluations=expected,
        actual_pair_evaluations=evaluated,
        pair_fraction_retained=1.0,
        omitted_comparable_recipients=0,
        split_weights=support.selection_weight.tolist(),
        whole_recipient_guard_passed=True,
        score_role="inner selection only; outer assessment remains independent",
    )
    return (weights, support, per_recipient, meta)
