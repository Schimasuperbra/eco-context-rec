"""Full-vocabulary retrieval of recorded positives; unassessed is never negative."""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


@lru_cache(maxsize=8)
def _discount_prefix(n):
    return np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(n) + 2.0))]


def evaluate_scores(scores, labels, ks=(10, 50, 100, 500, 1000)):
    """labels: 1 recorded positive, 0 explicitly assessed negative, -1 unknown.

    The caller supplies one common eligible pool across methods. Positive ranks
    and cutoff membership average all permutations of exact score ties.
    NDCG is explicitly *known-record* NDCG, not latent invasion accuracy.
    """
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    if s.ndim != 1 or y.shape != s.shape or (not len(s)):
        raise ValueError("Scores and labels must be nonempty aligned vectors.")
    if not np.isfinite(s).all() or not np.isin(y, [-1, 0, 1]).all():
        raise ValueError("Use finite scores and labels -1, 0, 1.")
    n = len(s)
    pos = np.flatnonzero(y == 1)
    known = np.flatnonzero(y >= 0)
    ordered = np.sort(s)
    greater = n - np.searchsorted(ordered, s[known], side="right")
    equal = np.searchsorted(ordered, s[known], side="right") - np.searchsorted(
        ordered, s[known], side="left"
    )
    ranks = pd.DataFrame(
        dict(
            candidate_position=known,
            label=y[known],
            score=s[known],
            rank_best=greater + 1,
            rank_worst=greater + equal,
            rank_mid=greater + (equal + 1.0) / 2.0,
            tie_size=equal,
        )
    )
    ranks["rank_percentile"] = 100.0 * (ranks.rank_mid - 1.0) / max(1, n - 1)
    p = ranks[ranks.label == 1]
    out = dict(
        n_candidates=n,
        n_positive=len(pos),
        n_explicit_negative=int((y == 0).sum()),
        n_unassessed=int((y < 0).sum()),
        n_unique_scores=len(np.unique(s)),
        assessed_auc=float(roc_auc_score(y[known], s[known]))
        if len(np.unique(y[known])) == 2
        else np.nan,
        mean_positive_rank=float(p.rank_mid.mean()),
        median_positive_rank=float(p.rank_mid.median()),
        mean_positive_percentile=float(p.rank_percentile.mean()),
        median_positive_percentile=float(p.rank_percentile.median()),
    )
    before = p.rank_best.to_numpy(int) - 1
    count = p.tie_size.to_numpy(int)
    prefix = _discount_prefix(n)
    cutoffs = [(str(int(k)), min(n, int(k))) for k in ks]
    cutoffs += [
        ("top_1pct", max(1, int(np.ceil(n * 0.01)))),
        ("top_5pct", max(1, int(np.ceil(n * 0.05)))),
        ("top_10pct", max(1, int(np.ceil(n * 0.1)))),
    ]
    for (name, k) in cutoffs:
        if k < 1:
            raise ValueError("All shortlist sizes must be positive.")
        hits = float(np.clip((k - before) / count, 0.0, 1.0).sum())
        expected = len(pos) * k / n
        dcg = float(
            ((prefix[np.minimum(before + count, k)] - prefix[np.minimum(before, k)]) / count).sum()
        )
        ideal = prefix[min(k, len(pos))]
        out.update(
            {
                f"k_used_{name}": k,
                f"known_hits_at_{name}": hits,
                f"known_recall_at_{name}": hits / len(pos) if len(pos) else np.nan,
                f"random_expected_hits_at_{name}": expected,
                f"random_expected_recall_at_{name}": k / n,
                f"known_recovery_enrichment_at_{name}": hits / expected if expected else np.nan,
                f"known_ndcg_at_{name}": dcg / ideal if ideal else np.nan,
            }
        )
    return (out, ranks)


def shortlist(scores, names, k=10):
    """Deterministic display order; metrics above remain tie averaged."""
    s = np.asarray(scores)
    names = np.asarray(names, str)
    k = min(int(k), len(s))
    if k < 1:
        return np.array([], dtype=int)
    cutoff = np.partition(s, len(s) - k)[len(s) - k]
    ids = np.flatnonzero(s >= cutoff)
    return ids[np.lexsort((names[ids], -s[ids]))][:k]
