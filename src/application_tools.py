"""Shared candidate eligibility, top-k overlap, scoring and ranking utilities."""
import numpy as np
from invasion_priority.workflow import StatusLookup
from scipy.stats import spearmanr


def eligibility(frame, watchlist=False):
    ok = ~(
        frame.native_record_unit
        | frame.native_record_country
        | frame.gisd_assessment_country.isin(["native_record", "conflicting_establishment"])
    )
    return ok & ~frame.gisd_invasive_country if watchlist else ok


def strict_status_lookup(store):
    """Use explicit alien-invasive rows for the global GISD marker."""
    status = StatusLookup(store)
    status.gisd_global = set(
        store.gisd.loc[
            store.gisd.establishment.eq("alien") & store.gisd.invasiveness.eq("invasive"), "species"
        ]
    )
    return status


def _top_positions(species, scores, mask, k):
    """Exact score-descending/name-ascending top-k without a full sort."""
    ids = np.flatnonzero(mask & np.isfinite(scores))
    k = min(int(k), len(ids))
    if not k:
        return np.empty(0, dtype=np.int64)
    values = scores[ids]
    if len(ids) > k:
        part = np.argpartition(-values, k - 1)[:k]
        threshold = values[part].min()
        strict = ids[values > threshold]
        ties = ids[values == threshold]
        need = k - len(strict)
        if need < len(ties):
            ties = ties[np.argsort(species[ties], kind="stable")[:need]]
        else:
            ties = ties[:need]
        ids = np.concatenate([strict, ties])
    order = np.lexsort((species[ids], -scores[ids]))
    return ids[order]


def _pair_overlap_arrays(species, a, b, eligible_a, eligible_b, top_n):
    finite_a = np.isfinite(a)
    finite_b = np.isfinite(b)
    joint = eligible_a & eligible_b & finite_a & finite_b
    ta = set(species[_top_positions(species, a, joint, top_n)])
    tb = set(species[_top_positions(species, b, joint, top_n)])
    av = a[joint]
    bv = b[joint]
    rho = (
        float(spearmanr(av, bv).statistic)
        if len(av) > 1 and len(np.unique(av)) > 1 and (len(np.unique(bv)) > 1)
        else np.nan
    )
    return {
        "n_common_candidates": int(joint.sum()),
        "n_eligible_a": int((eligible_a & finite_a).sum()),
        "n_eligible_b": int((eligible_b & finite_b).sum()),
        "k_a": len(ta),
        "k_b": len(tb),
        "top10_shared": len(ta & tb),
        "top10_jaccard": len(ta & tb) / len(ta | tb) if ta | tb else np.nan,
        "rank_spearman": rho,
    }


def map_rank(score, focal):
    n = len(score)
    greater = int((score > focal).sum())
    equal = int((score == focal).sum())
    rank = greater + (equal + 1) / 2
    return (rank, 100 * (1 - (rank - 1) / max(1, n - 1)))


class Scorer:
    """GPU-resident inputs; automatic bounded batches and CUDA OOM backoff."""

    def __init__(self, model, S, C, M, device, environment=None, batch=0):
        import torch

        self.t = torch
        self.device = device
        self.model = model.eval()
        self.S = torch.as_tensor(np.array(S), dtype=torch.float32, device=device)
        self.C = torch.as_tensor(C, dtype=torch.float32, device=device)
        self.M = torch.as_tensor(M, dtype=torch.bool, device=device)
        self.environment = environment
        self.batch = int(batch) or (8192 if str(device).startswith("cuda") else 2048)

    def score(self, recipient, rows):
        t = self.t
        rows = np.asarray(rows, np.int64)
        result = np.empty(len(rows), np.float32)
        start = 0
        with t.inference_mode():
            while start < len(rows):
                stop = min(len(rows), start + self.batch)
                q = rows[start:stop]
                try:
                    ids = t.as_tensor(q, dtype=t.long, device=self.device)
                    X = self.S.index_select(0, ids)
                    climate = None
                    if self.environment is not None:
                        from run_ranker import climate_pair_features

                        (mu, sd, rq) = self.environment
                        climate = t.as_tensor(
                            climate_pair_features(q, recipient, mu, sd, rq), device=self.device
                        )
                    value = self.model(
                        X,
                        self.C[recipient][None].expand(len(q), -1, -1),
                        self.M[recipient][None].expand(len(q), -1),
                        climate,
                    )
                    result[start:stop] = value.cpu().numpy()
                    del X, value, climate, ids
                except RuntimeError as exc:
                    if (
                        "out of memory" not in str(exc).lower()
                        or not str(self.device).startswith("cuda")
                        or self.batch <= 1
                    ):
                        raise
                    X = value = climate = ids = None
                    self.batch = max(1, self.batch // 2)
                    t.cuda.empty_cache()
                    print("[CUDA] retry inference batch", self.batch, flush=True)
                    continue
                start = stop
        if not np.isfinite(result).all():
            raise ValueError("Non-finite model scores; no candidates silently dropped.")
        return result
