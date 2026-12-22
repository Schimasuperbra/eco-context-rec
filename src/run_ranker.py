"""Embedding, environmental and joint recipient scoring networks."""
from __future__ import annotations

import numpy as np
import pandas as pd


def log(msg):
    print(msg, flush=True)


def climate_pair_features(sp_rows, region_row, mu, sd, RQ):
    """How far a region's conditions sit from a species' realised optimum.

    Expressed in units of that species' own tolerance, which is what a
    presence-only envelope uses.  Returned for the same (species, region) rows
    the embedding features are built for, so the two are interchangeable inputs
    to an otherwise identical model.
    """
    M = mu[sp_rows]
    Sd = sd[sp_rows]
    rr = np.asarray(region_row)
    Q = RQ[rr] if rr.ndim else np.broadcast_to(RQ[int(rr)], (len(sp_rows),) + RQ.shape[1:])
    if Q.ndim == 2:
        Q = np.broadcast_to(Q, (len(sp_rows),) + Q.shape)
    z = (Q - M[:, None, :]) / Sd[:, None, :]
    az = np.abs(z)
    feat = np.concatenate(
        [
            az.mean(1),
            az.min(1),
            az.max(1),
            (az < 2).mean(1),
            np.sqrt((z**2).sum(2)).min(1, keepdims=True),
            np.sqrt((z**2).sum(2)).mean(1, keepdims=True),
        ],
        axis=1,
    )
    return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def build_ranker(torch, d, hidden=512, depth=3, dropout=0.15, d_clim=0, mode="embedding"):
    class Ranker(torch.nn.Module):
        """Attention over region centroids, then an MLP on explicit crosses."""

        def __init__(self, d, hidden, depth, dropout, d_clim, mode):
            super().__init__()
            self.mode = mode
            self.log_attn_tau = torch.nn.Parameter(torch.tensor(np.log(0.05), dtype=torch.float32))
            base = {"embedding": 4 * d, "climate": 0, "both": 4 * d}[mode]
            (layers, din) = ([], base + (d_clim if mode in ("climate", "both") else 0))
            for i in range(depth):
                layers += [
                    torch.nn.Linear(din if i == 0 else hidden, hidden),
                    torch.nn.LayerNorm(hidden),
                    torch.nn.GELU(),
                    torch.nn.Dropout(dropout),
                ]
            layers += [torch.nn.Linear(hidden, 1)]
            self.mlp = torch.nn.Sequential(*layers)

        def pool(self, s, C, mask):
            att = torch.einsum("bd,bmd->bm", s, C) / self.log_attn_tau.exp()
            att = att.masked_fill(~mask, float("-inf"))
            return torch.einsum("bm,bmd->bd", torch.softmax(att, 1), C)

        def forward(self, s, C, mask, clim=None):
            parts = []
            if self.mode in ("embedding", "both"):
                r = self.pool(s, C, mask)
                parts += [s, r, s - r, s * r]
            if self.mode in ("climate", "both"):
                parts.append(clim)
            return self.mlp(torch.cat(parts, dim=-1)).squeeze(-1)

    return Ranker(d, hidden, depth, dropout, d_clim, mode)


def _bounded_eval_chunk(C_t, requested):
    """Bound one expanded recipient tensor during inference only.

    All candidates/members are still scored. At float32, 2048 members x
    128 dimensions gives 128 candidates per call (128 MiB per such tensor).
    The existing 64-centroid calls retain their 4096/2048 candidate chunks.
    This is a tensor-size bound, not a guarantee for total GPU peak memory.
    """
    requested = int(requested)
    if requested < 1:
        raise ValueError("Inference candidate chunk must be positive")
    if C_t.ndim != 3:
        return requested
    bytes_per_candidate = int(C_t.shape[1]) * int(C_t.shape[2]) * C_t.element_size()
    cap = max(1, (128 << 20) // max(1, bytes_per_candidate))
    return min(requested, cap)


def _val_ndcg(
    torch,
    dev,
    model,
    S_t,
    C_t,
    M_t,
    val_by_region,
    code_ix,
    pool,
    k=50,
    chunk=4096,
    max_regions=25,
    CL=None,
    CMU=None,
    CSD=None,
    CRQ=None,
):
    """Cheap NDCG@k on a validation slice, used only for early stopping."""
    bounded = _bounded_eval_chunk(C_t, chunk)
    if bounded != chunk:
        log(
            f"  [validation] candidate chunk {chunk} -> {bounded}; all candidates and {int(C_t.shape[1])} members retained"
        )
    chunk = bounded
    model.eval()
    vals = []
    with torch.no_grad():
        for (code, truth) in list(val_by_region.items())[:max_regions]:
            if not truth:
                continue
            ri = code_ix[code]
            tset = set(truth)
            local = [i for (i, g) in enumerate(pool) if g in tset]
            if not local:
                continue
            sc = np.empty(len(pool), np.float32)
            for c0 in range(0, len(pool), chunk):
                sl = pool[c0 : c0 + chunk]
                C = C_t[ri].unsqueeze(0).expand(len(sl), -1, -1)
                Mk = M_t[ri].unsqueeze(0).expand(len(sl), -1)
                cl = (
                    torch.from_numpy(climate_pair_features(np.asarray(sl), ri, CMU, CSD, CRQ)).to(
                        S_t.device
                    )
                    if CL is not None
                    else None
                )
                sc[c0 : c0 + chunk] = model(S_t[sl], C, Mk, cl).cpu().numpy()
            order = np.argsort(-sc)[:k]
            hits = np.isin(order, local).astype(float)
            dcg = float((hits / np.log2(np.arange(2, k + 2))).sum())
            ideal = float(
                (np.ones(min(k, len(local))) / np.log2(np.arange(2, min(k, len(local)) + 2))).sum()
            )
            if ideal > 0:
                vals.append(dcg / ideal)
    model.train()
    return float(np.mean(vals)) if vals else np.nan


def train_bpr(
    torch,
    dev,
    model,
    S_t,
    C_t,
    M_t,
    pos_pairs,
    n_species,
    neg_pool,
    epochs=60,
    batch=0,
    lr=0.001,
    seed=0,
    verbose=True,
    val_by_region=None,
    code_ix=None,
    val_pool=None,
    patience=8,
    eval_every=3,
    CL=None,
    CMU=None,
    CSD=None,
    CRQ=None,
):
    """Bayesian personalised ranking: positives above sampled negatives.

    batch=0 sizes the batch from C_t's second dimension: each step gathers
    C_t[ri], which is (batch, centroids, dim), so a large centroid count turns
    the fixed 4096 into several GB of activations. Capping the product keeps
    the step size the same in effect while fitting whatever the region
    representation happens to be.

    For a region r with a known positive species i, a negative j is drawn and
    the model maximises log sigmoid(score(r,i) - score(r,j)).  No normalisation
    over the full catalogue is involved, so no logQ term is needed.
    """
    if not batch:
        L = int(C_t.shape[1]) if C_t.ndim == 3 else 64
        d = int(C_t.shape[2]) if C_t.ndim == 3 else 128
        batch = int(max(64, min(4096, (256 << 20) // max(L * d * 4, 1))))
        if batch < 4096:
            log(f"  batch {batch} (auto: {L} centroids x {d} dims per region)")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-05)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=max(1, epochs * int(np.ceil(len(pos_pairs) / batch)))
    )
    rng = np.random.default_rng(seed)
    pos_pairs = np.asarray(pos_pairs)
    pos_set = set(map(tuple, pos_pairs))
    (best, best_state, bad, hist) = (-np.inf, None, 0, [])
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(pos_pairs))
        (tot, nb, acc) = (0.0, 0, 0.0)
        for b0 in range(0, len(pos_pairs), batch):
            sel = pos_pairs[perm[b0 : b0 + batch]]
            (ri, si) = (sel[:, 0], sel[:, 1])
            sj = neg_pool[rng.integers(0, len(neg_pool), size=len(si))]
            collide = np.array([(r, j) in pos_set for (r, j) in zip(ri, sj)])
            if collide.any():
                sj[collide] = neg_pool[rng.integers(0, len(neg_pool), size=int(collide.sum()))]
            (C, Mk) = (C_t[ri], M_t[ri])
            if CL is not None:
                ci = torch.from_numpy(climate_pair_features(si, ri, CMU, CSD, CRQ)).to(S_t.device)
                cj = torch.from_numpy(climate_pair_features(sj, ri, CMU, CSD, CRQ)).to(S_t.device)
            else:
                ci = cj = None
            pi = model(S_t[si], C, Mk, ci)
            pj = model(S_t[sj], C, Mk, cj)
            diff = pi - pj
            loss = -torch.nn.functional.logsigmoid(diff).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach())
            nb += 1
            acc += float((diff.detach() > 0).float().mean())
        vs = np.nan
        if val_by_region is not None and (ep % eval_every == 0 or ep == epochs - 1):
            vs = _val_ndcg(
                torch,
                dev,
                model,
                S_t,
                C_t,
                M_t,
                val_by_region,
                code_ix,
                val_pool,
                CL=CL,
                CMU=CMU,
                CSD=CSD,
                CRQ=CRQ,
            )
            hist.append(
                {
                    "epoch": ep,
                    "val_ndcg50": vs,
                    "bpr": tot / max(1, nb),
                    "pairwise_acc": acc / max(1, nb),
                }
            )
            if np.isfinite(vs) and vs > best:
                (best, bad) = (vs, 0)
                best_state = {k: v.detach().clone() for (k, v) in model.state_dict().items()}
            else:
                bad += 1
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            log(
                f"    epoch {ep:3d}  bpr {tot / max(1, nb):.4f}  pairwise acc {acc / max(1, nb):.3f}"
                + (f"  val ndcg@50 {vs:.4f}" if np.isfinite(vs) else "")
            )
        if bad >= patience:
            log(f"    early stop at epoch {ep} (best val ndcg@50 {best:.4f})")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
        log(f"    restored best checkpoint (val ndcg@50 {best:.4f})")
    return (model, best, pd.DataFrame(hist))
