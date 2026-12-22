"""Optional refit of the naturalisation model on all available training labels."""
import numpy as np
import pandas as pd

from .common import new_output, write_csv, write_json


def device_name(requested="auto"):
    import torch

    dev = "cuda" if requested == "auto" and torch.cuda.is_available() else requested
    if dev == "auto":
        dev = "cpu"
    if str(dev).startswith("cuda") and (not torch.cuda.is_available()):
        raise ValueError("CUDA was requested but is not available.")
    return dev


def native_sets(store):
    by = {}
    for (sp, unit) in store.natives[["species", "unit"]].itertuples(index=False):
        by.setdefault(unit, set()).add(sp)
    for (sp, country) in store.gisd.loc[
        store.gisd.establishment == "native", ["species", "country"]
    ].itertuples(index=False):
        by.setdefault(country, set()).add(sp)
    return by


def train_ranker(
    store,
    training,
    *,
    out,
    epochs=60,
    hidden=512,
    depth=3,
    dropout=0.15,
    lr=0.001,
    batch_size=512,
    seed=0,
    device="auto",
    overwrite=False,
):
    import torch
    from run_ranker import build_ranker

    if min(epochs, batch_size, hidden, depth) < 1:
        raise ValueError("Training sizes must be positive.")
    dest = new_output(out, overwrite)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    dev = device_name(device)
    (codes, C, M, meta) = training
    unit_pos = {u: i for (i, u) in enumerate(codes)}
    positives = {u: set() for u in codes}
    for (sp, u) in store.glonaf[["species", "unit"]].itertuples(index=False):
        if u in unit_pos and sp in store.sp_pos:
            positives[u].add(store.sp_pos[sp])
    native = native_sets(store)
    (pairs, negative_pools) = ([], {})
    by_country_positive = {}
    for (sp, u) in store.glonaf[["species", "unit"]].itertuples(index=False):
        if "." not in str(u) and sp in store.sp_pos:
            by_country_positive.setdefault(u, set()).add(store.sp_pos[sp])
    for (u, pos) in positives.items():
        native_names = native.get(u, set()) | native.get(u.split(".")[0], set())
        native_ids = {store.sp_pos[x] for x in native_names if x in store.sp_pos}
        usable = pos - native_ids
        if not usable:
            continue
        forbidden = pos | native_ids | by_country_positive.get(u.split(".")[0], set())
        pool = np.setdiff1d(np.arange(len(store.S)), list(forbidden))
        if not len(pool):
            continue
        r = unit_pos[u]
        negative_pools[r] = pool
        pairs.extend(((r, s) for s in sorted(usable)))
    if not pairs:
        raise ValueError("No usable GloNAF species-unit positives with eligible negatives.")
    pairs = np.asarray(pairs, np.int64)
    config = dict(
        d=int(store.S.shape[1]),
        hidden=hidden,
        depth=depth,
        dropout=dropout,
        d_clim=0,
        mode="embedding",
    )
    model = build_ranker(torch, **config).to(dev)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-05)
    S_t = torch.as_tensor(np.array(store.S), device=dev)
    C_t = torch.as_tensor(C, device=dev)
    M_t = torch.as_tensor(M, device=dev)
    history = []
    for ep in range(epochs):
        model.train()
        loss_sum = 0.0
        n = 0
        perm = rng.permutation(len(pairs))
        for st in range(0, len(perm), batch_size):
            p = pairs[perm[st : st + batch_size]]
            (r, sp) = (p[:, 0], p[:, 1])
            neg = np.empty(len(p), dtype=np.int64)
            for rr in np.unique(r):
                mask = r == rr
                neg[mask] = rng.choice(negative_pools[int(rr)], size=int(mask.sum()))
            rt = torch.as_tensor(r, device=dev)
            it = torch.as_tensor(sp, device=dev)
            jt = torch.as_tensor(neg, device=dev)
            diff = model(S_t[it], C_t[rt], M_t[rt]) - model(S_t[jt], C_t[rt], M_t[rt])
            loss = -torch.nn.functional.logsigmoid(diff).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            loss_sum += float(loss.detach()) * len(p)
            n += len(p)
        history.append({"epoch": ep + 1, "training_bpr_loss": loss_sum / n})
        if ep == 0 or (ep + 1) % 10 == 0 or ep + 1 == epochs:
            print(f"Ranker epoch {ep + 1}/{epochs}: loss={loss_sum / n:.5f}", flush=True)
    torch.save(
        {k: v.detach().cpu() for (k, v) in model.state_dict().items()}, dest / "ranker_state.pt"
    )
    np.savez_compressed(dest / "centroids.npz", C=C, mask=M)
    write_csv(dest / "units.csv", meta)
    write_csv(dest / "training_history.csv", pd.DataFrame(history))
    write_json(
        dest / "metadata.json",
        {
            "schema_version": 1,
            "kind": "application_naturalisation_ranker",
            "store_id": store.metadata["store_id"],
            "architecture": config,
            "epochs": epochs,
            "seed": seed,
            "n_training_pairs": len(pairs),
            "n_labelled_units": len(negative_pools),
            "n_scoring_units": len(codes),
            "purpose": "full-data application training, not paper validation",
            "score_semantics": "uncalibrated BPR ranking score",
        },
    )
    return dest
