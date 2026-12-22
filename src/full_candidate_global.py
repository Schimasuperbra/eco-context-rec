"""Fit a naturalisation ranker with all evaluation-country labels removed."""
from copy import copy

import numpy as np
import pandas as pd
from runtime import write_json

GLONAF_METADATA_UNITS = frozenset(
    {"FREQUENCY", "COUNT", "N_OCC", "N_RECORDS", "N_REGIONS", "N_COUNTRIES"}
)


def validated_glonaf(frame, origin="GloNAF"):
    """Remove explicit summary-field artefacts; reject other invalid units.

    Historical wide-table exports may have melted frequency into the region
    column. Repair the label view only; never rewrite archived prepared stores.
    Genuine regions remain eligible even when they have no baseline plots.
    """
    from invasion_priority.common import country_members

    if not {"species", "unit"}.issubset(frame):
        raise ValueError(f"{origin}: expected species and unit columns.")
    unit = frame.unit.astype("string").str.strip().str.upper()
    metadata = unit.isin(GLONAF_METADATA_UNITS)
    clean = frame.loc[~metadata].copy()
    clean["unit"] = unit.loc[~metadata]
    if clean.unit.isna().any() or clean.unit.eq("").any():
        raise ValueError(f"{origin}: missing reporting-unit labels; not silently discarded.")
    members = {}
    invalid = []
    for value in clean.unit.unique():
        try:
            members[str(value)] = country_members(str(value))
        except ValueError:
            invalid.append(str(value))
    if invalid:
        raise ValueError(
            f"{origin}: unrecognised GloNAF reporting units {invalid[:20]}. Only named count/frequency metadata fields can be excluded automatically; check the original region headers or country mapping."
        )
    counts = unit.loc[metadata].value_counts().to_dict()
    audit = dict(
        source=str(origin),
        input_rows=len(frame),
        retained_rows=len(clean),
        removed_metadata_rows=int(metadata.sum()),
        excluded_metadata_fields={str(k): int(v) for (k, v) in counts.items()},
        metadata_only_species=len(set(frame.loc[metadata, "species"]) - set(clean.species)),
        original_store_modified=False,
    )
    return (clean, members, audit)


def without_country_labels(store, heldout, frozen_units):
    """Remove GloNAF labels from every held-out country's reporting units."""
    from invasion_priority.common import country_members

    view = copy(store)
    (clean, members, _) = validated_glonaf(store.glonaf)
    keep_unit = {u: not bool(set(cts) & heldout) for (u, cts) in members.items()}
    keep = clean.unit.map(keep_unit)
    view.glonaf = clean.loc[keep].copy()
    view.by_unit = {u: p for (u, p) in store.by_unit.items() if u in frozen_units}
    if any((set(country_members(str(u))) & heldout for u in view.glonaf.unit.unique())):
        raise AssertionError("Held-out GloNAF labels were not removed.")
    return view


def train_naturalisation(store, frozen, folder, architecture, epochs, batch_size, seed, device):
    """Original BPR objective; reuse label-free baseline centroids across folds."""
    import torch
    from invasion_priority.common import country_members
    from invasion_priority.ranker import native_sets
    from run_ranker import build_ranker

    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    positive = {u: set() for u in frozen.unit_pos}
    country_positive = {}
    for (sp, unit) in store.glonaf[["species", "unit"]].itertuples(index=False):
        if sp not in store.sp_pos:
            continue
        si = store.sp_pos[sp]
        if unit in positive:
            positive[unit].add(si)
        if "." not in str(unit):
            for ct in country_members(str(unit)):
                country_positive.setdefault(ct, set()).add(si)
    native = native_sets(store)
    pairs = []
    pools = {}
    for (unit, pos) in positive.items():
        countries = country_members(str(unit))
        native_names = set(native.get(unit, set())).union(
            *(native.get(ct, set()) for ct in countries)
        )
        native_ids = {store.sp_pos[s] for s in native_names if s in store.sp_pos}
        usable = pos - native_ids
        forbidden = (
            pos | native_ids | set().union(*(country_positive.get(ct, set()) for ct in countries))
        )
        pool = np.setdiff1d(np.arange(len(store.S)), list(forbidden))
        if not usable or not len(pool):
            continue
        ri = frozen.unit_pos[unit]
        pools[ri] = pool
        pairs.extend(((ri, si) for si in sorted(usable)))
    if not pairs:
        raise ValueError("No GloNAF training positives remain after country exclusion.")
    pairs = np.asarray(pairs, np.int64)
    model = build_ranker(torch, **architecture).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-05)
    S = torch.as_tensor(np.array(store.S), device=device)
    C = torch.as_tensor(frozen.C, device=device)
    M = torch.as_tensor(frozen.M, device=device)
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        n = 0
        order = rng.permutation(len(pairs))
        for start in range(0, len(order), batch_size):
            q = pairs[order[start : start + batch_size]]
            (rr, ss) = (q[:, 0], q[:, 1])
            neg = np.empty(len(q), np.int64)
            for r in np.unique(rr):
                mask = rr == r
                neg[mask] = rng.choice(pools[int(r)], size=int(mask.sum()))
            r = torch.as_tensor(rr, device=device)
            a = torch.as_tensor(ss, device=device)
            b = torch.as_tensor(neg, device=device)
            diff = model(S[a], C[r], M[r]) - model(S[b], C[r], M[r])
            loss = -torch.nn.functional.logsigmoid(diff).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite naturalisation loss.")
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            total += float(loss.detach()) * len(q)
            n += len(q)
        history.append(dict(epoch=epoch + 1, bpr_loss=total / n))
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print(f"  naturalisation epoch {epoch + 1}/{epochs}: BPR={total / n:.5f}", flush=True)
    torch.save(
        {k: v.detach().cpu() for (k, v) in model.state_dict().items()}, folder / "ranker_state.pt"
    )
    pd.DataFrame(history).to_csv(folder / "training_history.csv", index=False)
    write_json(
        folder / "metadata.json",
        dict(
            architecture=architecture,
            store_id=store.metadata["store_id"],
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            n_training_pairs=len(pairs),
            k=frozen.C.shape[1],
            centroid_policy="reuse original label-free plot centroids",
            target="GloNAF recorded naturalisation",
            loss="BPR with sampled unrecorded candidates",
            purpose="new country-held-out full-candidate evaluation",
        ),
    )
    del model, S, C, M
