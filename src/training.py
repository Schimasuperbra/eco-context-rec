"""Optional refits. All fitted outputs are kept apart from the supplied checkpoints."""
from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np
import pandas as pd
from runtime import DATA, output, read_json, write_json


def fresh(name):
    folder = output("refit/" + name)
    if any(folder.iterdir()):
        raise FileExistsError("Choose a new --out directory for the refit")
    return folder


def heldout(repeat, fold):
    info = pd.read_csv(DATA / "country/folds.csv")
    countries = set(info.loc[(info.repeat == repeat) & (info.outer_fold == fold), "country"])
    if not countries:
        raise ValueError(f"No assignments for repeat {repeat}, fold {fold}")
    return countries


def indicators(repeat=0, fold=0, budget="standard"):
    """Refit the four indicator controls using equal-country inner cross-validation."""
    from invasion_priority.models import tune

    root = fresh(f"controls/{budget}/repeat{repeat}_fold{fold}")
    frame = pd.read_csv(DATA / "country/assessments.csv", float_precision="round_trip")
    mask = ~frame.country.isin(heldout(repeat, fold))
    training = frame.loc[mask].rename(
        columns={"F": "local_fit", "R": "nearest_resident_similarity"}
    )
    labels = pd.read_csv(
        DATA / f"models/country/repeat{repeat}_fold{fold}/invasion/training_labels.csv"
    )
    pd.testing.assert_frame_equal(
        training[labels.columns].reset_index(drop=True), labels, check_dtype=False
    )
    path = root / "training.csv"
    training.to_csv(path, index=False)
    options = dict(
        training_table=path,
        cv=5,
        cv_group="country",
        metric="macro_auc",
        seed=repeat * 1000 + fold * 100,
        budget=budget,
        n_jobs=1,
    )
    joint = tune(
        **options,
        out=root / "joint",
        variants=("fr_linear", "fr_nonlinear"),
        families=("direction", "interaction", "spline", "hist"),
    )
    single = tune(
        **options,
        out=root / "single",
        variants=("f_nonlinear", "r_nonlinear"),
        families=("interaction", "spline", "hist"),
    )

    from controls import parameters, score_control

    params = {name: parameters(model) for name, model in {**joint, **single}.items()}
    write_json(root / "controls.json", params)
    ref = read_json(DATA / f"models/country/repeat{repeat}_fold{fold}/controls.json")
    test = frame.loc[~mask]
    report = {}
    for name, entry in params.items():
        changes = np.abs(score_control(test, entry) - score_control(test, ref[name]))
        report[name] = dict(
            selected_family=entry["family"],
            reference_family=ref[name]["family"],
            max_absolute_change=float(changes.max()),
        )
    write_json(root / "comparison.json", report)
    print(
        "Maximum change in held-out control scores",
        max(x["max_absolute_change"] for x in report.values()),
    )


def neural(target, repeat=0, fold=0, device="cpu", epochs=None, tune=False):
    """Refit one of the country or application models on fixed training centroids."""
    from full_candidate_global import train_naturalisation, without_country_labels
    from invasion_priority.invasion_embedding import fit
    from invasion_priority.invasion_embedding import tune as tune_model
    from invasion_priority.ranker import train_ranker
    from vectors import definitions, network_vectors, vectors

    is_app = target.startswith("application-")
    key = target.replace("application-", "")
    part = "application" if is_app else f"country/repeat{repeat}_fold{fold}"
    src = DATA / "models" / part / key
    meta = read_json(src / "metadata.json")
    label = f"{part}/{key}"
    if tune and key != "invasion":
        raise ValueError("The country-fold architecture search applies to invasion models")
    if epochs and tune:
        raise ValueError("Use either the fixed epoch search or --epochs")
    if epochs:
        label += f"_epochs{epochs}"
    if tune:
        label += "_tuned"
    out = fresh(label)
    print("Writing", out, flush=True)
    names, E = vectors()
    store = definitions()
    store.S = network_vectors(E)
    store.sp_pos = {v: i for i, v in enumerate(names)}
    store.metadata = {"store_id": meta["store_id"]}
    seed = meta["seed"]
    test = set() if is_app else heldout(repeat, fold)
    if key == "invasion":
        frame = pd.read_csv(src / "training_labels.csv")
        if test.intersection(frame.country):
            raise AssertionError("Training labels include held-out countries")
        with np.load(DATA / "country/training_centroids.npz") as z:
            codes, C, M = z["codes"].tolist(), z["C"], z["mask"]
        if tune:
            tune_model(frame, store, codes, C, M, out, seed=seed, device=device)
        else:
            params = dict(meta["parameters"])
            if epochs:
                params["epochs"] = epochs
            fit(frame, store, codes, C, M, params, seed, device, out)
    else:
        units = pd.read_csv(DATA / "application/training_units.csv")
        codes = units.unit.tolist()
        with np.load(DATA / "application/training_centroids.npz") as z:
            C, M = z["C"], z["mask"]
        store.by_unit = dict.fromkeys(codes)
        a = meta["architecture"]
        if is_app:
            train_ranker(
                store,
                (codes, C, M, units),
                out=out,
                epochs=epochs or meta["epochs"],
                hidden=a["hidden"],
                depth=a["depth"],
                dropout=a["dropout"],
                seed=seed,
                device=device,
            )
        else:
            frozen = SimpleNamespace(unit_pos={u: i for i, u in enumerate(codes)}, C=C, M=M)
            view = without_country_labels(store, test, set(codes))
            train_naturalisation(
                view, frozen, out, a, epochs or meta["epochs"], meta["batch_size"], seed, device
            )
        result = read_json(out / "metadata.json")
        if result["n_training_pairs"] != meta["n_training_pairs"]:
            raise AssertionError("Training pair count differs from the original run")
    print("Completed", out, flush=True)


def validation_pool(family, tier, split, n_species, args):
    """Advance the original pool RNG through each preceding split."""
    from validation import tier_path

    rng = np.random.default_rng(0)

    def get(label):
        return {s for v in label.values() for s in v}

    def labels(key):
        return read_json(tier_path(family, tier, key + "_labels.json"))

    base = labels("random")
    all_pos = get(base["tr"]) | get(base["te"])
    others = sorted(set(range(n_species)) - all_pos)
    n = min(len(others), max(0, args["pool_size"] - len(all_pos)))
    pool = all_pos | set(rng.choice(others, n, replace=False).tolist())
    for name in args["splits"].split(","):
        data = labels(name)
        if name == "cold_region":
            codes = sorted(set(base["tr"]) | set(base["te"]))
            actual = set(rng.choice(codes, max(1, len(codes) // 5), replace=False))
            if actual != set(data["te"]):
                raise AssertionError("Unexpected cold-region split")
        if name == "cold_species":
            actual = set(rng.choice(sorted(all_pos), max(1, len(all_pos) // 5), replace=False))
            if actual != get(data["te"]):
                raise AssertionError("Unexpected cold-species split")
        test_pool = pool - get(data["tr"]) if name == "cold_species" else pool
        known = get(data["tr_val"])
        candidates = test_pool | known
        if len(candidates) > 4000:
            rest = sorted(candidates - known)
            candidates = known | set(
                rng.choice(rest, min(len(rest), max(0, 4000 - len(known))), replace=False)
            )
        if name == split:
            return data, np.asarray(sorted(candidates), int)
    raise ValueError(f"Unknown split {split}")


def regional(family, tier, split, mode, device="cpu", epochs=None, sweep=False):
    """Refit an archived architecture or select a depth by validation NDCG at 50."""
    import torch
    from run_ranker import build_ranker, train_bpr
    from validation import tier_path
    from vectors import network_vectors, vectors

    if family == "full" and mode != "embedding":
        raise ValueError("Environmental modes require --family environment")
    seed = 0
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    tag = f"regional/{family}/tier{tier}"
    key = f"{split}_{mode}"
    meta = read_json(DATA / f"models/{tag}/{key}.json")
    args = meta["original_arguments"]
    arch = meta["architecture"]
    dest = fresh(
        f"{tag}/{key}" + ("_sweep" if sweep else "") + (f"_epochs{epochs}" if epochs else "")
    )

    def get(name):
        return tier_path(family, tier, name)

    names, E = vectors(tier, family)
    S = torch.as_tensor(network_vectors(E), device=device)
    with np.load(get("centroids.npz")) as z:
        C = torch.as_tensor(z["C"], device=device)
        mask = torch.as_tensor(z["mask"], device=device)
    codes = pd.read_csv(get("recipients.csv")).recipient.tolist()
    pos = {name: i for i, name in enumerate(codes)}
    labels, pool = validation_pool(family, tier, split, len(names), args)
    pairs = np.array(
        [(pos[code], sp) for code, indices in labels["tr_fit"].items() for sp in indices]
    )
    params = {}
    if mode != "embedding":
        with np.load(get("environment_summary.npz")) as z:
            params = dict(CL=True, CMU=z["mu"], CSD=z["sd"], CRQ=z["rq"])
    best = -np.inf
    configs = (
        [arch] if not sweep else [dict(arch, depth=int(v)) for v in args["sweep_depth"].split(",")]
    )
    for config in configs:
        net = build_ranker(torch, **config).to(device)
        net, score, history = train_bpr(
            torch,
            device,
            net,
            S,
            C,
            mask,
            pairs,
            len(S),
            np.arange(len(S)),
            epochs=epochs or args["epochs"],
            batch=args["batch"],
            lr=args["lr"],
            seed=seed,
            val_by_region=labels["tr_val"],
            code_ix=pos,
            val_pool=pool,
            patience=args["patience"],
            **params,
        )
        history.to_csv(dest / f"history_depth{config['depth']}.csv", index=False)
        if score > best:
            best = score
            torch.save(
                {k: v.detach().cpu() for k, v in net.state_dict().items()}, dest / "ranker_state.pt"
            )
            write_json(
                dest / "metadata.json",
                dict(
                    architecture=config,
                    validation_ndcg50=score,
                    split=split,
                    seed=seed,
                    epochs=epochs or args["epochs"],
                    n_training_pairs=len(pairs),
                ),
            )
    if not np.isfinite(best):
        raise FloatingPointError("No finite validation score")
    print("Completed", dest, flush=True)
