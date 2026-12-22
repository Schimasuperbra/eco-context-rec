"""Re-score evaluation recipients from sparse memberships and saved weights."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from cached_context import CachedContext
from geometry import Archive, alias_groups, read_ref, validate_codes
from run_ranker import climate_pair_features
from runtime import DATA, output, read_json, write_json
from scipy import sparse
from screening import retrieval
from vectors import load_network, named, network_vectors, vectors

SPLITS = ("random", "cold_species", "cold_region")


def tier_path(family, tier, item):
    folder = DATA / "regional" / family
    file = folder / f"tier{tier}" / item
    # Tiers 2 and 3 share splits, recipients and the environmental summaries.
    if tier == 3 and item != "centroids.npz" and not file.exists():
        return folder / "tier2" / item
    return file


def make_contexts(part, E, aliases, needed, environment=None):
    """Reuse only an unchanged fit. Preserve original context order for k-means."""
    rich = np.asarray(part.sum(axis=1)).ravel().astype(np.float32)
    base = np.asarray(part @ E, np.float32) / np.maximum(1, rich[:, None])
    valid = (rich >= 2) & (np.linalg.norm(base, axis=1) > 1e-12)
    if environment is not None:
        valid &= np.isfinite(environment).all(1)
        environment = environment[valid]
    part = part[valid]
    if len(part.indptr) - 1 < 20:
        raise ValueError("This recipient has fewer than 20 valid contexts")
    engine = CachedContext(part, E, base[valid], rich[valid], environment)
    present = np.zeros(len(E), bool)
    present[part.indices] = True
    lookup = np.zeros(len(E), np.int32)
    focal_sets = []
    for q in needed:
        group = aliases.get(q)
        if group is None:
            if present[q]:
                focal_sets.append([q])
                lookup[q] = len(focal_sets)
        elif not lookup[q] and present[group].any():
            focal_sets.append(group)
            lookup[group] = len(focal_sets)
    n = len(focal_sets) + 1
    C = np.empty((n, 64, E.shape[1]), np.float32)
    mask = np.empty((n, 64), bool)
    rq = None if environment is None else np.empty((n, 5, environment.shape[1]), np.float32)
    support = np.empty(n, np.int32)
    print(f"  {int(valid.sum()):,} contexts, {n-1:,} affected focal groups", flush=True)
    for i, group in enumerate([None] + focal_sets):
        C[i], mask[i], env, support[i], _ = engine.make(group)
        if rq is not None:
            rq[i] = env
        if (i + 1) % 1000 == 0:
            print(f"  Prepared {i+1:,}/{n:,} sets of centroids", flush=True)
    return C, mask, rq, support, lookup


class Predictor:
    def __init__(self, S, pack, device, climate=None):
        self.S = torch.as_tensor(S, device=device)
        C, mask, self.rq, self.support, self.lookup = pack
        self.C = torch.as_tensor(C, device=device)
        self.mask = torch.as_tensor(mask, device=device)
        self.device = device
        self.climate = climate

    def eligible(self, ids):
        return ids[self.support[self.lookup[ids]] >= 20]

    @torch.inference_mode()
    def predict(self, net, ids):
        scores = np.empty(len(ids), np.float32)
        for start in range(0, len(ids), 2048):
            part = ids[start : start + 2048]
            ix = self.lookup[part]
            context = torch.as_tensor(ix, dtype=torch.long, device=self.device)
            extra = None
            if net.mode != "embedding":
                mu, sd = self.climate
                extra = torch.as_tensor(
                    climate_pair_features(part, ix, mu, sd, self.rq), device=self.device
                )
            scores[start : start + len(part)] = (
                net(
                    self.S[torch.as_tensor(part, device=self.device)],
                    self.C[context],
                    self.mask[context],
                    extra,
                )
                .cpu()
                .numpy()
            )
        if not np.isfinite(scores).all():
            raise FloatingPointError("Non-finite network scores")
        return scores


def candidate_pool(code, split, lab, allowed):
    truth = set(lab["te"].get(code, []))
    remove = set(lab["tr"].get(code, [])) - truth
    if split == "cold_species":
        remove.update(q for members in lab["tr"].values() for q in members)
    ids = np.setdiff1d(allowed, np.fromiter(remove, int), assume_unique=True)
    return ids, truth


def region(
    code, family, tier, model_sets, allowed, E, S, aliases, part, env, climate, device, folder, save
):
    tasks = {}
    for split, (labels, models) in model_sets.items():
        ids, truth = candidate_pool(code, split, labels, allowed)
        if truth:
            tasks[split] = (ids, truth, models)
    if not tasks:
        raise ValueError(f"No test labels for {code}")
    required = np.unique(np.concatenate([t[0] for t in tasks.values()]))
    predictor = Predictor(S, make_contexts(part, E, aliases, required, env), device, climate)
    deviations = {}
    rows = []
    for split, (ids, truth, models) in tasks.items():
        ids = predictor.eligible(ids)
        y = np.isin(ids, list(truth))
        if not y.any():
            continue
        frame = dict(species_index=ids, label=y.astype(np.int8))
        for mode, model in models.items():
            scores = predictor.predict(model, ids)
            frame[mode] = scores
            result, _, _ = retrieval(y, scores)
            rows.append(
                dict(
                    tier=tier,
                    recipient=code,
                    country=code.split(".")[0],
                    split=split,
                    method=mode,
                    condition="focal_excluded",
                    original_test_positives=len(truth),
                    test_positives_outside_shared_pool=len(truth) - int(y.sum()),
                    **result,
                )
            )
        if family == "environment":
            record = pd.read_parquet(
                DATA / f"regional/environment/tier{tier}/scores.parquet",
                filters=[("recipient", "=", code), ("split", "=", split)],
            )
            np.testing.assert_array_equal(frame["species_index"], record.species_index)
            np.testing.assert_array_equal(frame["label"], record.label)
            np.testing.assert_array_equal(
                predictor.support[predictor.lookup[ids]], record.n_valid_plots
            )
            for method in models:
                delta = np.abs(frame[method] - record[method].to_numpy())
                deviations[f"{split}_{method}"] = float(delta.max())
        if save:
            pd.DataFrame(frame).to_parquet(folder / f"{code}_{split}.parquet", index=False)
    return pd.DataFrame(rows), deviations


def run_regional(family, tier, units, device, save=False):
    base = DATA / "regional" / family
    folder = output(f"validation/{family}/tier{tier}")
    ref = read_ref(f"{family}_metrics.csv")
    ref = ref[ref.tier == tier]
    units = units or sorted(ref.recipient.unique())
    validate_codes(units, ref.recipient)
    meta = pd.read_parquet(base / "contexts.parquet")
    keep = meta.unit.isin(units)
    if tier != 1:
        keep &= meta.reserved
    mat = sparse.load_npz(base / "presence.npz").tocsr()
    names, E = vectors(tier, family)
    S = network_vectors(E)
    aliases = alias_groups(names)
    valid = named(names) & np.isfinite(S).all(1) & (np.linalg.norm(S, axis=1) > 1e-12)
    climate = env_table = None
    modes = ["embedding"]
    if family == "environment":
        with np.load(tier_path(family, tier, "environment_summary.npz")) as z:
            climate = (z["mu"], z["sd"])
        mu, sd = climate
        valid &= np.isfinite(mu).all(1) & np.isfinite(sd).all(1) & (sd > 0).all(1)
        env_table = pd.read_parquet(base / "predictors.parquet").set_index("PlotObservationID")
        modes += ["climate", "both"]
    allowed = np.flatnonzero(valid)
    model_sets = {}
    for split in SPLITS:
        lab = read_json(tier_path(family, tier, split + "_labels.json"))
        folder_models = DATA / "models/regional" / family / f"tier{tier}"
        nets = {mode: load_network(folder_models, device, split + "_" + mode) for mode in modes}
        model_sets[split] = (lab, nets)
    checks = []
    for code in units:
        print(f"{family}, tier {tier}, {code}", flush=True)
        rr = np.flatnonzero(keep & meta.unit.eq(code))
        env = (
            None if env_table is None else env_table.loc[meta.plot_id.iloc[rr]].to_numpy(np.float32)
        )
        frame, deviations = region(
            code,
            family,
            tier,
            model_sets,
            allowed,
            E,
            S,
            aliases,
            mat[rr],
            env,
            climate,
            device,
            folder,
            save,
        )
        frame.to_csv(folder / f"{code}.csv", index=False)

        def ordered(x):
            return x[ref.columns].sort_values(["split", "method"]).reset_index(drop=True)

        obs = ordered(frame)
        exp = ordered(ref[ref.recipient == code])
        numeric = [
            col for col in ref if col.startswith(("recall_", "precision_", "ndcg_", "pu_auc"))
        ]
        pd.testing.assert_frame_equal(
            obs.drop(columns=numeric), exp.drop(columns=numeric), check_dtype=False
        )
        err = (obs[numeric] - exp[numeric]).abs().max()
        delta = float(err.max())
        changes = {col: float(v) for col, v in err.items() if v > 1e-8}
        checks.append(
            dict(
                unit=code,
                rows=len(obs),
                max_metric_change=delta,
                changes=changes,
                max_score_changes=deviations,
            )
        )
        if deviations:
            print(f"  Maximum change in an individual score {max(deviations.values()):.3g}")
        print(f"  {len(obs)} evaluations, max absolute metric change {delta:.3g}", flush=True)
        write_json(folder / "comparison.json", checks)
    return checks


def country_labels(code, ids, names, assessed, known):
    by_id = assessed[assessed.country == code].set_index("species_index").label
    explicit = by_id.reindex(ids, fill_value=-1).to_numpy(np.int8)
    natural = (
        pd.Series(names[ids]).isin(known.loc[known.country == code, "species"]).to_numpy(np.int8)
    )
    return explicit, natural


def run_country(units, device):
    folder = output("validation/country")
    base = DATA / "country"
    folds = pd.read_csv(base / "folds.csv")
    units = units or sorted(folds.country.unique())
    validate_codes(units, folds.country)
    exclusions = pd.read_csv(base / "exclusions.csv")
    assessed = pd.read_csv(base / "assessments.csv")
    known = pd.read_csv(DATA / "application/glonaf.csv", keep_default_na=False)
    known["country"] = known.unit.str.split(".").str[0]
    archive = Archive("expanded")
    S = network_vectors(archive.E)
    pool = np.flatnonzero(named(archive.names))
    checks = []
    for code in units:
        rr = np.flatnonzero(archive.meta.country.eq(code))
        ids = np.setdiff1d(pool, exclusions[exclusions.country == code].species_index.to_numpy())
        print(f"Country evaluation, {code}", flush=True)
        predictor = Predictor(
            S, make_contexts(archive.P[rr], archive.E, archive.aliases, ids), device
        )
        ids = predictor.eligible(ids)
        explicit, natural = country_labels(code, ids, archive.names, assessed, known)
        frame = pd.DataFrame(
            dict(species_index=ids, explicit_label=explicit, naturalisation_label=natural)
        )
        expected = pd.read_parquet(base / "scores" / f"{code}.parquet")
        pd.testing.assert_frame_equal(frame, expected[frame.columns], check_dtype=False)
        results = {}
        for rep, fold in folds.loc[folds.country == code, ["repeat", "outer_fold"]].itertuples(
            index=False, name=None
        ):
            location = DATA / "models/country" / f"repeat{rep}_fold{fold}"
            for target, key in (
                ("transfer", "naturalisation_transfer"),
                ("invasion", "invasion_neural"),
            ):
                model = load_network(location / target, device)
                column = f"{key}_{rep}"
                frame[column] = predictor.predict(model, ids)
                results[column] = float((frame[column] - expected[column]).abs().max())
        del predictor
        scored = archive.selection("country", code).features(ids, device)
        np.testing.assert_array_equal(scored.species_index, ids)
        for col in ("F", "R"):
            frame[col] = scored[col].astype(np.float32)
            results[col] = float((frame[col] - expected[col]).abs().max())
            np.testing.assert_allclose(frame[col], expected[col], rtol=0, atol=2e-6)
        frame[expected.columns].to_parquet(folder / f"{code}.parquet", index=False)
        checks.append(dict(country=code, n=len(ids), maximum_absolute_errors=results))
        print(code, len(ids), results, flush=True)
        write_json(folder / "comparison.json", checks)
    return checks
