"""Score two application targets with fixed weights and retained known records."""
import numpy as np
import pandas as pd
from application_status_revision import ApplicationStatusPolicy
from application_tools import (
    Scorer,
    _pair_overlap_arrays,
    eligibility,
    map_rank,
    strict_status_lookup,
)
from full_candidate_metrics import evaluate_scores, shortlist
from geometry import validate_codes
from invasion_priority.common import country_members
from invasion_priority.workflow import StatusLookup
from runtime import DATA, output, reference, sha256, write_json
from vectors import definitions, load_network, named, network_vectors, vectors


def run(units=None, device="cpu", batch=0):
    out = output("application")
    archive = DATA / "application"
    all_names, E = vectors()
    ids = np.flatnonzero(named(all_names))
    rows = ids[np.argsort(all_names[ids])]
    names = all_names[rows]
    S = network_vectors(E)
    lookup = strict_status_lookup(definitions())
    policy = ApplicationStatusPolicy()
    coverage = pd.read_csv(archive / "coverage.csv")
    active = coverage.loc[coverage.all_known_eligible].sort_values("unit")
    if units:
        validate_codes(units, active.unit)
        active = active[active.unit.isin(units)]
    models = {}
    model_hashes = {}
    for target in ("naturalisation", "invasion"):
        path = DATA / "models/application" / target
        models[target] = load_network(path, device)
        model_hashes[target] = sha256(path / "ranker_state.pt")
    scorers = {}
    code_index = {}
    for corpus in ("baseline", "all_known"):
        with np.load(archive / f"{corpus}_centroids.npz") as z:
            code_index[corpus] = {str(v): i for i, v in enumerate(z["codes"])}
            for target, net in models.items():
                scorers[corpus, target] = Scorer(net, S, z["C"], z["mask"], device, batch=batch)
    maps = []
    tops = []
    curves = []
    within = []
    between = []
    for number, row in enumerate(active.itertuples(), 1):
        unit = row.unit
        annotations = lookup.annotate(names, unit)
        annotations = policy.join_synonym_records(lookup, StatusLookup.annotate, annotations, unit)
        annotations = policy.annotate(annotations, unit)
        allowed = eligibility(annotations).to_numpy(bool)
        payload = {}
        for corpus in ["all_known", "baseline"]:
            if unit not in code_index[corpus]:
                continue
            if corpus == "baseline" and str(row.baseline_eligible).lower() != "true":
                continue
            payload[corpus] = {
                target: scorers[(corpus, target)].score(code_index[corpus][unit], rows)
                for target in models
            }
            common_watch = allowed
            result = _pair_overlap_arrays(
                names,
                payload[corpus]["invasion"],
                payload[corpus]["naturalisation"],
                common_watch,
                common_watch,
                10,
            )
            within.append(
                dict(
                    corpus=corpus,
                    unit=unit,
                    method_a="invasion",
                    method_b="naturalisation",
                    **result,
                )
            )
        for target, scores in payload["all_known"].items():
            eligible_ids = np.flatnonzero(allowed)
            eligible_scores = scores[eligible_ids]
            eligible_names = names[eligible_ids]
            focal = np.flatnonzero(eligible_names == "lantana camara")
            fs = float(eligible_scores[focal[0]]) if len(focal) else np.nan
            rank, pct = map_rank(eligible_scores, fs) if len(focal) else (np.nan, np.nan)
            flags = annotations[annotations.species.eq("lantana camara")].iloc[0]
            maps.append(
                dict(
                    unit=unit,
                    country=row.country,
                    unit_source=row.unit_source,
                    method=target,
                    species="lantana camara",
                    n_candidates=len(eligible_ids),
                    score=fs,
                    rank_mid=rank,
                    ranking_percentile=pct,
                    focal_eligible=bool(len(focal)),
                    record_status=flags.record_status,
                    glonaf_naturalised_unit=bool(flags.glonaf_naturalised_unit),
                    gisd_invasive_country=bool(flags.gisd_invasive_country),
                    gisd_invasive_countries=";".join(
                        c
                        for c in country_members(unit)
                        if lookup.assessment.get(("lantana camara", c)) == "invasive"
                    ),
                    gbif_contexts=row.gbif_contexts,
                    all_known_contexts=row.all_known_contexts,
                )
            )
            for kind, mask in [("reference", allowed)]:
                ids = np.flatnonzero(mask)
                selected = ids[shortlist(scores[ids], names[ids], 10)]
                q = annotations.iloc[selected].copy()
                q["method"] = target
                q["list_type"] = kind
                q["rank"] = np.arange(1, len(q) + 1)
                q["score"] = scores[selected]
                q["full_pool_rank"] = [
                    map_rank(eligible_scores, float(v))[0] for v in scores[selected]
                ]
                q["ranking_percentile"] = [
                    map_rank(eligible_scores, float(v))[1] for v in scores[selected]
                ]
                tops.append(q)
            if unit == "AUS.VIC":
                truth = (
                    annotations.glonaf_naturalised_unit
                    if target == "naturalisation"
                    else annotations.gisd_invasive_country
                ).to_numpy(bool)[allowed]
                ks = (1, 3, 5, 10, 25, 50, 100, 250, 500, 1000, 5000, 10000)
                metrics, _ = evaluate_scores(eligible_scores, np.where(truth, 1, -1), ks=ks)
                curves.extend(
                    dict(
                        method=target,
                        k=metrics[f"k_used_{k}"],
                        recall=metrics[f"known_recall_at_{k}"],
                        random_recall=metrics[f"random_expected_recall_at_{k}"],
                        n_positive=int(truth.sum()),
                        n_candidates=len(truth),
                    )
                    for k in ks
                )
            if "baseline" in payload:
                watch = allowed
                result = _pair_overlap_arrays(
                    names, payload["baseline"][target], scores, watch, watch, 10
                )
                between.append(dict(unit=unit, method=target, **result))

        if number % 10 == 0 or number == len(active):
            print(f"Application {number}/{len(active)}, {unit}", flush=True)
    top = pd.concat(tops, ignore_index=True)
    top["register_group"] = np.select(
        [top.gisd_invasive_anywhere, top.glonaf_naturalised_anywhere],
        ["GISD invasive", "Other GloNAF naturalised"],
        default="Neither register",
    )
    series = [
        (top, "regional_top10_reference_lists", ["unit", "method", "rank"]),
        (pd.DataFrame(maps), "focal_species_global_map", ["unit", "method"]),
        (pd.DataFrame(curves), "example_recovery", ["method", "k"]),
        (pd.DataFrame(within), "method_agreement_per_region", ["unit", "corpus"]),
        (pd.DataFrame(between), "source_agreement_per_region", ["unit", "method"]),
    ]
    if not units or len(active) == int(coverage.all_known_eligible.sum()):
        series.extend(summaries(top, pd.DataFrame(within), pd.DataFrame(between)))
    results = {}
    for frame, stem, keys in series:
        if frame.empty:
            continue
        path = out / (stem + ".csv")
        frame.to_csv(path, index=False)
        results[stem] = check_application(path, keys, active.unit)
    write_json(
        out / "comparison.json",
        dict(models=model_hashes, units=active.unit.tolist(), tables=results),
    )
    return results


def summaries(top, within, between):
    def describe(frame):
        return dict(
            n_regions=len(frame),
            mean_top10_shared=frame.top10_shared.mean(),
            mean_top10_jaccard=frame.top10_jaccard.mean(),
            median_rank_spearman=frame.rank_spearman.median(),
        )

    method = pd.DataFrame([describe(within.loc[within.corpus.eq("all_known")])])
    source = pd.DataFrame([dict(method=k, **describe(g)) for k, g in between.groupby("method")])
    composition = (
        top.groupby(["method", "register_group"]).size().rename("n_positions").reset_index()
    )
    composition["percent"] = (
        100 * composition.n_positions / composition.groupby("method").n_positions.transform("sum")
    )
    return [
        (method, "method_agreement_summary", []),
        (source, "source_agreement_summary", ["method"]),
        (composition, "register_composition", ["method", "register_group"]),
    ]


def check_application(path, keys, units):
    expected = pd.read_csv(reference(path.name), float_precision="round_trip")
    actual = pd.read_csv(path, float_precision="round_trip")
    if "unit" in expected:
        expected = expected[expected.unit.isin(units)]
    if keys:
        expected = expected.sort_values(keys)
        actual = actual.sort_values(keys)
    actual = actual[expected.columns].reset_index(drop=True)
    expected = expected.reset_index(drop=True)
    if len(actual) != len(expected):
        raise AssertionError(f"Unexpected number of rows for {path.name}")
    changes = {}
    for col in actual:
        x = actual[col]
        y = expected[col]
        if x.dtype.kind in "fi" and y.dtype.kind in "fi":
            tol = 2e-5 if col == "score" else 1e-6 if col == "rank_spearman" else 1e-8
            bad = ~np.isclose(x, y, rtol=0, atol=tol, equal_nan=True)
        else:
            bad = (x != y) & ~(x.isna() & y.isna())
        if bad.any():
            changes[col] = int(bad.sum())
    print(path.name, len(actual), "rows, differences", changes)
    return dict(rows=len(actual), changed_fields=changes)
