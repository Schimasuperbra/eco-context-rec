"""Internal CV chooses the scoring rule; the chosen rule is refitted on ALL rows.

There is deliberately no outer test split, paper tier, spatial holdout, or
validation claim here. Internal objective values are tuning diagnostics only.
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler

from .common import (
    code,
    file_hash,
    json_read,
    new_output,
    normalise_name,
    read_table,
    unique_pairs,
    write_csv,
    write_json,
)
from .design import NEW_FEATURES, families_for
from .recipient_cv import PROTOCOL, weighted_objectives, whole_recipient_plan

FEATURES = dict(NEW_FEATURES)
FAMILY_ORDER = {
    "direction": -1,
    "linear": 0,
    "elastic": 1,
    "interaction": 2,
    "spline": 3,
    "hist": 4,
}
ALIASES = {
    "key": "species",
    "iso3": "recipient",
    "unit": "recipient",
    "region": "recipient",
    "fit": "local_fit",
    "analogue": "nearest_resident_similarity",
    "gap": "vacancy",
    "n_sites": "n_plots",
    "invasive": "label",
    "y": "label",
}


def canonical_training(path):
    d = read_table(path)
    for (old, new) in ALIASES.items():
        if old in d and new not in d:
            d = d.rename(columns={old: new})
    needed = {"species", "recipient", "label"}
    if not needed.issubset(d):
        raise ValueError(f"Training table needs {sorted(needed)}; found {list(d.columns)}")
    d["species"] = d.species.map(normalise_name)
    d["recipient"] = d.recipient.map(code)
    if (d.species == "").any() or (d.recipient == "").any():
        raise ValueError("Training identifiers cannot be empty.")
    for col in ["local_fit", "nearest_resident_similarity", "vacancy"]:
        if col in d:
            d[col] = pd.to_numeric(d[col], errors="coerce")
    if {"local_fit", "nearest_resident_similarity"}.issubset(d):
        gap = d.local_fit - d.nearest_resident_similarity
        if "vacancy" in d:
            ok = d.vacancy.notna() & gap.notna()
            if not np.allclose(d.loc[ok, "vacancy"], gap[ok], atol=2e-06, rtol=1e-06):
                raise ValueError(
                    "vacancy is inconsistent with local_fit - nearest_resident_similarity."
                )
        d["vacancy"] = gap
    lut = {
        "true": 1,
        "false": 0,
        "1": 1,
        "0": 0,
        "1.0": 1,
        "0.0": 0,
        "invasive": 1,
        "notinvasive": 0,
        "not_invasive": 0,
    }
    labels = d.label.astype(str).str.lower().str.strip().map(lut)
    if labels.isna().any():
        raise ValueError(
            "label must be an explicit binary assessment (0/1); unassessed rows are not negatives."
        )
    d["label"] = labels.astype(int)
    unique_pairs(d, ["species", "recipient"])
    return d


def tuning_folds(d, requested=5, repeats=1, group="species", seed=0, *, whole_recipients=False):
    """Return feasible internal folds; never silently fall back to row splitting."""
    if requested < 2 or repeats < 1:
        raise ValueError("Internal CV needs at least two folds and one repeat.")
    if group not in {"none", "species", "recipient", "country"}:
        raise ValueError("cv-group must be none, species, recipient or country.")
    if group == "country":
        groups = (
            d["country"].astype(str).to_numpy()
            if "country" in d
            else d.recipient.str.split(".").str[0].to_numpy()
        )
    elif group != "none":
        groups = d[group].astype(str).to_numpy()
    else:
        groups = None
    if whole_recipients and group not in {"country", "recipient"}:
        raise ValueError(
            "macro_auc selection requires complete recipient lists; use cv-group country or recipient."
        )
    y = d.label.to_numpy()
    max_n = min(requested, int(np.bincount(y, minlength=2).min()))
    if groups is not None:
        max_n = min(max_n, len(set(groups[y == 0])), len(set(groups[y == 1])))
    if whole_recipients:
        sizes = d.groupby("recipient").label.nunique()
        supported = set(sizes.index[sizes == 2])
        supported_groups = set(groups[d.recipient.isin(supported).to_numpy()])
        max_n = min(max_n, len(supported_groups))
    for n_splits in range(max_n, 1, -1):
        result = []
        rows = []
        seeds = []
        success = True
        for repeat in range(repeats):
            found = False
            for attempt in range(20):
                rs = seed + repeat * 101 + attempt
                if groups is None:
                    cv = StratifiedKFold(n_splits, shuffle=True, random_state=rs)
                    splits = list(cv.split(np.zeros((len(y), 1)), y))
                else:
                    cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=rs)
                    splits = list(cv.split(np.zeros((len(y), 1)), y, groups))
                if all(
                    (len(np.unique(y[a])) == 2 and len(np.unique(y[b])) == 2 for (a, b) in splits)
                ):
                    if whole_recipients:
                        try:
                            whole_recipient_plan(d, splits)
                        except ValueError:
                            continue
                    found = True
                    break
            if not found:
                success = False
                break
            seeds.append(rs)
            for (f, (train, hold)) in enumerate(splits):
                if groups is not None and set(groups[train]) & set(groups[hold]):
                    raise AssertionError("Group overlap in internal fold.")
                result.append((train, hold))
                rows.extend(
                    (
                        {
                            "row_id": int(i),
                            "repeat": repeat,
                            "internal_fold": f,
                            "group": str(groups[i]) if groups is not None else "",
                        }
                        for i in hold
                    )
                )
        if success:
            return (
                result,
                pd.DataFrame(rows),
                {
                    "requested_folds": requested,
                    "used_folds": n_splits,
                    "repeats": repeats,
                    "group": group,
                    "seeds": seeds,
                    "role": "weight and complexity selection only",
                },
            )
    raise ValueError(
        "Cannot form two internal folds containing both labels without breaking the chosen grouping."
    )


def candidate_grids(families, budget="standard", seed=0):
    """Regularised linear weights, nonlinear weights, interactions and boosting."""
    C = [0.1, 1.0] if budget == "quick" else [0.03, 0.3, 3.0, 30.0]
    for family in families:
        clf = LogisticRegression(C=1.0, max_iter=4000, solver="lbfgs", random_state=seed)
        if family == "linear":
            yield (family, Pipeline([("scale", StandardScaler()), ("model", clf)]), {"model__C": C})
        elif family == "elastic":
            import sklearn

            (major, minor) = map(int, sklearn.__version__.split(".")[:2])
            kw = {} if (major, minor) >= (1, 8) else {"penalty": "elasticnet"}
            model = LogisticRegression(
                solver="saga", l1_ratio=0.5, max_iter=8000, random_state=seed, **kw
            )
            yield (
                family,
                Pipeline([("scale", StandardScaler()), ("model", model)]),
                {"model__C": C, "model__l1_ratio": [0.5] if budget == "quick" else [0.1, 0.5, 0.9]},
            )
        elif family == "interaction":
            yield (
                family,
                Pipeline(
                    [
                        ("expand", PolynomialFeatures(degree=2, include_bias=False)),
                        ("scale", StandardScaler()),
                        ("model", clf),
                    ]
                ),
                {"model__C": C},
            )
        elif family == "spline":
            yield (
                family,
                Pipeline(
                    [
                        (
                            "expand",
                            SplineTransformer(
                                degree=3, n_knots=4, include_bias=False, extrapolation="linear"
                            ),
                        ),
                        ("scale", StandardScaler()),
                        ("model", clf),
                    ]
                ),
                {"model__C": C, "expand__n_knots": [3] if budget == "quick" else [3, 5]},
            )
        elif family == "hist":
            yield (
                family,
                Pipeline(
                    [
                        (
                            "model",
                            HistGradientBoostingClassifier(
                                early_stopping=False, learning_rate=0.05, random_state=seed
                            ),
                        )
                    ]
                ),
                {
                    "model__max_iter": [80] if budget == "quick" else [100, 200],
                    "model__max_leaf_nodes": [7] if budget == "quick" else [7, 15],
                    "model__min_samples_leaf": [15],
                    "model__l2_regularization": [1.0] if budget == "quick" else [1.0, 10.0],
                },
            )
        else:
            raise ValueError(f"Unknown model family {family!r}")


class RecipientAUCScorer:
    """Inner selection objective on held-out rows, within recipients only.

    DataFrame indices carry recipient identifiers to the scorer, not the model.
    No labels are stored in this object and no global-AUC fallback is used.
    """

    def __init__(self, recipients):
        self.recipients = recipients.copy()

    def __call__(self, estimator, X, y):
        r = self.recipients.loc[X.index].to_numpy()
        score = estimator_scores(estimator, X)
        y = np.asarray(y)
        values = [
            roc_auc_score(y[r == u], score[r == u])
            for u in pd.unique(r)
            if len(np.unique(y[r == u])) == 2
        ]
        if not values:
            raise ValueError(
                "Inner fold has no recipient with both labels; use --inner-group country or fewer folds."
            )
        return float(np.mean(values))


def estimator_scores(estimator, X):
    """Raw scores for direction rankers; classifier probabilities otherwise.

    Raw direction scores avoid sigmoid saturation and are not probabilities.
    Legacy logistic/nonlinear artifacts keep their existing score convention.
    """
    model = getattr(estimator, "named_steps", {}).get("model")
    if getattr(model, "score_kind", None) == "linear_direction":
        return np.asarray(estimator.decision_function(X), dtype=float)
    return np.asarray(estimator.predict_proba(X)[:, 1], dtype=float)


def _estimator_input(estimator, x, features):
    return pd.DataFrame(x, columns=features) if hasattr(estimator, "feature_names_in_") else x


def export_explanation(artifact, d, dest):
    est = artifact["estimator"]
    features = artifact["features"]
    model = est.named_steps["model"]
    names = np.asarray(features, dtype=object)
    if "expand" in est.named_steps:
        names = est.named_steps["expand"].get_feature_names_out(features)
    if getattr(model, "score_kind", None) == "linear_direction":
        raw_co = model.coef_[0]
        scaled_co = raw_co * model.training_scale_
        write_csv(
            dest / f"{artifact['variant']}_weights.csv",
            pd.DataFrame(
                {
                    "term": names,
                    "coefficient_scaled": scaled_co,
                    "coefficient_before_scaling": raw_co,
                    "coefficient_semantics": "linear ranking direction; not log-odds",
                    "normalisation": "max_abs_raw_weight_1",
                }
            ),
        )
        write_json(
            dest / f"{artifact['variant']}_equation.json",
            {
                "scaled_intercept": float(np.dot(raw_co, model.training_mean_)),
                "unscaled_intercept": 0.0,
                "terms": list(names),
                "coefficients_before_scaling": raw_co.tolist(),
                "coefficients_scaled": scaled_co.tolist(),
                "training_mean": model.training_mean_.tolist(),
                "training_scale": model.training_scale_.tolist(),
                "score_kind": "linear_direction",
                "score_link": "identity",
                "normalisation": "max_abs_raw_weight_1",
                "has_constant_raw_feature_weights": True,
                "interpretation": "Raw linear ranking score selected by inner within-recipient AUC. Not a logit, probability, or causal coefficient. Intercept fixed at zero because rankings do not identify it.",
            },
        )
    elif hasattr(model, "coef_"):
        co = model.coef_[0]
        scale = est.named_steps.get("scale")
        raw_co = co / scale.scale_ if scale is not None else co
        raw_intercept = (
            float(model.intercept_[0] - np.dot(raw_co, scale.mean_))
            if scale is not None
            else float(model.intercept_[0])
        )
        w = pd.DataFrame(
            {
                "term": names,
                "coefficient_scaled": co,
                "coefficient_before_scaling": raw_co,
                "absolute_coefficient_fraction_not_causal_importance": np.abs(co)
                / max(float(np.abs(co).sum()), 1e-12),
            }
        )
        write_csv(dest / f"{artifact['variant']}_weights.csv", w)
        write_json(
            dest / f"{artifact['variant']}_equation.json",
            {
                "scaled_intercept": float(model.intercept_[0]),
                "unscaled_intercept": raw_intercept,
                "terms": list(names),
                "coefficients_before_scaling": raw_co.tolist(),
                "interpretation": "log-odds in the fitted assessment sample; expanded terms for interaction/spline models",
                "has_constant_raw_feature_weights": artifact["family"] in {"linear", "elastic"},
            },
        )
    X = d[features].to_numpy(float)
    med = np.median(X, axis=0)
    curves = []
    for (j, name) in enumerate(features):
        grid = np.linspace(*np.quantile(X[:, j], [0.01, 0.99]), 41)
        test = np.repeat(med[None], len(grid), axis=0)
        test[:, j] = grid
        values = estimator_scores(est, _estimator_input(est, test, features))
        curves.extend(
            (
                {
                    "feature": name,
                    "value": v,
                    "conditional_score": s,
                    "other_features": "training medians",
                }
                for (v, s) in zip(grid, values)
            )
        )
    write_csv(dest / f"{artifact['variant']}_response_curves.csv", pd.DataFrame(curves))


def tune(
    *,
    training_table,
    out,
    variants=("fr_linear", "fr_nonlinear"),
    families=("linear", "elastic", "interaction", "spline", "hist"),
    cv=5,
    repeats=1,
    cv_group=None,
    metric=None,
    seed=0,
    budget="standard",
    n_jobs=1,
    selection="best",
    overwrite=False,
):
    """Tune both variants on the same rows/folds; refit each winner on all rows."""
    direct_variants = [v for v in variants if v.endswith("_linear")]
    if metric is None:
        metric = "macro_auc" if direct_variants else "roc_auc"
    if direct_variants and metric != "macro_auc":
        raise ValueError(
            "Explicit linear direction search requires --metric macro_auc (within-recipient AUC). Legacy simple/full modes retain their original objectives."
        )
    if metric not in {"roc_auc", "average_precision", "neg_log_loss", "macro_auc"}:
        raise ValueError("Unsupported tuning objective.")
    if cv_group is None:
        cv_group = "country" if metric == "macro_auc" else "species"
    if metric == "macro_auc" and cv_group not in {"country", "recipient"}:
        raise ValueError(
            "macro_auc weight selection requires whole recipients; use --cv-group country or recipient."
        )
    if selection not in {"best", "one-se"}:
        raise ValueError("selection must be best or one-se.")
    if budget not in {"quick", "standard"} or not families or (not variants):
        raise ValueError("Specify a search budget, model families and variants.")
    for v in variants:
        if v not in FEATURES:
            raise ValueError(f"Unknown feature variant: {v}")
    dest = new_output(out, overwrite)
    d0 = canonical_training(training_table)
    cols = sorted(set((c for v in variants for c in FEATURES[v])))
    if not set(cols).issubset(d0):
        raise ValueError(f"Training table is missing {sorted(set(cols) - set(d0))}")
    valid = np.isfinite(d0[cols].to_numpy(float)).all(axis=1)
    d = d0.loc[valid].reset_index(drop=True)
    write_csv(dest / "excluded_training_rows.csv", d0.loc[~valid])
    if len(d) < 8 or d.label.nunique() != 2:
        raise ValueError("Need at least eight finite rows with both explicitly assessed labels.")
    (folds, fold_table, fold_meta) = tuning_folds(
        d, cv, repeats, cv_group, seed, whole_recipients=metric == "macro_auc"
    )
    if metric == "macro_auc":
        (split_weights, support, recipients, selection_protocol) = whole_recipient_plan(d, folds)
        write_csv(dest / "internal_recipient_support.csv", support)
        write_csv(dest / "internal_recipient_coverage.csv", recipients)
        write_json(dest / "internal_selection_protocol.json", selection_protocol)
        fold_meta["selection_protocol"] = selection_protocol
    else:
        split_weights = np.ones(len(folds))
    fold_table = fold_table.merge(
        d[["species", "recipient"]].reset_index(names="row_id"), on="row_id"
    )
    write_csv(dest / "internal_tuning_folds.csv", fold_table)
    sidecar = Path(str(training_table) + ".metadata.json")
    contract = json_read(sidecar) if sidecar.exists() else {"unbound_external_table": True}
    y = d.label.to_numpy()
    report = []
    winners = []
    artifacts = {}
    for variant in variants:
        if variant.endswith("_linear"):
            from .direction_search import LinearDirectionScore, search_directions

            families_for(variant, families)
            features = FEATURES[variant]
            print(
                f"Internal direction search: {variant} (signed original-scale weights, macro_auc)",
                flush=True,
            )
            seed_directions = []
            for (name, prior) in artifacts.items():
                if (
                    prior.get("family") == "direction"
                    and len(prior["features"]) < len(features)
                    and set(prior["features"]).issubset(features)
                ):
                    embedded = np.zeros(len(features))
                    for (f, w) in zip(prior["features"], prior["parameters"]["weights_raw"]):
                        embedded[features.index(f)] = w
                    seed_directions.append((name, embedded))
            (weights, candidates, search_meta) = search_directions(
                d,
                features,
                folds,
                budget=budget,
                n_jobs=n_jobs,
                selection=selection,
                extra_directions=seed_directions,
            )
            write_csv(dest / f"{variant}_direction_search.csv.gz", candidates)
            write_json(dest / f"{variant}_direction_search.json", search_meta)
            X = d[features].astype(float)
            estimator = Pipeline([("model", LinearDirectionScore(tuple(weights)))])
            estimator.fit(X, y)
            params = {
                "weights_raw": weights.tolist(),
                "intercept": 0.0,
                "normalisation": "max_abs_raw_weight_1",
                "search_budget": budget,
                "search_version": search_meta["search_version"],
            }
            artifact = {
                "schema_version": 1,
                "variant": variant,
                "family": "direction",
                "features": features,
                "parameters": params,
                "estimator": estimator,
                "feature_contract": contract,
                "n_refit_rows": len(d),
                "n_refit_positive": int(y.sum()),
                "score_kind": "linear_direction",
                "score_semantics": "linear ranking score; identity link; not a probability or log-odds",
                "direction_search": search_meta,
            }
            artifacts[variant] = artifact
            export_explanation(artifact, d, dest)
            report.append(
                {
                    "variant": variant,
                    "family": "direction",
                    "candidate_id": search_meta["candidate_id"],
                    "parameters": json.dumps(params, sort_keys=True),
                    "internal_objective_mean": search_meta["selected_inner_mean"],
                    "internal_objective_sd": search_meta["selected_inner_sd"],
                    "objective": "macro_auc",
                    "n_inner_splits": len(folds),
                    "n_valid_inner_splits": len(folds),
                    "warnings": "",
                    "purpose": "parameter_selection_only",
                    "n_searched_candidates": len(candidates),
                    "candidate_audit_file": f"{variant}_direction_search.csv.gz",
                }
            )
            winners.append(
                {
                    "variant": variant,
                    "family": "direction",
                    "parameters": params,
                    "internal_objective_mean": search_meta["selected_inner_mean"],
                    "internal_objective_sd": search_meta["selected_inner_sd"],
                    "n_refit_rows": len(d),
                    "features": features,
                }
            )
            continue
        X = (
            d[FEATURES[variant]].astype(float)
            if metric == "macro_auc"
            else d[FEATURES[variant]].to_numpy(float)
        )
        scorer = RecipientAUCScorer(d.recipient) if metric == "macro_auc" else metric
        searches = {}
        for (family, pipe, grid) in candidate_grids(families_for(variant, families), budget, seed):
            print(f"Internal tuning: {variant}/{family}", flush=True)
            search = GridSearchCV(
                pipe,
                grid,
                scoring=scorer,
                cv=folds,
                refit=False,
                n_jobs=n_jobs,
                error_score=np.nan,
                return_train_score=False,
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                search.fit(X, y)
            results = search.cv_results_
            candidate_scores = np.column_stack(
                [results[f"split{j}_test_score"] for j in range(len(folds))]
            )
            (objective_mean, objective_sd) = weighted_objectives(candidate_scores, split_weights)
            searches[family] = (pipe, results)
            warning_types = sorted({type(w.message).__name__ for w in caught})
            for (i, params) in enumerate(results["params"]):
                mean = float(objective_mean[i])
                std = float(objective_sd[i])
                report.append(
                    {
                        "variant": variant,
                        "family": family,
                        "candidate_id": i,
                        "parameters": json.dumps(params, sort_keys=True),
                        "internal_objective_mean": mean,
                        "internal_objective_sd": std,
                        "objective": metric,
                        "n_inner_splits": len(folds),
                        "warnings": ";".join(warning_types),
                        "n_valid_inner_splits": int(
                            sum(
                                (
                                    np.isfinite(results[f"split{j}_test_score"][i])
                                    for j in range(len(folds))
                                )
                            )
                        ),
                        "purpose": "parameter_selection_only",
                        "aggregation": PROTOCOL if metric == "macro_auc" else "mean_fold_score",
                        "equal_fold_mean_diagnostic_only": float(results["mean_test_score"][i]),
                        **{
                            f"split{j}_test_score": float(results[f"split{j}_test_score"][i])
                            for j in range(len(folds))
                        },
                    }
                )
        part = pd.DataFrame([r for r in report if r["variant"] == variant])
        part = part[np.isfinite(part.internal_objective_mean)].copy()
        if part.empty:
            raise ValueError(f"All tuning candidates failed for {variant}.")
        best_score_row = part.sort_values("internal_objective_mean", ascending=False).iloc[0]
        threshold = float(best_score_row.internal_objective_mean)
        if selection == "one-se":
            threshold -= float(best_score_row.internal_objective_sd) / math.sqrt(len(folds))
        eligible = part[part.internal_objective_mean >= threshold - 1e-12].copy()
        eligible["complexity"] = eligible.family.map(FAMILY_ORDER)
        chosen = eligible.sort_values(
            ["complexity", "internal_objective_mean", "candidate_id"], ascending=[True, False, True]
        ).iloc[0]
        family = str(chosen.family)
        params = json.loads(chosen.parameters)
        estimator = clone(searches[family][0]).set_params(**params)
        estimator.fit(X, y)
        if not np.isfinite(estimator.predict_proba(X)).all():
            raise ValueError(f"Final {variant}/{family} fit produced non-finite scores.")
        artifact = {
            "schema_version": 1,
            "variant": variant,
            "family": family,
            "features": FEATURES[variant],
            "parameters": params,
            "estimator": estimator,
            "feature_contract": contract,
            "n_refit_rows": len(d),
            "n_refit_positive": int(y.sum()),
            "score_semantics": "relative propensity for recorded invasive designation; not calibrated invasion probability",
        }
        artifacts[variant] = artifact
        export_explanation(artifact, d, dest)
        winners.append(
            {
                "variant": variant,
                "family": family,
                "parameters": params,
                "internal_objective_mean": float(chosen.internal_objective_mean),
                "internal_objective_sd": float(chosen.internal_objective_sd),
                "n_refit_rows": len(d),
                "features": FEATURES[variant],
            }
        )
    winner = sorted(
        winners,
        key=lambda r: (
            -r["internal_objective_mean"],
            len(r["features"]),
            FAMILY_ORDER[r["family"]],
        ),
    )[0]
    write_csv(dest / "internal_tuning.csv", pd.DataFrame(report))
    import scipy
    import sklearn

    write_json(
        dest / "selection.json",
        {
            "recommended_variant": winner["variant"],
            "recommended_family": winner["family"],
            "selection_rule": selection,
            "objective": metric,
            "variants": winners,
            "cv": fold_meta,
            "training_table_sha256": file_hash(training_table),
            "n_supplied_rows": len(d0),
            "n_complete_rows": len(d),
            "n_excluded_missing_features": int((~valid).sum()),
            "seed": seed,
            "versions": {
                "sklearn": sklearn.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": scipy.__version__,
                "joblib": joblib.__version__,
            },
            "purpose": "Internal CV determines coefficients, regularisation and model complexity. Direction arms retain the selected raw weights without a subsequent logistic fit; classifier arms are refitted on all complete rows. No external validation claim.",
            "linear_backend": "explicit_signed_direction_search"
            if direct_variants
            else "legacy_pooled_classifier",
            "direction_variants": direct_variants,
            "feature_contract": contract,
        },
    )
    print(
        f"Selected {winner['variant']}/{winner['family']}; saved using all {len(d):,} supplied complete rows (direction weights are not re-optimised).",
        flush=True,
    )
    return artifacts
