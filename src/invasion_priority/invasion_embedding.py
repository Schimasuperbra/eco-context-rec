"""Optional invasion refit. Training pairs never cross recipient countries."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .common import file_hash, write_csv, write_json
from .models import tuning_folds
from .ranker import device_name
from .recipient_cv import whole_recipient_plan

VERSION = 1


def encode(frame, store, codes):
    positions = {u: i for (i, u) in enumerate(codes)}
    if not frame.species.isin(store.sp_pos).all() or not frame.recipient.isin(positions).all():
        raise ValueError("A common assessed row lacks an embedding or recipient centroid.")
    si = frame.species.map(store.sp_pos).to_numpy(np.int64)
    ri = frame.recipient.map(positions).to_numpy(np.int64)
    return (si, ri)


def loss_structure(labels, recipients):
    """Country-balanced BCE plus all explicit within-country BPR pairs.

    One-class countries contribute to BCE, but cannot supply BPR pairs.
    Unknown/unassessed species never enter either loss as negatives.
    """
    y = np.asarray(labels, int)
    r = np.asarray(recipients)
    if not len(y) or len(y) != len(r) or set(np.unique(y)) != {0, 1}:
        raise ValueError("Training needs explicit positive and negative assessments.")
    weights = np.zeros(len(y), np.float32)
    left = []
    right = []
    pw = []
    both = 0
    for country in np.unique(r):
        ix = np.flatnonzero(r == country)
        classes = np.unique(y[ix])
        for label in classes:
            jj = ix[y[ix] == label]
            weights[jj] = 1.0 / (len(np.unique(r)) * len(classes) * len(jj))
        (pos, neg) = (ix[y[ix] == 1], ix[y[ix] == 0])
        if len(pos) and len(neg):
            left.extend(np.repeat(pos, len(neg)).tolist())
            right.extend(np.tile(neg, len(pos)).tolist())
            pw.extend([1.0 / (len(pos) * len(neg))] * (len(pos) * len(neg)))
            both += 1
    if not both:
        raise ValueError("No country supplies both labels for within-country BPR.")
    return (
        weights,
        np.asarray(left, np.int64),
        np.asarray(right, np.int64),
        np.asarray(pw, np.float32) / both,
    )


def architecture(dim, params):
    return dict(
        d=int(dim), hidden=int(params["hidden"]), depth=2, dropout=0.15, d_clim=0, mode="embedding"
    )


def fit(frame, store, codes, C, M, params, seed, device, out=None):
    import torch
    from run_ranker import build_ranker

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    dev = device_name(device)
    (si, ri) = encode(frame, store, codes)
    (weights, pos, neg, pair_w) = loss_structure(frame.label, frame.recipient)
    model = build_ranker(torch, **architecture(store.S.shape[1], params)).to(dev)
    optimiser = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=params["weight_decay"])
    X = torch.as_tensor(np.array(store.S[si]), device=dev)
    rt = torch.as_tensor(ri, device=dev)
    ct = torch.as_tensor(C, device=dev)
    mt = torch.as_tensor(M, device=dev)
    yt = torch.as_tensor(frame.label.to_numpy(np.float32), device=dev)
    wt = torch.as_tensor(weights, device=dev)
    ip = torch.as_tensor(pos, device=dev)
    jn = torch.as_tensor(neg, device=dev)
    pwt = torch.as_tensor(pair_w, device=dev)
    history = []
    for ep in range(int(params["epochs"])):
        model.train()
        optimiser.zero_grad(set_to_none=True)
        score = torch.cat(
            [
                model(X[i : i + 128], ct[rt[i : i + 128]], mt[rt[i : i + 128]])
                for i in range(0, len(frame), 128)
            ]
        )
        bpr = (-torch.nn.functional.logsigmoid(score[ip] - score[jn]) * pwt).sum()
        bce = (
            torch.nn.functional.binary_cross_entropy_with_logits(score, yt, reduction="none") * wt
        ).sum()
        loss = bpr + 0.25 * bce
        if not torch.isfinite(loss):
            raise ValueError("Non-finite invasion embedding training loss.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimiser.step()
        history.append(
            dict(
                epoch=ep + 1,
                bpr=float(bpr.detach()),
                balanced_bce=float(bce.detach()),
                loss=float(loss.detach()),
            )
        )
    model.eval()
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(
            {k: v.detach().cpu() for (k, v) in model.state_dict().items()}, out / "ranker_state.pt"
        )
        write_csv(out / "training_history.csv", pd.DataFrame(history))
        write_csv(out / "training_labels.csv", frame[["species", "recipient", "country", "label"]])
        write_json(
            out / "metadata.json",
            dict(
                version=VERSION,
                kind="GISD_invasion_embedding_recommender",
                target="explicit_alien_invasive_vs_explicit_alien_not_invasive",
                inputs=["species_embedding", "recipient_community_centroids"],
                network_features=["s", "attention(s,centroids)", "s-r", "s*r"],
                uses_ecological_indicators=False,
                naturalisation_weights_used=False,
                species_embeddings_frozen=True,
                store_id=store.metadata["store_id"],
                architecture=architecture(store.S.shape[1], params),
                parameters=params,
                seed=seed,
                n_rows=len(frame),
                n_positive=int(frame.label.sum()),
                n_negative=int((frame.label == 0).sum()),
                n_countries=int(frame.recipient.nunique()),
                n_bpr_pairs=len(pos),
                n_bpr_countries=int(frame.groupby("recipient").label.nunique().eq(2).sum()),
                loss="equal-country within-country BPR + 0.25 * equal-country class-balanced BCE",
                unassessed_as_negative=False,
                score_semantics="uncalibrated ranking score",
                checkpoint_sha256=file_hash(out / "ranker_state.pt"),
            ),
        )
    return model


def predict(model, store, codes, C, M, frame, device, batch_size=128):
    import torch

    (si, ri) = encode(frame, store, codes)
    dev = device_name(device)
    ct = torch.as_tensor(C, device=dev)
    mt = torch.as_tensor(M, device=dev)
    result = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(frame), batch_size):
            ids = si[start : start + batch_size]
            rr = torch.as_tensor(ri[start : start + batch_size], device=dev)
            x = torch.as_tensor(np.array(store.S[ids]), device=dev)
            result.append(model(x, ct[rr], mt[rr]).cpu().numpy())
    scores = np.concatenate(result) if result else np.array([], float)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite embedding predictions.")
    return scores


def tune(
    frame, store, codes, C, M, out, seed=0, cv=5, budget="standard", device="auto", smoke=False
):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (folds, assign, meta) = tuning_folds(frame, cv, 1, "country", seed, whole_recipients=True)
    whole_recipient_plan(frame, folds)
    write_csv(
        out / "inner_assignments.csv",
        assign.merge(frame[["species", "recipient"]].reset_index(names="row_id"), on="row_id"),
    )
    configs = (
        [dict(hidden=16, epochs=2, weight_decay=0.01)]
        if smoke
        else [
            dict(hidden=h, epochs=e, weight_decay=w)
            for h in (64, 128)
            for e in (40, 100)
            for w in ((0.001, 0.01) if budget == "standard" else (0.01,))
        ]
    )
    rows = []
    best = None
    for (j, params) in enumerate(configs):
        values = []
        for (f, (tr, te)) in enumerate(folds):
            (train, test) = (
                frame.iloc[tr].reset_index(drop=True),
                frame.iloc[te].reset_index(drop=True),
            )
            assert not set(train.country) & set(test.country)
            model = fit(train, store, codes, C, M, params, seed + f, device)
            score = predict(model, store, codes, C, M, test, device)
            for (country, ix) in test.groupby("recipient").indices.items():
                if test.label.iloc[ix].nunique() == 2:
                    value = float(roc_auc_score(test.label.iloc[ix], score[ix]))
                    values.append(value)
                    rows.append(dict(config=j, inner_fold=f, country=country, auc=value, **params))
            del model
        objective = float(np.mean(values))
        if best is None or objective > best[0] + 1e-12:
            best = (objective, params)
        print(
            f"[invasion embedding tuning] {j + 1}/{len(configs)} mean country AUC={objective:.4f}",
            flush=True,
        )
    write_csv(out / "inner_metrics.csv", pd.DataFrame(rows))
    write_json(
        out / "selection.json",
        dict(
            parameters=best[1],
            internal_country_auc=best[0],
            folds=meta,
            selected_without_outer_test_labels=True,
            smoke_only=smoke,
            budget=budget,
        ),
    )
    return fit(frame, store, codes, C, M, best[1], seed, device, out)
