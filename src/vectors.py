"""Alignment of the embedding vocabulary, network inputs and sparse memberships."""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pandas as pd
from runtime import DATA, read_json, sha256


def normalise(value):
    return re.sub(r"\s+", " ", str(value).replace("_", " ")).strip().lower()


@lru_cache(maxsize=1)
def vocabulary():
    labels = pd.read_parquet(DATA / "embeddings/index.parquet")
    if not np.array_equal(labels.species_id, np.arange(len(labels))):
        raise ValueError("Embedding rows must be in species_id order.")
    labels["key"] = labels.species.map(normalise)
    if not labels.key.is_unique:
        raise ValueError("Species names are not unique after normalisation.")
    return labels


def named(names):
    pattern = r"(?:^|\s)(?:sp|spp|unknown|unk|placeholder)(?:\.|\s|$)"
    return ~pd.Series(names).str.contains(pattern, case=False, regex=True).to_numpy()


def vectors(tier=1, family="full"):
    """Read the exact saved exports. Tier 3 uses geographically excluded training."""
    tag = "_ho" if tier == 3 else ""
    E = np.load(
        DATA / "embeddings" / f"species_embeddings_ctrl{tag}.npy", mmap_mode="r", allow_pickle=False
    )
    names = vocabulary().key.to_numpy(str)
    if E.shape != (len(names), 128):
        raise ValueError("Unexpected embedding shape.")
    if family == "environment":
        rows = pd.read_csv(DATA / "regional/environment/vocabulary.csv").species_index
        names, E = names[rows], E[rows]
    return names, E


def network_vectors(E):
    # The published rankers normalised a column-major DataFrame. Use the same
    # reduction order to avoid float32 tie changes near a screening threshold.
    x = np.asfortranarray(E, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def load_network(folder, device="cpu", stem="ranker_state"):
    import torch
    from run_ranker import build_ranker

    path = folder / (stem + ".pt")
    meta = read_json(folder / ("metadata.json" if stem == "ranker_state" else stem + ".json"))
    registry = read_json(DATA / "models/checkpoints.json")
    if sha256(path) != registry[path.relative_to(DATA).as_posix()]:
        raise ValueError(f"Checkpoint hash mismatch for {path.name}")
    net = build_ranker(torch, **meta["architecture"]).to(device)
    net.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
    net.requires_grad_(False)
    return net.eval()


def definitions():
    """Status controls used for application ranking, separate from evaluation labels."""
    from types import SimpleNamespace

    return SimpleNamespace(
        glonaf=pd.read_csv(DATA / "application/glonaf.csv", keep_default_na=False),
        gisd=pd.read_csv(DATA / "application/gisd.csv", keep_default_na=False),
        natives=pd.DataFrame(columns=["species", "unit"]),
    )
