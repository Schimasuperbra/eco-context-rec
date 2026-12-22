"""Build the fixed hierarchical vocabulary and presence corpus from sPlotOpen, GBIF, FIA and NEON. Use the recovered cleaning and name-normalisation code with the frozen taxonomy cache."""
from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd

from .config import OUT, SPECIES_MIN_OCC
from .loaders import LOADERS
from .phylogeny import build_taxonomic_ids, export_id_maps


def _mem_gb(df):
    return df.memory_usage(deep=True).sum() / 1000000000.0


def _attach_accepted_lean(long, cache_path=None):
    """Resolve source names against the fixed cache before combining rare entries."""
    import json

    from .config import CACHE
    from .taxonomy import _clean_name

    cache_path = cache_path or CACHE / "name_resolution.json"
    cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
    (sp_map, gen_map, fam_map) = ({}, {}, {})
    for (raw, rec) in cache.items():
        key = _clean_name(raw)
        if rec.get("rank") == "SPECIES" and rec.get("matchType") != "NONE" and rec.get("accepted"):
            sp_map[key] = rec["accepted"]
            gen_map[key] = rec.get("genus")
            fam_map[key] = rec.get("family")
    print(f"Species mappings {len(sp_map):,}")
    clean = long["species_raw"].map(_clean_name)
    long["species"] = clean.map(sp_map)
    long["genus"] = clean.map(gen_map)
    long["family"] = clean.map(fam_map)
    del clean
    gc.collect()
    n0 = len(long)
    long.dropna(subset=["species"], inplace=True)
    print(f"Species-level records {len(long):,}/{n0:,}")
    return long


def main(sources=("splot", "gbif", "fia", "neon")) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    parts = []
    for s in sources:
        df = LOADERS[s]()
        print(f"{s} {len(df):,} records")
        parts.append(df)
    if not parts:
        raise ValueError("No sources loaded")
    long = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()
    print(f"Combined {len(long):,} records")
    long = _attach_accepted_lean(long)
    drop_cols = [c for c in ("species_raw", "date") if c in long.columns]
    long.drop(columns=drop_cols, inplace=True)
    for col in ("species", "genus", "family", "source", "abundance_type", "status", "plot_id"):
        if col in long.columns:
            long[col] = long[col].astype("category")
    gc.collect()
    print(f"Memory use {_mem_gb(long):.1f} GB")
    occ = long.groupby("species", observed=True).size().rename("occ_count")
    rare = set(occ[occ < SPECIES_MIN_OCC].index)
    sp_genus = (
        long[["species", "genus"]]
        .drop_duplicates("species")
        .set_index("species")["genus"]
        .to_dict()
    )

    def _token(sp):
        if sp in rare:
            g = sp_genus.get(sp, "Unknown")
            return (g if pd.notna(g) else "Unknown") + " sp."
        return sp

    token_map = {sp: _token(sp) for sp in occ.index}
    long["species_token"] = long["species"].map(token_map).astype("category")
    print(f"Collapsed {len(rare):,} rare species to genus entries")
    tok_occ = (
        long.groupby("species_token", observed=True)
        .size()
        .rename("occ_count")
        .reset_index()
        .rename(columns={"species_token": "species"})
    )
    sp_family = (
        long[["species", "family"]]
        .drop_duplicates("species")
        .set_index("species")["family"]
        .to_dict()
    )
    (tok_genus, tok_family) = ({}, {})
    for (sp, tok) in token_map.items():
        if tok not in tok_genus:
            tok_genus[tok] = sp_genus.get(sp, "Unknown")
            tok_family[tok] = sp_family.get(sp, "Unknown")
    tok_occ["genus"] = tok_occ["species"].map(tok_genus).fillna("Unknown")
    tok_occ["family"] = tok_occ["species"].map(tok_family).fillna("Unknown")
    tok_occ["rarity"] = 1.0 / np.sqrt(tok_occ["occ_count"].clip(lower=1))
    vocab = build_taxonomic_ids(tok_occ)
    vocab = vocab.sort_values("species_id").reset_index(drop=True)
    print(f"Vocabulary size {len(vocab):,}")
    sid = vocab.set_index("species")["species_id"].to_dict()
    long["species_id"] = long["species_token"].map(sid)
    long.dropna(subset=["species_id"], inplace=True)
    long["species_id"] = long["species_id"].astype(np.int32)
    long.drop(
        columns=["species_token", "species", "genus", "family"], inplace=True, errors="ignore"
    )
    gc.collect()
    print(f"Mapped records {len(long):,}")
    comm_cols = [
        "plot_id",
        "source",
        "lon",
        "lat",
        "year",
        "plot_area_m2",
        "species_id",
        "abundance",
        "abundance_type",
    ]
    keep = [c for c in comm_cols if c in long.columns]
    long = long[keep]
    long["presence"] = np.int8(1)
    vocab.to_parquet(OUT / "vocab.parquet")
    long.to_parquet(OUT / "communities.parquet")
    export_id_maps(vocab, OUT / "id_maps.json")
    print(f"Saved {len(vocab):,} entries and {len(long):,} records")
    for src in ("splot", "fia", "neon", "gbif"):
        sub = long[long["source"] == src] if "source" in long.columns else pd.DataFrame()
        if len(sub):
            area = sub["plot_area_m2"].notna().mean() if "plot_area_m2" in sub else 0
            print(f"{src} records {len(sub):,}, area coverage {area:.0%}")
