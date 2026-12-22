"""Integer identifiers for the three taxonomic levels."""
from __future__ import annotations

import json

import pandas as pd


def build_taxonomic_ids(vocab: pd.DataFrame) -> pd.DataFrame:
    """Encode levels as consecutive categorical codes."""
    vocab = vocab.copy()
    for level in ("family", "genus", "species"):
        cats = vocab[level].astype("category")
        vocab[f"{level}_id"] = cats.cat.codes
    for col in ("family_id", "genus_id"):
        if (vocab[col] == -1).any():
            new_id = int(vocab[col].max()) + 1
            n_missing = int((vocab[col] == -1).sum())
            vocab.loc[vocab[col] == -1, col] = new_id
            print(f"Grouped {n_missing} missing {col} values under {new_id}")
    return vocab


def export_id_maps(vocab: pd.DataFrame, out_path) -> None:
    """Write the mapping needed for an out-of-sample vocabulary."""
    maps = {}
    for level in ("family", "genus"):
        maps[level] = (
            vocab[[level, f"{level}_id"]]
            .drop_duplicates()
            .set_index(level)[f"{level}_id"]
            .to_dict()
        )
    with open(out_path, "w", encoding="utf-8") as stream:
        json.dump(maps, stream, ensure_ascii=False)
