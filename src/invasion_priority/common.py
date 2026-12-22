"""Small, explicit I/O helpers shared by the application pipeline."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    import csv
    import gzip

    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", errors="replace") as handle:
        sample = handle.read(16384)
    try:
        sep = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    return pd.read_csv(path, sep=sep, low_memory=False)


def normalise_name(value: Any) -> str:
    if pd.isna(value):
        return ""
    return re.sub("\\s+", " ", str(value).replace("_", " ").strip()).lower()


def code(value: Any) -> str:
    return "" if pd.isna(value) else str(value).strip().upper()


def column(df: pd.DataFrame, choices: tuple[str, ...], required: bool = True) -> str | None:
    lut = {str(c).lower(): c for c in df.columns}
    for choice in choices:
        if choice.lower() in lut:
            return lut[choice.lower()]
    if required:
        raise ValueError(f"Need a column in {choices}; found {list(df.columns)}")
    return None


def file_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda: f.read(4 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(v):
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, Path):
            return str(v)
        raise TypeError(type(v).__name__)

    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=default) + "\n",
        encoding="utf-8",
    )


def json_read(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path: str | Path, df: pd.DataFrame) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.9g")


def new_output(path: str | Path, overwrite: bool = False) -> Path:
    path = Path(path)
    if path.exists() and any(path.iterdir()) and (not overwrite):
        raise FileExistsError(f"{path} is not empty. Choose a new output directory.")
    path.mkdir(parents=True, exist_ok=True)
    return path


def iso3(value: Any) -> str:
    v = code(value)
    if not v:
        return ""
    if "." in v:
        v = v.split(".")[0]
    if "_" in v:
        members = v.split("_")
        if len(members) < 2 or any((len(x) != 3 for x in members)):
            raise ValueError(f"Cannot interpret composite country {value!r}.")
        try:
            import pycountry
        except ImportError:
            pycountry = None
        if pycountry is not None:
            for member in members:
                try:
                    pycountry.countries.lookup(member)
                except LookupError:
                    raise ValueError(
                        f"Cannot interpret composite country member {member!r} in {value!r}."
                    )
        return "_".join(members)
    if len(v) == 3:
        return v
    try:
        import pycountry

        return pycountry.countries.lookup(v).alpha_3
    except (ImportError, LookupError):
        raise ValueError(f"Cannot interpret country {value!r}; supply ISO-3 codes.")


def country_members(value: Any) -> tuple[str, ...]:
    """Return the real ISO-3 members represented by a recipient key."""
    return tuple(iso3(value).split("_"))


def unique_pairs(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    if df[keys].isna().any().any():
        raise ValueError(f"Missing identifier in {keys}")
    duplicated = df.duplicated(keys, keep=False)
    if duplicated.any():
        raise ValueError(
            f"Duplicate keys {keys}: {df.loc[duplicated, keys].head().to_dict('records')}"
        )
    return df
