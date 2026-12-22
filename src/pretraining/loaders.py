"""Four source readers with source-specific abundance units. GBIF preprocessing uses the recovered cleaning and CoordinateCleaner stages."""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    FIA_COLS,
    GBIF_COLS,
    GBIF_COORD_UNC_MAX,
    GBIF_GRID_DEG,
    GBIF_H3_RES,
    GBIF_MIN_SPP_PER_CELL,
    KINGDOM_KEEP,
    NEON_COLS,
    PATHS,
    SPLOT_COLS,
    UNIFIED_COLS,
)


def _finalize(df: pd.DataFrame, source: str) -> pd.DataFrame:
    df = df.copy()
    df["source"] = source
    for c in UNIFIED_COLS:
        if c not in df.columns:
            df[c] = pd.NA
    df = df[UNIFIED_COLS]
    df = df[df["lon"].between(-180, 180) & df["lat"].between(-90, 90)]
    df = df.dropna(subset=["plot_id", "species_raw"])
    return df.reset_index(drop=True)


def load_splot() -> pd.DataFrame:
    c = SPLOT_COLS
    if PATHS["splot_rdata"].exists():
        import pyreadr

        objs = pyreadr.read_r(str(PATHS["splot_rdata"]))
        dt = objs["DT2"]
        header = objs["header"]
    else:
        dt = pd.read_csv(PATHS["splot_dt_txt"], sep="\t", encoding="latin-1")
        header = pd.read_csv(PATHS["splot_header_txt"], sep="\t", encoding="latin-1")
    dt = dt[[c["plot_id"], c["species"], c["abundance"]]].rename(
        columns={c["plot_id"]: "plot_id", c["species"]: "species_raw", c["abundance"]: "abundance"}
    )
    h = header[[c["h_plot_id"], c["lon"], c["lat"], c["date"], c["area"]]].rename(
        columns={
            c["h_plot_id"]: "plot_id",
            c["lon"]: "lon",
            c["lat"]: "lat",
            c["date"]: "date",
            c["area"]: "plot_area_m2",
        }
    )
    df = dt.merge(h, on="plot_id", how="left")
    df["year"] = pd.to_datetime(df["date"], errors="coerce").dt.year
    df["plot_id"] = "splot_" + df["plot_id"].astype(str)
    df["abundance_type"] = "cover"
    return _finalize(df, "splot")


def load_gbif_pre() -> Path:
    """Filter GBIF occurrence rows and aggregate records to species by H3 cell."""
    from .cleaning import assign_grid, clean_gbif

    c = GBIF_COLS
    issue_col = c.get("issue", "issue")
    usecols = [
        c["species"],
        c["rank"],
        c["kingdom"],
        c["family"],
        c["genus"],
        c["lon"],
        c["lat"],
        c["coord_unc"],
        c["year"],
        c["status"],
        c["basis"],
        issue_col,
    ]
    partials = []
    n_raw = 0
    for ch in pd.read_csv(
        PATHS["gbif_occ"],
        sep="\t",
        usecols=lambda x: x in usecols,
        chunksize=500000,
        on_bad_lines="skip",
        low_memory=False,
    ):
        n_raw += len(ch)
        ch = ch[
            (ch[c["kingdom"]] == KINGDOM_KEEP)
            & (ch[c["rank"]] == "SPECIES")
            & (ch[c["status"]].fillna("PRESENT") == "PRESENT")
        ]
        ch = ch.dropna(subset=[c["species"], c["lon"], c["lat"]])
        ch[c["lon"]] = pd.to_numeric(ch[c["lon"]], errors="coerce")
        ch[c["lat"]] = pd.to_numeric(ch[c["lat"]], errors="coerce")
        ch = ch[ch[c["lon"]].between(-180, 180) & ch[c["lat"]].between(-90, 90)]
        unc = pd.to_numeric(ch[c["coord_unc"]], errors="coerce")
        ch = ch[unc.isna() | (unc <= GBIF_COORD_UNC_MAX)]
        if ch.empty:
            continue
        ch = clean_gbif(
            ch,
            lon_col=c["lon"],
            lat_col=c["lat"],
            basis_col=c["basis"],
            issue_col=issue_col,
            coord_unc_col=c["coord_unc"],
            countryref=None,
            institutions=None,
            do_seas=False,
            drop_rounded=False,
            drop_unknown_precision=False,
            verbose=False,
        )
        if ch.empty:
            continue
        ch["cell_id"] = assign_grid(
            ch, lon_col=c["lon"], lat_col=c["lat"], h3_res=GBIF_H3_RES, fallback_deg=GBIF_GRID_DEG
        )
        part = (
            ch.groupby([c["species"], "cell_id"])
            .agg(
                lon=(c["lon"], "mean"),
                lat=(c["lat"], "mean"),
                n_records=(c["lon"], "size"),
                year_max=(c["year"], "max"),
            )
            .reset_index()
        )
        partials.append(part)
    if not partials:
        raise ValueError("No GBIF records passed preparation; no partial corpus was written.")
    g = pd.concat(partials, ignore_index=True)
    cell = (
        g.groupby([c["species"], "cell_id"])
        .agg(
            lon=("lon", "mean"),
            lat=("lat", "mean"),
            n_records=("n_records", "sum"),
            year_max=("year_max", "max"),
        )
        .reset_index()
        .rename(columns={c["species"]: "species"})
    )
    out = PATHS["gbif_for_R"]
    cell.to_csv(out, index=False)
    print(f"GBIF records {n_raw:,}, species by cell {len(cell):,}")
    return out


def load_gbif() -> pd.DataFrame:
    """Follow the R filters with a land mask and species-level geographic checks."""
    from .cleaning import flag_seas, flag_species_geographic_outliers

    src = PATHS["gbif_clean_from_R"]
    if not Path(src).exists():
        raise FileNotFoundError(src)
    cell = pd.read_csv(src)
    n_from_r = len(cell)
    sea = flag_seas(cell["lon"].to_numpy(float), cell["lat"].to_numpy(float))
    print(f"Offshore observations {int(sea.sum()):,}")
    cell = cell[~sea].copy()
    outl = flag_species_geographic_outliers(cell, "species", "lon", "lat", min_occ=7, mad_k=5.0)
    cell = cell[~outl].copy()
    print(f"GBIF before land mask {n_from_r:,}, retained {len(cell):,}")
    cell["plot_id"] = "gbif_" + cell["cell_id"].astype(str)
    if GBIF_MIN_SPP_PER_CELL > 1:
        keep = cell.groupby("plot_id")["species"].transform("size") >= GBIF_MIN_SPP_PER_CELL
        cell = cell[keep]
    cell = cell.rename(columns={"species": "species_raw", "year_max": "year"})
    cell["abundance"] = 1.0
    cell["abundance_type"] = "presence"
    cell["plot_area_m2"] = pd.NA
    out = _finalize(cell, "gbif")
    print(f"GBIF output rows {len(out):,}")
    return out


def load_fia() -> pd.DataFrame:
    """Join FIA plots and taxa with tree measurements in chunks."""
    fc = FIA_COLS
    tree_files = glob.glob(str(Path(PATHS["fia_dir"]) / "*TREE*.csv"))
    plot_files = glob.glob(str(Path(PATHS["fia_dir"]) / "*PLOT*.csv"))
    ref_file = list(Path(PATHS["fia_dir"]).glob("*REF_SPECIES*.csv"))
    if not tree_files or not plot_files or (not ref_file):
        raise FileNotFoundError("FIA TREE, PLOT or REF_SPECIES is missing")
    (t, p, r) = (fc["tree"], fc["plot"], fc["ref"])
    ref = pd.read_csv(ref_file[0])
    ref["species_raw"] = (
        ref[r["genus"]].astype(str) + " " + ref[r["species"]].astype(str)
    ).str.strip()
    spcd_map = ref.set_index(r["spcd"])["species_raw"].to_dict()
    pcols = list(fc["plot"].values())
    plot = pd.concat(
        [pd.read_csv(f, usecols=lambda x: x in pcols, low_memory=False) for f in plot_files],
        ignore_index=True,
    )
    print(f"FIA plots {len(plot):,}")
    tcols = [t["plt_cn"], t["spcd"], t["status"]]
    partials = []
    n_raw = 0
    for tf in tree_files:
        for ch in pd.read_csv(
            tf, usecols=lambda x: x in tcols, chunksize=1000000, low_memory=False
        ):
            n_raw += len(ch)
            ch["species_raw"] = ch[t["spcd"]].map(spcd_map)
            ch = ch.dropna(subset=["species_raw"])
            ch["is_dead"] = (ch[t["status"]] == 2).astype(int)
            part = (
                ch.groupby([t["plt_cn"], "species_raw"])
                .agg(n=("is_dead", "size"), n_dead=("is_dead", "sum"))
                .reset_index()
            )
            partials.append(part)
            if n_raw % 5000000 == 0:
                print(f"FIA tree records {n_raw:,}")
    if not partials:
        raise ValueError("No FIA records")
    print(f"Total FIA trees {n_raw:,}")
    agg = pd.concat(partials, ignore_index=True)
    agg = (
        agg.groupby([t["plt_cn"], "species_raw"])
        .agg(n=("n", "sum"), n_dead=("n_dead", "sum"))
        .reset_index()
    )
    agg["abundance"] = agg["n"]
    agg["status"] = np.where(
        agg["n_dead"] >= agg["n"], "dead", np.where(agg["n_dead"] > 0, "mixed", "alive")
    )
    agg = agg.merge(
        plot.rename(
            columns={p["cn"]: t["plt_cn"], p["lon"]: "lon", p["lat"]: "lat", p["measyear"]: "year"}
        ),
        on=t["plt_cn"],
        how="left",
    )
    agg["plot_id"] = "fia_" + agg[t["plt_cn"]].astype(str)
    agg["abundance_type"] = "count"
    agg["plot_area_m2"] = 672.5
    print(f"FIA aggregated records {len(agg):,}")
    return _finalize(agg, "fia")


def load_neon() -> pd.DataFrame:
    c = NEON_COLS
    if not Path(PATHS["neon_div_1m2"]).exists():
        raise FileNotFoundError("Missing NEON vegetation file")
    d = pd.read_csv(PATHS["neon_div_1m2"], low_memory=False)
    has_coords = c["lon"] in d.columns and c["lat"] in d.columns
    keep = [c["plot_id"], c["species"], c["cover"], c["date"]]
    if has_coords:
        keep += [c["lon"], c["lat"]]
    d = d[[k for k in keep if k in d.columns]].copy()
    d["plot_id"] = "neon_" + d[c["plot_id"]].astype(str) + "_" + d[c["date"]].astype(str)
    d["year"] = pd.to_datetime(d[c["date"]], errors="coerce").dt.year
    agg_spec = {"abundance": (c["cover"], "mean"), "year": ("year", "first")}
    if has_coords:
        agg_spec["lon"] = (c["lon"], "mean")
        agg_spec["lat"] = (c["lat"], "mean")
    agg = (
        d.groupby(["plot_id", c["species"]])
        .agg(**agg_spec)
        .reset_index()
        .rename(columns={c["species"]: "species_raw"})
    )
    agg["abundance_type"] = "percent"
    agg["plot_area_m2"] = 1.0
    if not has_coords:
        agg = _join_neon_coords(agg)
    return _finalize(agg, "neon")


def _join_neon_coords(agg: pd.DataFrame) -> pd.DataFrame:
    loc_csv = Path(PATHS["neon_plot_loc"])
    agg = agg.copy()
    pid = agg["plot_id"].str.replace("^neon_", "", regex=True).str.rsplit("_", n=1).str[0]
    agg["_plotID"] = pid
    if loc_csv.exists():
        loc = pd.read_csv(loc_csv)
        loc = loc.rename(
            columns={"decimalLongitude": "lon", "decimalLatitude": "lat", "plotID": "_plotID"}
        )
        agg = agg.drop(columns=[x for x in ("lon", "lat") if x in agg.columns]).merge(
            loc[["_plotID", "lon", "lat"]].drop_duplicates("_plotID"), on="_plotID", how="left"
        )
        miss = agg["lon"].isna().mean()
        print(f"NEON missing coordinates {miss:.1%}")
    else:
        agg["lon"] = pd.NA
        agg["lat"] = pd.NA
        raise FileNotFoundError("Missing NEON plot locations")
    return agg.drop(columns="_plotID")


LOADERS = {"splot": load_splot, "gbif": load_gbif, "fia": load_fia, "neon": load_neon}
