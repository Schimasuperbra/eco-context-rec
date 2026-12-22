"""GBIF record filters, geographic outliers and H3 cell assignment.

Capital, centroid and institution screening is performed by clean_gbif.R.
The final pipeline requires global-land-mask and H3; neither is optional.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_BAD_BASIS = {"FOSSIL_SPECIMEN", "LIVING_SPECIMEN", "MATERIAL_CITATION"}
_FATAL_ISSUES = {
    "ZERO_COORDINATE",
    "COORDINATE_OUT_OF_RANGE",
    "COORDINATE_INVALID",
    "COUNTRY_COORDINATE_MISMATCH",
    "PRESUMED_NEGATED_LATITUDE",
    "PRESUMED_NEGATED_LONGITUDE",
    "PRESUMED_SWAPPED_COORDINATE",
}
_EARTH_R_KM = 6371.0088


def _haversine_km(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = (np.radians(np.asarray(a, float)) for a in (lon1, lat1, lon2, lat2))
    d = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * _EARTH_R_KM * np.arcsin(np.sqrt(np.clip(d, 0, 1)))


def _nearest_ref_km(lon, lat, ref_lon, ref_lat):
    """Check the closest degree-space match with the haversine formula. At the antimeridian the closest candidate can be missed."""
    from scipy.spatial import cKDTree

    ref_lon = np.asarray(ref_lon, float)
    ref_lat = np.asarray(ref_lat, float)
    ok = np.isfinite(ref_lon) & np.isfinite(ref_lat)
    ref_lon, ref_lat = (ref_lon[ok], ref_lat[ok])
    if len(ref_lon) == 0:
        return np.full(len(lon), np.inf)
    tree = cKDTree(np.column_stack([ref_lon, ref_lat]))
    _, idx = tree.query(np.column_stack([lon, lat]), k=1)
    return _haversine_km(lon, lat, ref_lon[idx], ref_lat[idx])


def _pick_col(df: pd.DataFrame, candidates) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def flag_basis(df, basis_col):
    if basis_col and basis_col in df.columns:
        return df[basis_col].isin(_BAD_BASIS).to_numpy()
    return np.zeros(len(df), bool)


def flag_gbif_issues(df, issue_col):
    """Report any fatal issue in semicolon-delimited GBIF flags."""
    if issue_col and issue_col in df.columns:
        s = df[issue_col].fillna("").astype(str)
        pat = "|".join(map(__import__("re").escape, _FATAL_ISSUES))
        return s.str.contains(pat, regex=True).to_numpy()
    return np.zeros(len(df), bool)


def flag_zero(lon, lat):
    return (np.abs(lon) < 1e-06) & (np.abs(lat) < 1e-06)


def flag_equal(lon, lat):
    return np.abs(np.abs(lon) - np.abs(lat)) < 1e-06


def flag_centroids(lon, lat, countryref, buffer_km):
    """Test proximity to country and regional centroids."""
    if countryref is None:
        return np.zeros(len(lon), bool)
    clon = _pick_col(countryref, ["centroid.lon", "centroid_lon", "longitude", "lon"])
    clat = _pick_col(countryref, ["centroid.lat", "centroid_lat", "latitude", "lat"])
    if clon is None or clat is None:
        print("Skipping centroid check, no centroid columns")
        return np.zeros(len(lon), bool)
    return (
        _nearest_ref_km(lon, lat, countryref[clon].to_numpy(), countryref[clat].to_numpy())
        < buffer_km
    )


def flag_capitals(lon, lat, countryref, buffer_km):
    """Test proximity to national capitals."""
    if countryref is None:
        return np.zeros(len(lon), bool)
    clon = _pick_col(countryref, ["capital.lon", "capital_lon"])
    clat = _pick_col(countryref, ["capital.lat", "capital_lat"])
    if clon is None or clat is None:
        return np.zeros(len(lon), bool)
    ref = countryref[[clon, clat]].dropna()
    return _nearest_ref_km(lon, lat, ref[clon].to_numpy(), ref[clat].to_numpy()) < buffer_km


def flag_institutions(lon, lat, institutions, buffer_km):
    """Test proximity to biodiversity institutions."""
    if institutions is None:
        return np.zeros(len(lon), bool)
    ilon = _pick_col(institutions, ["lon", "longitude", "decimalLongitude"])
    ilat = _pick_col(institutions, ["lat", "latitude", "decimalLatitude"])
    if ilon is None or ilat is None:
        print("Skipping institution check, no coordinates")
        return np.zeros(len(lon), bool)
    ref = institutions[[ilon, ilat]].dropna()
    return _nearest_ref_km(lon, lat, ref[ilon].to_numpy(), ref[ilat].to_numpy()) < buffer_km


def flag_seas(lon, lat):
    """Flag terrestrial-plant coordinates in the ocean; require global-land-mask."""
    try:
        from global_land_mask import globe
    except ImportError as exc:
        raise ImportError(
            "Install global-land-mask; the required ocean filter cannot be skipped."
        ) from exc
    return ~np.asarray(globe.is_land(np.asarray(lat, float), np.asarray(lon, float)))


def flag_rounded(lon, lat, tol=1e-05):
    """Flag coordinates close to whole degrees."""
    return (np.abs(lon - np.round(lon)) < tol) & (np.abs(lat - np.round(lat)) < tol)


def flag_unknown_precision(df, coord_unc_col):
    """Flag missing coordinate uncertainty as unknown precision."""
    if coord_unc_col and coord_unc_col in df.columns:
        return df[coord_unc_col].isna().to_numpy()
    return np.ones(len(df), bool)


def clean_gbif(
    df: pd.DataFrame,
    lon_col: str,
    lat_col: str,
    basis_col: str | None = None,
    issue_col: str | None = None,
    coord_unc_col: str | None = None,
    countryref: pd.DataFrame | None = None,
    institutions: pd.DataFrame | None = None,
    buf_centroid_km: float = 1.0,
    buf_capital_km: float = 10.0,
    buf_inst_km: float = 0.1,
    do_seas: bool = True,
    drop_rounded: bool = False,
    drop_unknown_precision: bool = False,
    value: str = "clean",
    verbose: bool = True,
) -> pd.DataFrame:
    """Apply the within-record checks. Rounded or missing precision is flagged by default."""
    n0 = len(df)
    lon = df[lon_col].to_numpy(float)
    lat = df[lat_col].to_numpy(float)
    F = {
        "bad_basis": flag_basis(df, basis_col),
        "bad_issue": flag_gbif_issues(df, issue_col),
        "zero": flag_zero(lon, lat),
        "equal": flag_equal(lon, lat),
        "centroid": flag_centroids(lon, lat, countryref, buf_centroid_km),
        "capital": flag_capitals(lon, lat, countryref, buf_capital_km),
        "institution": flag_institutions(lon, lat, institutions, buf_inst_km),
        "sea": flag_seas(lon, lat) if do_seas else np.zeros(len(df), bool),
        "rounded": flag_rounded(lon, lat),
        "unknown_precision": flag_unknown_precision(df, coord_unc_col),
    }
    flags = pd.DataFrame(F, index=df.index)
    fatal_cols = [
        "bad_basis",
        "bad_issue",
        "zero",
        "equal",
        "centroid",
        "capital",
        "institution",
        "sea",
    ]
    if drop_rounded:
        fatal_cols.append("rounded")
    if drop_unknown_precision:
        fatal_cols.append("unknown_precision")
    drop = flags[fatal_cols].any(axis=1)
    if verbose:
        for col in flags.columns:
            tag = "" if col in fatal_cols else " (flag only)"
            print(f"[clean_gbif] {col:18s} {int(flags[col].sum()):>12,}{tag}")
        print(f"GBIF input {n0:,} retained {n0-int(drop.sum()):,}")
    if value == "flagged":
        out = df.copy()
        for k, v in F.items():
            out[f"flag_{k}"] = v
        out["flag_drop"] = drop.to_numpy()
        return out
    return df[~drop].copy()


def flag_species_geographic_outliers(
    df, species_col, lon_col, lat_col, min_occ: int = 7, mad_k: float = 5.0
) -> np.ndarray:
    """Flag distances above the species median plus k scaled median absolute deviations."""
    lon = df[lon_col].to_numpy(float)
    lat = df[lat_col].to_numpy(float)
    out = np.zeros(len(df), bool)
    for sp, idx in df.groupby(species_col, sort=False).indices.items():
        if len(idx) < min_occ:
            continue
        lo, la = (lon[idx], lat[idx])
        clon, clat = (np.median(lo), np.median(la))
        d = _haversine_km(lo, la, np.full(len(lo), clon), np.full(len(la), clat))
        med = np.median(d)
        sigma = 1.4826 * np.median(np.abs(d - med)) + 1e-09
        out[idx[d > med + mad_k * sigma]] = True
    print(f"Spatial outliers flagged {int(out.sum()):,}")
    return out


def assign_grid(df, lon_col, lat_col, h3_res=6, fallback_deg=None):
    """Assign the manuscript H3 cells; missing H3 never changes the grid."""
    import h3

    convert = getattr(h3, "latlng_to_cell", None) or h3.geo_to_h3
    lon = pd.to_numeric(df[lon_col], errors="coerce")
    lat = pd.to_numeric(df[lat_col], errors="coerce")
    if not (lon.between(-180, 180) & lat.between(-90, 90)).all():
        raise ValueError("H3 assignment requires valid WGS84 coordinates.")
    return pd.Series(
        [convert(la, lo, h3_res) for lo, la in zip(lon, lat)], index=df.index, name="grid_id"
    )
