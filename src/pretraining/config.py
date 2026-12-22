"""Four-source corpus schema and preparation settings. The raw-data root is configured with EMBEDDING_RAW_ROOT."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("EMBEDDING_RAW_ROOT", "data"))
RAW = ROOT / "raw"
from runtime import DATA, output

OUT = output("preparation")
CACHE = DATA / "embeddings"
PATHS = {
    "splot_rdata": RAW / "splot" / "sPlotOpen.RData",
    "splot_dt_txt": RAW / "splot" / "sPlotOpen_DT.txt",
    "splot_header_txt": RAW / "splot" / "sPlotOpen_header.txt",
    "gbif_occ": RAW / "gbif" / "occurrence.txt",
    "fia_dir": RAW / "fia",
    "neon_div_1m2": RAW / "neon" / "div_1m2Data.csv",
    "neon_plot_loc": RAW / "neon" / "neon_plot_locations.csv",
    "gbif_for_R": OUT / "gbif_for_R.csv",
    "gbif_clean_from_R": OUT / "gbif_clean_from_R.csv",
}
SPLOT_COLS = {
    "plot_id": "PlotObservationID",
    "species": "Species",
    "abundance": "Relative_cover",
    "layer": "Layer",
    "h_plot_id": "PlotObservationID",
    "lon": "Longitude",
    "lat": "Latitude",
    "date": "Date_of_recording",
    "area": "Releve_area",
}
GBIF_COLS = {
    "id": "gbifID",
    "species": "species",
    "rank": "taxonRank",
    "kingdom": "kingdom",
    "family": "family",
    "genus": "genus",
    "lon": "decimalLongitude",
    "lat": "decimalLatitude",
    "coord_unc": "coordinateUncertaintyInMeters",
    "year": "year",
    "basis": "basisOfRecord",
    "status": "occurrenceStatus",
    "issue": "issue",
}
FIA_COLS = {
    "tree": {
        "plt_cn": "PLT_CN",
        "spcd": "SPCD",
        "status": "STATUSCD",
        "dia": "DIA",
        "tpa": "TPA_UNADJ",
    },
    "plot": {
        "cn": "CN",
        "lat": "LAT",
        "lon": "LON",
        "elev": "ELEV",
        "measyear": "MEASYEAR",
        "invyr": "INVYR",
    },
    "ref": {"spcd": "SPCD", "genus": "GENUS", "species": "SPECIES", "symbol": "SPECIES_SYMBOL"},
}
NEON_COLS = {
    "plot_id": "plotID",
    "subplot": "subplotID",
    "species": "scientificName",
    "taxon_id": "taxonID",
    "cover": "percentCover",
    "date": "endDate",
    "site": "siteID",
    "lon": "decimalLongitude",
    "lat": "decimalLatitude",
}
KINGDOM_KEEP = "Plantae"
MIN_COORD_OK = True
GBIF_GRID_DEG = 0.05
GBIF_H3_RES = 6
GBIF_MIN_SPP_PER_CELL = 1
GBIF_COORD_UNC_MAX = 5000
SPECIES_MIN_OCC = 3
TARGET_CRS = "EPSG:4326"
UNIFIED_COLS = [
    "plot_id",
    "source",
    "lon",
    "lat",
    "year",
    "plot_area_m2",
    "species_raw",
    "abundance",
    "abundance_type",
    "status",
]
