"""Explicit raw-data preparation with input checks and a frozen taxonomy cache."""
import hashlib
import json
import subprocess
from pathlib import Path


def check_inputs(stage):
    from pretraining.config import CACHE, PATHS

    missing = []
    if stage == "gbif-pre":
        required = [PATHS["gbif_occ"]]
    elif stage == "gbif-clean":
        required = [PATHS["gbif_for_R"]]
    else:
        required = [
            CACHE / "name_resolution.json",
            PATHS["gbif_clean_from_R"],
            PATHS["neon_div_1m2"],
        ]
        if not PATHS["splot_rdata"].is_file():
            required += [PATHS["splot_dt_txt"], PATHS["splot_header_txt"]]
        for pattern in ["*TREE*.csv", "*PLOT*.csv", "*REF_SPECIES*.csv"]:
            if not list(PATHS["fia_dir"].glob(pattern)):
                missing.append(str(PATHS["fia_dir"] / pattern))
        if PATHS["neon_div_1m2"].is_file():
            import pandas as pd

            cols = pd.read_csv(PATHS["neon_div_1m2"], nrows=0).columns
            if not {"decimalLongitude", "decimalLatitude"} <= set(cols):
                required.append(PATHS["neon_plot_loc"])
    missing.extend(str(p) for p in required if not p.is_file())
    return missing


def run(stage, rscript="Rscript"):
    from pretraining.config import CACHE, OUT, PATHS

    missing = check_inputs(stage)
    if missing:
        raise FileNotFoundError("Required preparation inputs are missing:\n" + "\n".join(missing))
    if stage == "check":
        print("All four sources and the frozen name cache are present.")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    if stage == "gbif-pre":
        if PATHS["gbif_for_R"].exists():
            raise FileExistsError(PATHS["gbif_for_R"])
        from pretraining.loaders import load_gbif_pre

        load_gbif_pre()
    elif stage == "gbif-clean":
        if PATHS["gbif_clean_from_R"].exists():
            raise FileExistsError(PATHS["gbif_clean_from_R"])
        script = Path(__file__).parent / "pretraining/clean_gbif.R"
        subprocess.run(
            [rscript, str(script), str(PATHS["gbif_for_R"]), str(PATHS["gbif_clean_from_R"])],
            check=True,
        )
    elif stage == "corpus":
        for name in ["communities.parquet", "vocab.parquet", "id_maps.json"]:
            if (OUT / name).exists():
                raise FileExistsError(OUT / name)
        from importlib.util import find_spec

        for name in ("h3", "global_land_mask"):
            if find_spec(name) is None:
                raise ImportError("Missing " + name)
        from pretraining.build_dataset import main

        main()
        from compact_corpus import convert

        convert(OUT)
        digest = hashlib.sha256((CACHE / "name_resolution.json").read_bytes()).hexdigest()
        (OUT / "PREPARATION.json").write_text(
            json.dumps(
                dict(
                    stages=["gbif-pre", "gbif-clean", "corpus"],
                    sources=["splot", "gbif", "fia", "neon"],
                    taxonomy_cache_sha256=digest,
                    grid="H3 resolution 6",
                    species_min_occurrences=3,
                    training_min_distinct_species=3,
                    historical_results_overwritten=False,
                ),
                indent=2,
            ),
            encoding="utf8",
        )
