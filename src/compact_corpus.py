"""Convert a separately prepared long table to ordered membership lists.

The exported context IDs are local to the new training corpus. They cannot
be joined to the original evaluation geography unless that mapping was
preserved independently.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from runtime import DATA, output, write_json


def convert(processed):
    processed = Path(processed)
    source = processed / "communities.parquet"
    dest = output("preparation/compact")
    if any(dest.iterdir()):
        raise FileExistsError("Use an empty output directory for the compact corpus.")
    vocab = (
        pd.read_parquet(processed / "vocab.parquet")
        .sort_values("species_id")
        .reset_index(drop=True)
    )
    if not np.array_equal(vocab.species_id, np.arange(len(vocab))):
        raise ValueError("Non-contiguous species_id")
    cells = pd.read_csv(DATA / "embeddings/heldout_cells.csv")
    reserved = (np.floor(cells.cell_lat / 5) * 100 + np.floor(cells.cell_lon / 5)).astype(int)
    cols = ["plot_id", "source", "species_id", "lat", "lon"]
    reader = pq.ParquetFile(source)
    plots = pd.Index(pd.unique(pd.read_parquet(source, columns=["plot_id"]).plot_id)).astype(str)
    if not plots.is_unique:
        raise ValueError("Context identifiers must be unique as strings")
    n = reader.metadata.num_rows
    groups = np.empty(n, np.int32)
    tokens = np.empty(n, np.int32)
    omitted = np.empty(n, bool)
    sources = np.empty(n, np.uint8)
    source_levels = pd.Index(["fia", "gbif", "neon", "splot"])
    start = 0
    for part in reader.iter_batches(columns=cols, batch_size=250000):
        chunk = part.to_pandas(ignore_metadata=True)
        sl = slice(start, start + len(chunk))
        ix = plots.get_indexer(chunk.plot_id.astype(str))
        tag = source_levels.get_indexer(chunk.source)
        if (
            (ix < 0).any()
            or (tag < 0).any()
            or not chunk.species_id.between(0, len(vocab) - 1).all()
        ):
            raise ValueError("Unknown source, context or species")
        lat = chunk.lat.to_numpy(float)
        lon = chunk.lon.to_numpy(float)
        if not np.isfinite(lat).all() or not np.isfinite(lon).all():
            raise ValueError("Missing or invalid coordinates in the spatial split")
        groups[sl] = ix
        tokens[sl] = chunk.species_id
        sources[sl] = tag
        omitted[sl] = np.isin((np.floor(lat / 5) * 100 + np.floor(lon / 5)).astype(int), reserved)
        start += len(chunk)
    if start != n:
        raise ValueError("Incomplete record stream")
    rank = np.empty(len(plots), np.int32)
    rank[plots.argsort()] = np.arange(len(plots), dtype=np.int32)
    if np.any(np.diff(groups) < 0):
        order = groups.argsort(kind="stable")
        for a in (groups, tokens, sources, omitted):
            a[:] = a[order]
        del order
    ix = np.r_[0, np.flatnonzero(np.diff(groups)) + 1]
    if not np.array_equal(groups[ix], np.arange(len(plots))) or not np.all(
        sources[ix][groups] == sources
    ):
        raise ValueError("Cannot assign one source to each context")
    offsets = np.r_[ix, n].astype(np.int32)
    contexts = pa.table(
        dict(
            plot_id=np.arange(1, len(plots) + 1, dtype=np.int32),
            training_order=rank,
            source=pa.array(pd.Categorical.from_codes(sources[ix], source_levels)),
            held_out=pa.ListArray.from_arrays(offsets, omitted),
            members=pa.ListArray.from_arrays(offsets, tokens),
        )
    )
    pq.write_table(
        contexts,
        dest / "communities.parquet",
        row_group_size=60000,
        compression="zstd",
        compression_level=7,
        use_dictionary=["source", "members.list.element"],
    )
    vocab.to_parquet(dest / "vocab.parquet", index=False)
    write_json(
        dest / "counts.json",
        dict(contexts=len(plots), memberships=n, spatial_rows=int((~omitted).sum())),
    )
    print("Training input", dest)
