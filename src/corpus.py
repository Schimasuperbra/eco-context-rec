"""Reconstruct the ordered, distinct species sets from the compact training corpus."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from runtime import DATA, output, reference


class CommunityDataset:
    def __init__(self, heldout=False, min_spp=3, root=None):
        root = root or DATA / "embeddings"
        path = root / "communities.parquet"
        reader = pq.ParquetFile(path)
        width = pq.ParquetFile(root / "vocab.parquet").metadata.num_rows
        pieces = []
        offsets = [0]
        summaries = []
        for batch in reader.iter_batches(batch_size=50000):
            members = batch.column("members")
            removed = batch.column("held_out")
            p = members.offsets.to_numpy().astype(np.int64)
            if not np.array_equal(p, removed.offsets.to_numpy()):
                raise ValueError("Missing or extra holdout flags")
            values = members.flatten().to_numpy()
            if np.any((values < 0) | (values >= width)):
                raise ValueError("Member outside vocabulary")
            mask = removed.flatten().to_numpy(zero_copy_only=False)
            lengths = np.diff(p)
            owner = np.repeat(np.arange(len(lengths), dtype=np.int64), lengths)
            keys = owner * width + values
            if heldout:
                keys = keys[~mask]
            # This is the ordered equivalent of groupby(plot_id) then np.unique.
            keys = np.unique(keys)
            n = np.bincount(keys // width, minlength=len(lengths))
            pieces.append((keys % width).astype(np.int32))
            offsets.extend((offsets[-1] + n.cumsum()).tolist())
            summaries.append(
                pd.DataFrame(
                    dict(
                        order=batch.column("training_order").to_numpy(),
                        source=batch.column("source").to_pandas(),
                        rows=np.bincount(owner[~mask], minlength=len(n)) if heldout else lengths,
                        n=n,
                        mixed=np.logical_and(
                            np.logical_or.reduceat(mask, p[:-1] - p[0]),
                            np.logical_or.reduceat(~mask, p[:-1] - p[0]),
                        ),
                    )
                )
            )
        frame = pd.concat(summaries, ignore_index=True)
        if not np.array_equal(np.sort(frame.order), np.arange(len(frame))):
            raise ValueError("training_order is not a permutation")
        frame["eligible"] = frame.n >= min_spp
        frame["nonempty"] = frame.n > 0
        self.summary = (
            frame.groupby("source", observed=True)
            .agg(
                contexts=("nonempty", "sum"),
                eligible_training_contexts=("eligible", "sum"),
                distinct_members=("n", "sum"),
                memberships=("rows", "sum"),
                mixed_contexts=("mixed", "sum"),
            )
            .reset_index()
            .sort_values("source")
            .reset_index(drop=True)
        )
        self.members = np.concatenate(pieces)
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.sequence = frame.loc[frame.eligible, "order"].sort_values().index.to_numpy()
        if self.offsets[-1] != len(self.members):
            raise ValueError("Community offsets are inconsistent")

    def __len__(self):
        return len(self.sequence)

    def __getitem__(self, i):
        j = self.sequence[i]
        return self.members[self.offsets[j] : self.offsets[j + 1]].astype(np.int64)


def run():
    from vectors import named, vectors, vocabulary

    index = vocabulary()
    vocab = pd.read_parquet(DATA / "embeddings/vocab.parquet")
    for col in ("species_id", "species", "genus", "family"):
        pd.testing.assert_series_equal(index[col].astype(str), vocab[col].astype(str))
    if int(named(index.key).sum()) != 99715:
        raise AssertionError("Unexpected named candidate pool")
    for tier in (1, 3):
        names, x = vectors(tier)
        if not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x, axis=1), 1):
            raise AssertionError("Invalid vector export")
        print(f"Tier {tier} export, {len(names):,} rows of {x.shape[1]} unit-length components")
    for heldout in (False, True):
        ds = CommunityDataset(heldout)
        frame = ds.summary
        if not heldout:
            ref = pd.read_csv(reference("corpus_counts.csv"))
            pd.testing.assert_frame_equal(
                frame[ref.columns].astype({"source": "object"}), ref, check_dtype=False
            )
            assert frame.memberships.sum() == 23129273 and len(ds) == 1123099
        else:
            assert frame.memberships.tolist() == [4190142, 14669350, 251904, 1378211]
        assert int(frame.mixed_contexts.sum()) == 638
        tag = "spatial" if heldout else "full"
        frame.to_csv(output("corpus") / f"{tag}.csv", index=False)
        print(tag, frame.to_string(index=False), sep="\n")
        del ds
