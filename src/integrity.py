"""Local verification of checksums and scientific alignments."""
from __future__ import annotations

from pathlib import PurePosixPath

from runtime import DATA, RELEASE, output, read_json, reference, sha256, write_json


def verify_tree(root):
    manifest = root / "SHA256SUMS"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing {manifest}. Extract the entire archive first.")
    recorded = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        rel = PurePosixPath(name)
        path = (root / rel).resolve()
        if name in recorded or not path.is_relative_to(root.resolve()) or path == manifest:
            raise ValueError(f"Invalid manifest entry {name}")
        if sha256(path) != digest:
            raise ValueError(f"SHA-256 mismatch for {path}")
        recorded.add(name)
    if not recorded:
        raise ValueError("Empty manifest")
    extras = [
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file()
        and p != manifest
        and "__pycache__" not in p.parts
        and p.relative_to(root).as_posix() not in recorded
    ]
    if extras:
        print("Additional files outside the manifest", extras)
    print(f"Verified {len(recorded)} SHA-256 digests in {root.name}")


def verify(code_only=False):
    verify_tree(RELEASE)
    if not code_only:
        verify_tree(DATA)


def coverage():
    """Rebuild the source breakdown in the Supplementary Figure 1 workbook."""
    import numpy as np
    import pandas as pd
    from scipy import sparse

    dest = output("alignment")
    for family, key in (("full", "regional_coverage.csv"), ("environment", "matched_coverage.csv")):
        path = DATA / "regional" / family
        frame = pd.read_parquet(path / "contexts.parquet")
        membership = sparse.load_npz(path / "presence.npz").tocsr()
        if len(frame) != membership.shape[0] or not frame.plot_id.is_unique:
            raise ValueError(f"Context row mismatch in {family}")
        selected = frame[np.diff(membership.indptr) >= 2]
        by_source = selected.groupby(["unit", "source"], observed=True).size().unstack(fill_value=0)
        by_source.index.name = "recipient"
        by_source.columns.name = None
        by_source = by_source.rename(
            columns={
                "splot": "sPlotOpen_plots",
                "gbif": "GBIF_cells",
                "neon": "NEON_plots",
                "fia": "FIA_plots",
            }
        )
        if family == "full":
            by_source.insert(0, "n_contexts", by_source.sum(axis=1))
            assert int(by_source.n_contexts.sum()) == 1164221
            assert int((by_source.n_contexts == by_source.GBIF_cells).sum()) == 291
            assert int(by_source.GBIF_cells.sum()) == 363169
        else:
            assert int(by_source.sPlotOpen_plots.sum()) == 53372
        tab = by_source.reset_index().sort_values("recipient").reset_index(drop=True)
        ref = pd.read_csv(reference(key)).sort_values("recipient").reset_index(drop=True)
        pd.testing.assert_frame_equal(tab[ref.columns], ref, check_dtype=False)
        tab[ref.columns].to_csv(dest / key, index=False)
        print(f"{family}, {len(selected):,} eligible contexts in {len(tab)} regions")
        del membership


def check_transfer(gl, test, key):
    """Match the transfer-training pairs with the original export after exclusions."""
    import csv
    import hashlib
    from io import StringIO
    from types import SimpleNamespace

    from full_candidate_global import without_country_labels

    store = SimpleNamespace(glonaf=gl[["species", "unit"]], by_unit={})
    pairs = without_country_labels(store, test, set()).glonaf
    text = StringIO(newline="")
    csv.writer(text, lineterminator="\n").writerows(
        sorted(pairs.itertuples(index=False, name=None))
    )
    actual = dict(
        pairs=len(pairs), sha256=hashlib.sha256(text.getvalue().encode("utf-8")).hexdigest()
    )
    if actual != read_json(DATA / "models/country/transfer_labels.json")[key]:
        raise AssertionError(f"Transfer labels differ from the frozen export for {key}")


def check_splits():
    """Check all held-out labels, support counts and selected neural weights."""
    import numpy as np
    import pandas as pd
    from training import heldout, validation_pool
    from validation import SPLITS, country_labels, tier_path
    from vectors import load_network, named, vectors

    registry = read_json(DATA / "models/checkpoints.json")
    if len(registry) != 68:
        raise ValueError("Unexpected checkpoint count")
    for rel in registry:
        file = DATA / rel
        load_network(file.parent, "cpu", file.stem)
    print(f"Loaded and checked all {len(registry)} neural checkpoints")
    for family in ("full", "environment"):
        for tier in (1, 2, 3):
            meta = DATA / "models/regional" / family / f"tier{tier}"
            codes = pd.read_csv(tier_path(family, tier, "recipients.csv")).recipient
            with np.load(tier_path(family, tier, "centroids.npz")) as z:
                assert z["C"].shape == (len(codes), 64, 128)
                assert z["mask"].shape == (len(codes), 64)
            for split in SPLITS:
                args = read_json(meta / f"{split}_embedding.json")["original_arguments"]
                size = 23346 if family == "environment" else 107037
                lab, _ = validation_pool(family, tier, split, size, args)
                tr, te = lab["tr"], lab["te"]
                assert set(tr).union(te).issubset(codes)
                for unit, idx in tr.items():
                    assert not set(idx).intersection(te.get(unit, []))
                    fit = lab["tr_fit"][unit]
                    val = lab["tr_val"][unit]
                    assert sorted(fit + val) == sorted(idx) and not set(fit).intersection(val)
                if split == "cold_region":
                    assert not set(tr).intersection(te)
                if split == "cold_species":
                    seen = {i for ids in tr.values() for i in ids}
                    assert not seen.intersection(i for ids in te.values() for i in ids)
                for item in (tr, te):
                    assert all(0 <= idx < size for ids in item.values() for idx in ids)
    print("Checked all region and species partitions")
    base = DATA / "country"
    labels = pd.read_csv(base / "assessments.csv")
    units = pd.read_csv(base / "folds.csv")
    assert len(units) == 249 and not units.duplicated(["country", "repeat"]).any()
    assert set(labels.country) == set(units.country)
    gl = pd.read_csv(DATA / "application/glonaf.csv", keep_default_na=False)
    gl["country"] = gl.unit.str.split(".").str[0]
    for repeat in range(3):
        for fold in range(5):
            test = heldout(repeat, fold)
            location = DATA / "models/country" / f"repeat{repeat}_fold{fold}"
            actual = pd.read_csv(location / "invasion/training_labels.csv")
            train = labels.loc[~labels.country.isin(test), actual.columns].reset_index(drop=True)
            pd.testing.assert_frame_equal(train, actual, check_dtype=False)
            check_transfer(gl, test, f"repeat{repeat}_fold{fold}")
            assert set(read_json(location / "controls.json")) == {
                "fr_linear",
                "fr_nonlinear",
                "f_nonlinear",
                "r_nonlinear",
            }
    print("Checked 15 outer country folds")
    names, _ = vectors()
    allowed = np.flatnonzero(named(names))
    excludes = pd.read_csv(base / "exclusions.csv")
    totals = np.zeros(4, np.int64)
    for code in sorted(set(units.country)):
        scores = pd.read_parquet(
            base / "scores" / f"{code}.parquet",
            columns=["species_index", "explicit_label", "naturalisation_label"],
        )
        ids = scores.species_index.to_numpy()
        if np.any(np.diff(ids) <= 0) or not np.isin(ids, allowed).all():
            raise ValueError(f"Candidate order or identity changed in {code}")
        assert not np.isin(ids, excludes.loc[excludes.country == code, "species_index"]).any()
        explicit, natural = country_labels(code, ids, names, labels, gl)
        np.testing.assert_array_equal(scores.explicit_label, explicit, err_msg=code)
        np.testing.assert_array_equal(scores.naturalisation_label, natural, err_msg=code)
        totals += [
            len(ids),
            int(natural.sum()),
            int((explicit == 1).sum()),
            int((explicit == 0).sum()),
        ]
    np.testing.assert_array_equal(totals, [8273654, 46737, 1306, 90])
    report = dict(
        checkpoints=len(registry),
        country_folds=15,
        candidates=int(totals[0]),
        naturalisations=int(totals[1]),
        invasive=int(totals[2]),
        non_invasive=int(totals[3]),
    )
    print(report)
    write_json(output("alignment") / "check.json", report)


def run():
    from corpus import run as reconstruct

    reconstruct()
    coverage()
    check_splits()
