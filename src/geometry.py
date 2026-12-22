"""Focal-excluded community fit (F) and nearest resident similarity (R)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from runtime import DATA, output, read_json, reference, write_json
from scipy import sparse
from vectors import vectors


def unit_length(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def alias_groups(names):
    """Collapse just the verified aliases represented in this vocabulary."""
    aliases = read_json(DATA / "contexts/aliases.json")
    groups = {}
    for i, name in enumerate(names):
        groups.setdefault(aliases.get(name, name), []).append(i)
    return {i: np.asarray(ids, dtype=int) for ids in groups.values() if len(ids) > 1 for i in ids}


class Archive:
    """Sparse presence rows are always linked to the embedding index by position."""

    def __init__(self, source):
        root = DATA / "contexts" / source
        self.names, self.E = vectors()
        self.S = unit_length(self.E)
        self.aliases = alias_groups(self.names)
        self.P = sparse.load_npz(root / "presence.npz").tocsr()
        self.meta = pd.read_parquet(root / "contexts.parquet")
        self.ordered = source == "vegetation"
        if self.P.shape != (len(self.meta), len(self.names)) or not self.P.has_canonical_format:
            raise ValueError("Membership alignment or ordering changed")
        self.lexical = np.argsort(np.argsort(self.names, kind="stable"), kind="stable")

    def selection(self, field=None, key=None):
        rows = (
            np.arange(len(self.meta)) if field is None else np.flatnonzero(self.meta[field].eq(key))
        )
        if len(rows) == 0:
            raise ValueError(f"No contexts for {field}={key}")
        # Historical ties are resolved by the string representation of plot IDs.
        ids = self.meta.plot_id.to_numpy()[rows]
        if field is None and self.ordered:
            # This archive is already ordered. Check in small chunks.
            for lo in range(0, len(ids), 50000):
                piece = ids[max(0, lo - 1) : lo + 50000].astype(str)
                if (piece[1:] < piece[:-1]).any():
                    raise ValueError("Expected lexically ordered plot IDs")
            return Geometry(self, self.P, ids)
        order = np.argsort(ids.astype(str), kind="stable")
        return Geometry(self, self.P[rows[order]], ids[order])


class Geometry:
    def __init__(self, archive, P, plot_ids):
        self.a = archive
        self.P = P
        self.ids = plot_ids
        self.columns = P.tocsc()
        self.C = unit_length(np.asarray(P @ archive.E, np.float32))
        self.base_valid = (np.diff(P.indptr) >= 2) & (np.linalg.norm(self.C, axis=1) > 1e-12)
        self.n = int(self.base_valid.sum())

    def focal(self, q):
        return self.a.aliases.get(q, (q,))

    def changes(self, q):
        focal = self.focal(q)
        parts = [
            self.columns.indices[self.columns.indptr[i] : self.columns.indptr[i + 1]] for i in focal
        ]
        hits = parts[0] if len(parts) == 1 else np.unique(np.concatenate(parts))
        if not len(hits):
            return hits, None, None
        residents = self.P[hits]
        residents.data[np.isin(residents.indices, focal)] = 0
        residents.eliminate_zeros()
        # Re-sum the actual remaining members to avoid subtractive rounding.
        total = np.asarray(residents @ self.a.E, np.float32)
        keep = (np.diff(residents.indptr) >= 2) & (np.linalg.norm(total, axis=1) > 1e-12)
        return hits, unit_length(total), keep

    def residents(self, q, i):
        members = self.P.indices[self.P.indptr[i] : self.P.indptr[i + 1]]
        members = members[~np.isin(members, self.focal(q))]
        if len(members) < 2:
            raise ValueError("Insufficient other residents")
        scores = np.clip(self.a.S[members] @ self.a.S[q], -1, 1)
        order = np.lexsort((self.a.lexical[members], -scores))
        return members[order], scores[order]

    @torch.inference_mode()
    def features(self, queries, device="cpu", batch=128):
        """One selected context per query. Return only eligible queries."""
        queries = np.asarray(queries, int)
        records = []
        base = torch.as_tensor(self.C, device=device)
        invalid = torch.as_tensor(~self.base_valid, device=device)
        for start in range(0, len(queries), batch):
            block = queries[start : start + batch]
            Q = torch.as_tensor(self.a.S[block], device=device)
            scores = (Q @ base.T).clamp_(-1, 1)
            scores[:, invalid] = -torch.inf
            occupied = []
            for j, q in enumerate(block):
                hits, changed, keep = self.changes(q)
                occupied.append(len(hits))
                n = self.n
                if len(hits):
                    vals = np.clip(changed @ self.a.S[q], -1, 1)
                    vals[~keep] = -np.inf
                    scores[j, torch.as_tensor(hits, device=device)] = torch.as_tensor(
                        vals, device=device
                    )
                    n += int(keep.sum()) - int(self.base_valid[hits].sum())
                if n < 20:
                    scores[j].fill_(-torch.inf)
            value, index = scores.max(dim=1)
            del scores
            for j, (q, f, i) in enumerate(zip(block, value.cpu().numpy(), index.cpu().numpy())):
                if not np.isfinite(f):
                    continue
                members, similarity = self.residents(q, i)
                records.append(
                    dict(
                        species=self.a.names[q],
                        species_index=int(q),
                        F=float(f),
                        R=float(similarity[0]),
                        selected_plot_ids=int(self.ids[i]),
                        n_plots_used=1,
                        n_other_residents_min=len(members),
                        nearest_species=self.a.names[members[0]],
                        n_original_occupied_plots=occupied[j],
                        focal_contribution_after_exclusion=0,
                    )
                )
            if len(queries) > 5000 and (start // batch + 1) % 100 == 0:
                print(f"Scored {start+len(block):,}/{len(queries):,} species", flush=True)
        return pd.DataFrame(records)

    @torch.inference_mode()
    def alternatives(self, queries, device="cpu", batch=8):
        """Four alternative summaries across valid vegetation plots."""
        total = np.einsum("i,ij->j", self.base_valid, self.C, dtype=np.float64)
        counts = np.bincount(self.P[self.base_valid].indices, minlength=len(self.a.names))
        S = torch.as_tensor(self.a.S, device=device)
        cols = torch.as_tensor(self.P.indices, dtype=torch.long, device=device)
        rows = torch.as_tensor(
            np.repeat(np.arange(len(self.ids)), np.diff(self.P.indptr)), device=device
        )
        for start in range(0, len(queries), batch):
            ids = queries[start : start + batch]
            values = (S[torch.as_tensor(ids, device=device)] @ S.T).clamp_(-1, 1)
            for j, q in enumerate(ids):
                values[j, list(self.focal(q))] = -torch.inf
            maximum = torch.full((len(ids), len(self.ids)), -torch.inf, device=device)
            maximum.scatter_reduce_(1, rows.expand(len(ids), -1), values[:, cols], reduce="amax")
            highest = maximum.cpu().numpy()
            pairwise = values.cpu().numpy()
            for j, q in enumerate(ids):
                hits, changed, keep = self.changes(q)
                valid = self.base_valid.copy()
                acc = total.copy()
                if len(hits):
                    valid[hits] = keep
                    acc -= self.C[hits[self.base_valid[hits]]].sum(0, dtype=np.float64)
                    acc += changed[keep].sum(0, dtype=np.float64)
                n = int(valid.sum())
                if n < 20:
                    continue
                mean = acc / n
                lost = self.P[self.base_valid & ~valid].indices
                present = counts > np.bincount(lost, minlength=len(counts))
                present[list(self.focal(q))] = False
                fit = float(mean @ self.a.S[q])
                yield dict(
                    species=self.a.names[q],
                    n_plots=n,
                    n_pooled_residents=int(present.sum()),
                    plot_mean_similarity=fit,
                    plot_mean_nearest=float(highest[j, valid].mean(dtype=np.float64)),
                    mean_vector_similarity=float(fit / np.linalg.norm(mean)),
                    pooled_nearest=float(pairwise[j, present].max()),
                    focal_members_remaining=0,
                )


def read_ref(name):
    return pd.read_csv(reference(name), float_precision="round_trip")


def compare(actual, expected, fields, tol=2e-6):
    if len(actual) != len(expected):
        raise AssertionError(f"Expected {len(expected)} eligible rows, got {len(actual)}")
    errors = {}
    for col in fields:
        x, y = actual[col].to_numpy(), expected[col].to_numpy()
        if np.issubdtype(x.dtype, np.number):
            errors[col] = float(np.max(np.abs(x - y)))
            np.testing.assert_allclose(x, y, rtol=0, atol=tol, err_msg=col)
        else:
            np.testing.assert_array_equal(x, y, err_msg=col)
    return errors


def run_case(device="cpu"):
    folder = output("geometry")
    case = read_ref("case_FR.csv")
    archive = Archive("expanded")
    local = archive.selection("unit", "AUS.VIC")
    scored = local.features(case.species_index, device)
    errors = compare(scored, case, scored.columns)
    row = scored.iloc[0]
    idx = np.flatnonzero(local.ids == row.selected_plot_ids).item()
    members, values = local.residents(int(row.species_index), idx)
    residents = pd.DataFrame(dict(species=archive.names[members], cosine_similarity=values))
    visible = read_ref("Figure_4_percentile_bands_residents.csv")
    errors.update(compare(residents.head(len(visible)), visible, residents.columns))
    scored.to_csv(folder / "case_FR.csv", index=False)
    residents.to_csv(folder / "case_residents.csv", index=False)
    print(
        f"{row.species} in AUS.VIC, plot {row.selected_plot_ids}, F={row.F:.7f}, "
        f"R={row.R:.7f}, {len(residents)} residents, nearest {row.nearest_species}"
    )
    write_json(folder / "case_check.json", errors)


def run(scope, device="cpu", limit=0, units=None):
    if scope == "case":
        return run_case(device)
    folder = output("geometry")
    archive = Archive("vegetation")
    if scope == "local":
        ref = read_ref("invasion_local_scores.csv")
        if units:
            validate_codes(units, ref.country)
            ref = ref[ref.country.isin(units)]
        pieces = []
        for code, group in ref.groupby("country", sort=False):
            part = archive.selection("country", code).features(group.species_index, device)
            part["country"] = code
            pieces.append(part)
        scored = pd.concat(pieces, ignore_index=True)
        if len(ref) != len(scored):
            raise AssertionError("Lost eligible country queries")
        ref = (
            ref.set_index(["country", "species_index"])
            .loc[pd.MultiIndex.from_frame(scored[["country", "species_index"]])]
            .reset_index()
        )
    else:
        engine = archive.selection()
        if scope == "alternatives":
            ref = read_ref("scores.csv")
            pos = {name: i for i, name in enumerate(archive.names)}
            if limit:
                ref = ref.head(limit)
            ids = np.asarray([pos[name] for name in ref.species], int)
            scored = pd.DataFrame(engine.alternatives(ids, device))
        else:
            ref = read_ref(
                "all_candidates_FR.csv" if scope == "global" else "invasion_global_scores.csv"
            )
            if limit:
                ref = ref.head(limit)
            scored = engine.features(ref.species_index, device)
    scored.to_csv(folder / f"{scope}.csv", index=False)
    fields = scored.columns.intersection(ref.columns)
    equivalent = []
    if scope in ("global", "invasion"):
        # Dot products on different BLAS/GPU kernels can break an exact
        # compositional tie in either direction. Verify both member sets.
        fields = fields.drop("selected_plot_ids")
        diff = np.flatnonzero(
            scored.selected_plot_ids.to_numpy() != ref.selected_plot_ids.to_numpy()
        )
        for j in diff:
            q = int(scored.species_index.iat[j])
            a = int(scored.selected_plot_ids.iat[j])
            b = int(ref.selected_plot_ids.iat[j])

            def signature(pid):
                row = np.flatnonzero(engine.ids == pid).item()
                return np.sort(engine.residents(q, row)[0])

            np.testing.assert_array_equal(
                signature(a),
                signature(b),
                err_msg=f"Different selected residents for {scored.species.iat[j]}",
            )
            equivalent.append(dict(species=scored.species.iat[j], computed=a, reference=b))
        if equivalent:
            print(f"{len(equivalent)} alternate plot IDs with identical remaining members")
    errors = compare(scored, ref, fields)
    write_json(
        folder / f"{scope}_check.json",
        dict(n=len(scored), maximum_absolute_errors=errors, equivalent_plot_ids=equivalent),
    )
    print(f"Matched {len(scored):,} {scope} rows", errors)


def validate_codes(requested, available):
    unknown = set(requested) - set(available)
    if unknown:
        raise ValueError(f"Unknown or ineligible recipients {sorted(unknown)}")
