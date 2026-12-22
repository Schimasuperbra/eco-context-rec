"""Audited origin-status overlay for the existing invasion application.

This module does not fit models, relabel training outcomes or infer that an
unrecorded native status is alien. Supplied evidence is joined by exact accepted
name and explicit geographic code. An unknown origin remains unknown.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from runtime import CODE

VERSION = "native-status-20261027-v1"
HERE = CODE
DEFAULT_EVIDENCE = HERE / "evidence/native_status_verified.csv"
DEFAULT_UNITS = HERE / "evidence/unit_country_verified.csv"
REQUIRED_FRAME = {
    "species",
    "unit",
    "country",
    "native_record_unit",
    "native_record_country",
    "glonaf_naturalised_unit",
    "glonaf_naturalised_country_only",
    "gisd_assessment_country",
    "gisd_invasive_country",
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_name(value):
    """Case/Unicode/whitespace only; never guess synonyms or strip authorities."""
    return " ".join(unicodedata.normalize("NFKC", str(value)).split()).casefold()


def bool_series(values):
    if pd.api.types.is_bool_dtype(values):
        return values.astype(bool)
    tokens = values.astype(str).str.strip().str.lower()
    if not tokens.isin(["true", "false", "1", "0"]).all():
        raise ValueError("Boolean columns contain missing or non-boolean values.")
    return tokens.isin(["true", "1"])


def read_csv(path, columns):
    frame = pd.read_csv(path, keep_default_na=False, dtype=str)
    missing = set(columns) - set(frame)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return frame


class NativePolicy:
    def __init__(
        self,
        evidence=DEFAULT_EVIDENCE,
        unit_crosswalk=DEFAULT_UNITS,
        taxon_crosswalk=None,
        audit_dir=None,
    ):
        self.evidence_path = Path(evidence).resolve()
        self.unit_path = Path(unit_crosswalk).resolve()
        self.taxon_path = Path(taxon_crosswalk).resolve() if taxon_crosswalk else None
        self.audit_dir = Path(audit_dir).resolve() if audit_dir else None
        self.aliases = {}
        if self.taxon_path:
            tx = read_csv(
                self.taxon_path, ["source_name", "accepted_name", "source_url", "verified"]
            )
            for row in tx.to_dict("records"):
                if not bool_series(pd.Series([row["verified"]])).iloc[0] or not row["source_url"]:
                    raise ValueError("Taxon crosswalk rows require verified=true and a source URL.")
                (src, dst) = (
                    canonical_name(row["source_name"]),
                    canonical_name(row["accepted_name"]),
                )
                if not src or not dst or (src in self.aliases and self.aliases[src] != dst):
                    raise ValueError(f"Ambiguous or blank taxon mapping: {src!r}")
                self.aliases[src] = dst
            if any(
                (dst in self.aliases and self.aliases[dst] != dst for dst in self.aliases.values())
            ):
                raise ValueError(
                    "Taxon mappings must point directly to accepted names, not alias chains."
                )
        units = read_csv(self.unit_path, ["unit", "country", "source", "verified"])
        self.unit_country = {}
        for row in units.to_dict("records"):
            (unit, country) = (row["unit"].strip().upper(), row["country"].strip().upper())
            if not bool_series(pd.Series([row["verified"]])).iloc[0] or not row["source"]:
                raise ValueError("Unit crosswalk rows require verified=true and a source.")
            if not unit or not re.fullmatch("[A-Z]{3}", country):
                raise ValueError("Evidence requires explicit unit codes and one ISO3 country code.")
            if unit in self.unit_country and self.unit_country[unit] != country:
                raise ValueError(f"Ambiguous unit-to-country mapping: {unit}")
            self.unit_country[unit] = country
        evidence_frame = read_csv(
            self.evidence_path,
            [
                "accepted_name",
                "unit",
                "country",
                "status",
                "scope",
                "source",
                "source_url",
                "accessed_at",
                "verified",
                "required",
            ],
        )
        self.records = []
        self.local = defaultdict(set)
        self.country_explicit = defaultdict(set)
        self.country_from_local = defaultdict(set)
        self.sources = defaultdict(set)
        for row in evidence_frame.to_dict("records"):
            sp = self.resolve_name(row["accepted_name"])
            (unit, country) = (row["unit"].strip().upper(), row["country"].strip().upper())
            if row["status"].strip().lower() != "native":
                raise ValueError("This minimal overlay accepts confirmed native evidence only.")
            if not bool_series(pd.Series([row["verified"]])).iloc[0]:
                raise ValueError("Unverified native evidence cannot change screening eligibility.")
            if (
                not row["source"]
                or not row["source_url"]
                or (not re.fullmatch("\\d{4}-\\d{2}-\\d{2}", row["accessed_at"]))
            ):
                raise ValueError("Native evidence needs source, URL and YYYY-MM-DD access date.")
            if self.unit_country.get(unit) != country:
                raise ValueError(f"Native evidence lacks a verified unit-country mapping: {unit}")
            scope = row["scope"].strip().lower()
            if scope == "unit":
                if unit == country:
                    raise ValueError("Country-level evidence must use scope=country.")
                self.local[unit].add(sp)
                self.country_from_local[country].add(sp)
            elif scope == "country":
                if unit != country:
                    raise ValueError("Country evidence must name the ISO3 country as its unit.")
                self.country_explicit[country].add(sp)
            else:
                raise ValueError("scope must be unit or country.")
            row = dict(row, accepted_name=sp, unit=unit, country=country, scope=scope)
            row["required"] = bool(bool_series(pd.Series([row["required"]])).iloc[0])
            self.records.append(row)
            self.sources[sp, unit].add(row["source_url"])
        if not self.records:
            raise ValueError("At least one verified native record is required.")
        self.calls = []
        self.new_exclusions = []
        self.observed_records = set()

    def resolve_name(self, value):
        name = canonical_name(value)
        return self.aliases.get(name, name)

    def annotate(self, original, unit=None):
        missing = REQUIRED_FRAME - set(original)
        if missing:
            raise ValueError(f"Unsupported upstream status schema; missing {sorted(missing)}")
        frame = original.copy()
        if frame.empty:
            return frame
        units = set(frame.unit.astype(str).str.upper())
        if len(units) != 1:
            raise ValueError("Annotate one exact recipient at a time.")
        unit = str(unit or next(iter(units))).upper()
        if units != {unit}:
            raise ValueError("Annotation result and requested unit disagree.")
        observed_countries = set(frame.country.astype(str).str.upper())
        if unit in self.unit_country and observed_countries != {self.unit_country[unit]}:
            raise ValueError(
                f"Upstream country assignment conflicts with verified native crosswalk: {unit}"
            )
        for name in REQUIRED_FRAME:
            if name not in {"species", "unit", "country", "gisd_assessment_country"}:
                frame[name] = bool_series(frame[name])
        names = frame.species.map(self.resolve_name)
        old_unit = frame.native_record_unit.copy()
        old_country = frame.native_record_country.copy()
        local_names = self.local.get(unit, set())
        country = self.unit_country.get(unit)
        country_names = self.country_explicit.get(country or unit, set())
        if unit in self.country_from_local:
            country_names = country_names | self.country_from_local[unit]
        added_local = names.isin(local_names)
        added_country = names.isin(country_names)
        frame["native_record_unit"] = old_unit | added_local
        frame["native_record_country"] = old_country | added_country
        is_country_query = unit in self.unit_country and unit == self.unit_country[unit]
        alien_local = frame.glonaf_naturalised_unit.copy()
        if is_country_query:
            alien_local |= frame.gisd_assessment_country.isin(["invasive", "not_invasive"])
        alien_country = frame.glonaf_naturalised_country_only | frame.gisd_assessment_country.isin(
            ["invasive", "not_invasive"]
        )
        same_grain_native = (
            frame.native_record_unit | frame.native_record_country & is_country_query
        )
        conflict = (
            frame.gisd_assessment_country.eq("conflicting_establishment")
            | same_grain_native & alien_local
        )
        frame["origin_status"] = np.select(
            [
                conflict,
                frame.native_record_unit,
                frame.native_record_country,
                frame.gisd_assessment_country.eq("native_record"),
                alien_local,
                alien_country,
            ],
            [
                "conflicting_records",
                "native_local_record",
                "native_country_record",
                "native_country_record",
                "alien_local_record",
                "alien_country_record",
            ],
            default="unknown",
        )
        frame["origin_needs_verification"] = frame.origin_status.isin(
            ["unknown", "alien_country_record", "native_country_record", "conflicting_records"]
        )
        frame["origin_policy_version"] = VERSION
        frame["native_evidence_added"] = added_local & ~old_unit | added_country & ~old_country
        frame["native_evidence_scope"] = np.select(
            [added_local, added_country], ["unit", "country"], default=""
        )
        urls = {}
        for r in self.records:
            relevant = (
                r["scope"] == "unit"
                and r["unit"] == unit
                or (r["scope"] == "country" and r["country"] == (country or unit))
                or unit == r["country"]
            )
            if relevant:
                urls.setdefault(r["accepted_name"], set()).add(r["source_url"])
        frame["native_evidence_urls"] = names.map(
            {s: " | ".join(sorted(v)) for (s, v) in urls.items()}
        ).fillna("")
        if "record_status" not in frame:
            frame["record_status"] = "no_naturalisation_or_invasion_record_for_unit"
        frame.loc[frame.native_record_country, "record_status"] = "native_country_record"
        frame.loc[frame.native_record_unit, "record_status"] = "native_unit_record"
        frame.loc[conflict, "record_status"] = "conflicting_establishment"
        frame.loc[conflict, "gisd_assessment_country"] = "conflicting_establishment"
        changed = frame[frame.native_evidence_added]
        if len(changed):
            cols = [
                "species",
                "unit",
                "country",
                "native_record_unit",
                "native_record_country",
                "origin_status",
                "native_evidence_scope",
                "native_evidence_urls",
            ]
            self.new_exclusions.extend(changed[cols].to_dict("records"))
        matched_names = set(names)
        for r in self.records:
            if r["unit"] == unit and r["accepted_name"] in matched_names:
                self.observed_records.add((r["accepted_name"], unit))
        counts = frame.origin_status.value_counts().to_dict()
        self.calls.append(
            dict(
                call=len(self.calls) + 1,
                unit=unit,
                n_annotated=len(frame),
                n_native_added=int(frame.native_evidence_added.sum()),
                **{
                    f"n_{k}": int(counts.get(k, 0))
                    for k in [
                        "native_local_record",
                        "native_country_record",
                        "alien_local_record",
                        "alien_country_record",
                        "unknown",
                        "conflicting_records",
                    ]
                },
            )
        )
        return frame
