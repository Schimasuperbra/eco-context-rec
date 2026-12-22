"""Application-only floristic status corrections with explicit taxon joins.

Status records are joined across documented synonyms. Model inputs, species
identifiers, embeddings, model fits and held-out evaluation labels are retained.
Floristic additions remain separate from the GloNAF and GISD source columns.
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from native_status_revision import NativePolicy, bool_series, read_csv
from runtime import CODE

HERE = CODE
VERSION = "application-status-20261027-v2"
DEFAULT_EVIDENCE = HERE / "evidence/native_status_verified.csv"
DEFAULT_UNITS = HERE / "evidence/unit_country_verified.csv"
DEFAULT_TAXA = HERE / "evidence/taxon_status_synonyms_verified.csv"
DEFAULT_LOCAL = HERE / "evidence/local_status_verified.csv"
BOOL_RECORDS = (
    "glonaf_naturalised_unit",
    "glonaf_naturalised_country_only",
    "glonaf_naturalised_anywhere",
    "native_record_unit",
    "native_record_country",
    "gisd_invasive_anywhere",
    "gisd_invasive_country",
)


def combine_assessments(values):
    values = set(values)
    if "conflicting_establishment" in values or (
        "native_record" in values and values.intersection({"invasive", "not_invasive"})
    ):
        return "conflicting_establishment"
    for value in ("native_record", "invasive", "not_invasive"):
        if value in values:
            return value
    return "unassessed"


class ApplicationStatusPolicy(NativePolicy):
    def __init__(
        self,
        evidence=DEFAULT_EVIDENCE,
        unit_crosswalk=DEFAULT_UNITS,
        taxon_crosswalk=DEFAULT_TAXA,
        audit_dir=None,
        local_status=DEFAULT_LOCAL,
    ):
        super().__init__(evidence, unit_crosswalk, taxon_crosswalk, audit_dir)
        self.local_status_path = Path(local_status).resolve()
        self.synonym_groups = defaultdict(set)
        for (source, accepted) in self.aliases.items():
            self.synonym_groups[accepted].update([source, accepted])
        frame = read_csv(
            self.local_status_path,
            [
                "accepted_name",
                "unit",
                "country",
                "status",
                "source",
                "source_url",
                "accessed_at",
                "verified",
                "required",
            ],
        )
        self.local_records = []
        seen = set()
        for row in frame.to_dict("records"):
            name = self.resolve_name(row["accepted_name"])
            (unit, country) = (row["unit"].upper().strip(), row["country"].upper().strip())
            if self.unit_country.get(unit) != country or unit == country:
                raise ValueError(
                    "Supplemental local status needs a verified subunit-country mapping."
                )
            if row["status"] not in {
                "naturalised",
                "introduced",
                "uncertain",
                "mixed_native_introduced",
            }:
                raise ValueError("Unsupported local status; no status is inferred from absence.")
            if (
                not bool_series(pd.Series([row["verified"]])).iloc[0]
                or not row["source_url"]
                or (not row["source"])
            ):
                raise ValueError("Local status records need verified evidence and a source URL.")
            if not re.fullmatch("\\d{4}-\\d{2}-\\d{2}", row["accessed_at"]):
                raise ValueError("Local status records need a YYYY-MM-DD access date.")
            if (name, unit) in seen:
                raise ValueError("Duplicate local status record; resolve the evidence explicitly.")
            seen.add((name, unit))
            self.local_records.append(
                dict(
                    row,
                    accepted_name=name,
                    unit=unit,
                    country=country,
                    required=bool(bool_series(pd.Series([row["required"]])).iloc[0]),
                )
            )
        self.local_observed = set()
        self.status_corrections = []
        self.required_lookup_check = None

    def join_synonym_records(self, lookup, original_annotate, frame, unit):
        result = frame.copy()
        result["status_taxon"] = result.species.map(self.resolve_name)
        result["status_synonym_join_applied"] = False
        active = set(result.status_taxon).intersection(self.synonym_groups)
        if not active:
            return result
        query = sorted(set().union(*(self.synonym_groups[n] for n in active)))
        extra = original_annotate(lookup, query, unit)
        extra["status_taxon"] = extra.species.map(self.resolve_name)
        for (canonical, part) in extra.groupby("status_taxon", sort=False):
            ix = result.index[result.status_taxon.eq(canonical)]
            if not len(ix):
                continue
            before = result.loc[ix, [*BOOL_RECORDS, "gisd_assessment_country"]].copy()
            for column in BOOL_RECORDS:
                result.loc[ix, column] = bool(bool_series(part[column]).any())
            value = combine_assessments(part.gisd_assessment_country)
            result.loc[ix, "gisd_assessment_country"] = value
            single = result.loc[ix, "unit"].eq(result.loc[ix, "country"])
            if single.any():
                result.loc[ix[single.to_numpy()], "gisd_assessment_unit"] = value
            changed = (
                result.loc[ix, [*BOOL_RECORDS, "gisd_assessment_country"]].ne(before).any(axis=1)
            )
            result.loc[ix, "status_synonym_join_applied"] = changed.to_numpy()
        result["record_status"] = np.select(
            [
                result.native_record_unit,
                result.native_record_country,
                result.gisd_invasive_country,
                result.glonaf_naturalised_unit,
                result.glonaf_naturalised_country_only,
            ],
            [
                "native_unit_record",
                "native_country_record",
                "invasive_country_record",
                "naturalised_unit_record",
                "naturalised_country_only_record",
            ],
            default="no_naturalisation_or_invasion_record_for_unit",
        )
        return result

    def annotate(self, original, unit=None):
        result = super().annotate(original, unit)
        if result.empty:
            return result
        unit = str(unit or result.unit.iloc[0]).upper()
        canonical = result.species.map(self.resolve_name)
        result["local_establishment_record"] = False
        result["local_origin_evidence_status"] = ""
        result["local_status_evidence_urls"] = ""
        result["gisd_assessment_country_before_local_overlay"] = result.gisd_assessment_country
        for record in self.local_records:
            if record["unit"] != unit:
                continue
            mask = canonical.eq(record["accepted_name"])
            if not mask.any():
                continue
            self.local_observed.add((record["accepted_name"], unit))
            result.loc[mask, "local_origin_evidence_status"] = record["status"]
            result.loc[mask, "local_status_evidence_urls"] = record["source_url"]
            if record["status"] in {"naturalised", "introduced"}:
                result.loc[mask, "local_establishment_record"] = True
                conflict = mask & (
                    result.native_record_unit
                    | result.native_record_country
                    | result.origin_status.eq("conflicting_records")
                )
                clean = mask & ~conflict
                result.loc[clean, "origin_status"] = "alien_local_record"
                result.loc[clean, "record_status"] = "local_floristic_alien_record"
                result.loc[clean, "origin_needs_verification"] = False
                result.loc[conflict, "origin_status"] = "conflicting_records"
                result.loc[conflict, "gisd_assessment_country"] = "conflicting_establishment"
            elif record["status"] == "mixed_native_introduced":
                result.loc[mask, "origin_status"] = "conflicting_records"
                result.loc[mask, "record_status"] = "mixed_origin_taxon"
                result.loc[mask, "gisd_assessment_country"] = "conflicting_establishment"
                result.loc[mask, "origin_needs_verification"] = True
            else:
                clear = mask & ~(
                    result.native_record_unit
                    | result.native_record_country
                    | result.origin_status.eq("conflicting_records")
                )
                result.loc[clear, "origin_status"] = "unknown"
                result.loc[clear, "record_status"] = "uncertain_local_origin"
                result.loc[mask, "origin_needs_verification"] = True
        result["origin_policy_version"] = VERSION
        if self.calls:
            counts = result.origin_status.value_counts().to_dict()
            for name in (
                "native_local_record",
                "native_country_record",
                "alien_local_record",
                "alien_country_record",
                "unknown",
                "conflicting_records",
            ):
                self.calls[-1]["n_" + name] = int(counts.get(name, 0))
        changed = result.local_origin_evidence_status.ne("")
        if "status_synonym_join_applied" in result:
            changed |= result.status_synonym_join_applied
        columns = [
            "species",
            "unit",
            "country",
            "origin_status",
            "record_status",
            "local_origin_evidence_status",
            "local_status_evidence_urls",
            "local_establishment_record",
        ]
        self.status_corrections.extend(result.loc[changed, columns].to_dict("records"))
        return result
