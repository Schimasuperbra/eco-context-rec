"""Unit and country status joins for the application rankings."""
import numpy as np
import pandas as pd

from .common import country_members, iso3


class StatusLookup:
    """Keep unit naturalisation, country assessments, and plot occurrence distinct."""

    def __init__(self, store):
        self.gl_unit = {}
        self.gl_country_only = {}
        self.native_unit = {}
        self.native_country = {}
        self.gl_global = set(store.glonaf.species)
        self.gisd_global = set(store.gisd.loc[store.gisd.invasiveness == "invasive", "species"])
        for (sp, u) in store.glonaf[["species", "unit"]].itertuples(index=False):
            self.gl_unit.setdefault(u, set()).add(sp)
            if "." not in u:
                self.gl_country_only.setdefault(u, set()).add(sp)
        for (sp, u) in store.natives[["species", "unit"]].itertuples(index=False):
            (self.native_unit if "." in u else self.native_country).setdefault(u, set()).add(sp)
        self.assessment = {}
        self.inv_country = {}
        for ((sp, ct), g) in store.gisd.groupby(["species", "country"]):
            est = set(g.establishment)
            inv = set(g.loc[g.establishment == "alien", "invasiveness"])
            if "native" in est:
                self.native_country.setdefault(ct, set()).add(sp)
            if "native" in est and "alien" in est:
                status = "conflicting_establishment"
            elif "native" in est:
                status = "native_record"
            elif "invasive" in inv:
                status = "invasive"
            elif "notinvasive" in inv:
                status = "not_invasive"
            else:
                status = "unassessed"
            self.assessment[sp, ct] = status
            self.inv_country[sp, ct] = "invasive" in inv

    def annotate(self, species, unit):
        country = iso3(unit)
        countries = country_members(unit)
        species = list(species)

        def union_values(mapping):
            return set().union(*(mapping.get(ct, set()) for ct in countries))

        country_naturalised = union_values(self.gl_country_only)
        country_native = union_values(self.native_country)

        def assessment_for(sp):
            values = [self.assessment.get((sp, ct), "unassessed") for ct in countries]
            if "conflicting_establishment" in values:
                return "conflicting_establishment"
            if "native_record" in values:
                return "native_record"
            if "invasive" in values:
                return "invasive"
            if values and all((v == "not_invasive" for v in values)):
                return "not_invasive"
            return "unassessed"

        composite_assessment = [assessment_for(s) for s in species]
        composite_invasive = [
            any((self.inv_country.get((s, ct), False) for ct in countries)) for s in species
        ]
        df = pd.DataFrame({"species": species, "unit": unit, "country": country})
        df["glonaf_naturalised_unit"] = [s in self.gl_unit.get(unit, set()) for s in species]
        df["glonaf_naturalised_country_only"] = [
            s in country_naturalised and unit not in countries for s in species
        ]
        df["glonaf_naturalised_anywhere"] = [s in self.gl_global for s in species]
        df["native_record_unit"] = [s in self.native_unit.get(unit, set()) for s in species]
        df["native_record_country"] = [s in country_native for s in species]
        df["gisd_invasive_anywhere"] = [s in self.gisd_global for s in species]
        df["gisd_assessment_country"] = composite_assessment
        df["gisd_invasive_country"] = composite_invasive
        is_single_country_unit = len(countries) == 1 and unit == country
        df["gisd_assessment_unit"] = (
            composite_assessment if is_single_country_unit else "not_available_at_unit_scale"
        )
        df["record_status"] = np.select(
            [
                df.native_record_unit,
                df.native_record_country,
                df.gisd_invasive_country,
                df.glonaf_naturalised_unit,
                df.glonaf_naturalised_country_only,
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
        return df
