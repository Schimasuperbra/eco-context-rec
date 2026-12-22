"""Numerical data for the main and supplementary figure panels."""
import csv
import re

import numpy as np
from runtime import reference as newfile


def array(name):
    with newfile(name).open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.reader(stream))


def rows(name):
    a = array(name)
    return [dict(zip(a[0], row)) for row in a[1:]]


docs = {}


def cast(x):
    if type(x) != str:
        return x
    if x.lower() in ("true", "false"):
        return x.lower() == "true"
    if x in ("", "nan", "NaN"):
        return None
    if re.fullmatch(r"-?(0|[1-9]\d*)", x):
        return int(x)
    if re.fullmatch(r"-?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?", x) and len(x) < 26:
        return float(x)
    return x


def block(heading, src, rowsrc=None, columns=None, where=None, note=""):
    if rowsrc is None:
        f = newfile(src)
        a = array(src)
        source = f.name
    else:
        a = rowsrc
        source = src
    if where:
        a = [a[0]] + [row for row in a[1:] if where(dict(zip(a[0], row)))]
    if columns:
        ids = [a[0].index(k) for k in columns]
        a = [[r[i] for i in ids] for r in a]
    a = [a[0]] + [[cast(x) for x in r] for r in a[1:]]
    assert len(a) > 1 and all(len(r) == len(a[0]) for r in a), (src, len(a))
    return {"heading": heading, "source": source, "note": note, "array": a}


def box(vals):
    v = np.array(vals)
    q = np.quantile(v, [0.25, 0.5, 0.75])
    w = 1.5 * (q[2] - q[0])
    return [len(vals), *q, min(v[v >= q[0] - w]), max(v[v <= q[2] + w])]


def boxblock(title, fname, keys):
    a = rows(fname)
    b = [["indicator", "invasive", "n", "q1", "med", "q3", "whislo", "whishi"]]
    for field in keys:
        for code in ("0", "1"):
            b.append(
                [field, int(code), *box([float(r[field]) for r in a if r["invasive"] == code])]
            )
    return block(
        title,
        fname,
        b,
        note="Whiskers end at the most extreme observations within 1.5 interquartile ranges of the box.",
    )


def association(tab, fname, axes, titles, assoc, leg, p1, p2, allkeys=None):
    if tab == "Naturalisation":
        b = block(
            p1 + "   Naturalisation boxplots",
            "naturalisation_boxplot_statistics.csv",
            note="The reference group lacks a recorded naturalisation. F and R use the same assemblage.",
        )
    else:
        b = boxblock(p1 + "   " + leg + " boxplots", fname, allkeys or axes)
    blocks = [b]
    for axis, title, parts in zip(axes, titles, p2):
        blocks.append(
            block(
                parts + "   " + title + " by quantile",
                axis + "_bins.csv",
                note="p is the recorded proportion. The lower and upper limits give its 95% confidence interval.",
            )
        )
        blocks.append(
            block(
                parts + "   " + title + " logistic fit",
                axis + "_curve.csv",
                note="x is the score. Fitted proportions and 95% confidence limits are on the 0–1 scale.",
            )
        )
    blocks.append(
        block(
            "Odds ratios per standard deviation",
            assoc,
            where=(lambda r: r["axis"] in axes) if tab == "Plot data" else None,
        )
    )
    return blocks


docs["2"] = {
    "Naturalisation": association(
        "Naturalisation",
        None,
        ["naturalisation_F", "naturalisation_R"],
        ["Community fit", "Nearest-resident similarity"],
        "naturalisation_associations.csv",
        "Naturalisation",
        "a, c",
        ["b", "d"],
    ),
    "Invasion": association(
        "Invasion",
        "invasion_global_scores.csv",
        ["invasion_fit", "invasion_analogue"],
        ["Community fit", "Nearest-resident similarity"],
        "Supplementary_Table_5a_invasion_associations.csv",
        "Invasive designation",
        "e, g",
        ["f", "h"],
        ["F", "R"],
    ),
    "Catalogue": [
        block(
            "i, j   Distribution summaries",
            "FR_group_summaries.csv",
            where=lambda r: r["group"] in ("Invasive", "Other naturalised", "Neither register"),
            note="The three register groups are mutually exclusive. Summary scores retain their original precision.",
        ),
        block(
            "i, j   Density coordinates",
            "full_candidate_density_curves.csv",
            note="The full entry-level table is all_candidates_FR.csv in Supplementary Data 2.",
        ),
    ],
}
docs["3"] = {}
for nat in (True, False):
    b = [
        block(
            ("b   Pooled naturalisation PU-AUC" if nat else "d   Pooled invasion AUC"),
            (
                "naturalisation_pooled_country_PU_AUC.csv"
                if nat
                else "Supplementary_Table_5b_invasion_AUC.csv"
            ),
            note="Pooled scores and 95% country-bootstrap intervals describe associations within the observed cohort.",
        )
    ]
    for fld, kind in zip(
        ["F", "R"] if nat else ["fit", "analogue"], ("Community fit", "Nearest-resident similarity")
    ):
        file = (
            "naturalisation_" + fld + "_quintiles.csv"
            if nat
            else "invasion_country_" + fld + "_bins.csv"
        )
        part = block(
            ("a" if nat else "c") + "   " + kind + " by quintile",
            file,
            note="Deviations and Wilson interval limits are shown in percentage points relative to the pooled proportion.",
        )
        d = part["array"]
        data = d[1:]
        bl = sum(r[5] for r in data) / sum(r[4] for r in data)
        has = "difference_percentage_points" in d[0]
        if not has:
            d[0].append("difference_percentage_points")
        d[0].extend(["difference_low_pp", "difference_high_pp"])
        for r in data:
            if not has:
                r.append(100 * (r[6] - bl))
            assert abs(100 * (r[6] - bl) - r[9]) < 1e-8
            r.extend([100 * (r[7] - bl), 100 * (r[8] - bl)])
        b.append(part)
    docs["3"]["Naturalisation" if nat else "Invasion"] = b
corp = array("corpus_counts.csv")
cover = array("regional_coverage.csv")
docs["S1"] = {
    "Corpus": [
        block(
            "a   Input and training contexts",
            "Corpus counts by source before and after the three-entry filter",
            corp,
        )
    ],
    "Coverage": [
        block(
            "b   Recipient context counts",
            "Vegetation plots and GBIF cells, tier 1 before focal exclusion",
            cover,
        ),
        block(
            "c   Candidate and held-out positive support",
            "Supplementary_Table_1_candidate_support.csv",
            where=lambda r: r["analysis"] == "full"
            and r["tier"] == "1.0"
            and r["split"] in ("cold_region", "cold_species"),
            note="Tier 1 of the full archive. The held-out-region and held-out-species partitions contain 126 and 625 regions.",
        ),
    ],
}
for sid, v, titles, leg in [
    (
        "S2",
        ["plot_mean_similarity", "plot_mean_nearest"],
        ["Mean plot similarity", "Mean nearest-resident similarity"],
        "Mean plot scores",
    ),
    (
        "S3",
        ["mean_vector_similarity", "pooled_nearest"],
        ["Mean-vector similarity", "Pooled nearest-resident similarity"],
        "Pooled reference",
    ),
]:
    docs[sid] = {
        "Plot data": association(
            "Plot data", "scores.csv", v, titles, "associations.csv", leg, "a, c", ["b", "d"]
        )
    }
docs["S4"] = {
    "Recall": [
        block(
            "Recovery of known invaders",
            "Supplementary_Table_6_invasion_screening.csv",
            where=lambda r: r["metric"] in ("recall_at_10", "recall_at_100"),
            note="Recall at 10 and 100 is plotted as a percentage. Means and confidence limits are fractions.",
        )
    ]
}
docs["S5"] = {
    "Retrieval curves": [
        block(
            "Country-held-out retrieval",
            "Supplementary_Figure_5_retrieval_curves.csv",
            note="k is the number screened. Mean recovery and bootstrap limits are given as fractions.",
        )
    ]
}
docs["S6"] = {
    "Paired differences": [
        block(
            "Paired differences in held-out countries",
            "Supplementary_Table_8_paired_contrasts.csv",
            where=lambda r: r["metric"].startswith("recall_at_")
            and r["reference"] in ("fr_linear", "fr_nonlinear", "naturalisation_transfer"),
            note="Differences are invasion model minus comparator. Multiply recall differences by 100 for percentage points.",
        )
    ]
}
docs["S7"] = {
    "Target agreement": [
        block("a, b   Agreement across regions", "method_agreement_summary.csv"),
        block(
            "a, b   Regional comparisons of the two targets",
            "method_agreement_per_region.csv",
            where=lambda r: r["corpus"] == "all_known",
            note="The 957 regions use vegetation plots and GBIF cells. Plot-only comparisons are in Supplementary Data 6.",
        ),
    ]
}
docs["S8"] = {
    "Source agreement": [
        block("a, b   Agreement across regions", "source_agreement_summary.csv"),
        block(
            "a, b   Regional comparisons of the two vegetation sources",
            "source_agreement_per_region.csv",
        ),
    ]
}
docs["S9"] = {
    "Register composition": [
        block(
            "Regional top-ten positions by register status",
            "register_composition.csv",
            note="Each target includes 9,570 list positions. Percent is on the 0–100 scale.",
        )
    ]
}


def xblock(n, tab, j=0):
    a = docs[str(n)][tab][j]["array"]
    return [dict(zip(a[0], r)) for r in a[1:]]
