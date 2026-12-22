"""Similarity associations and catalogue contrasts."""
import math

from .plates import (
    BLUE,
    DARK,
    GREY,
    INK,
    LT,
    ORANGE,
    SUB,
    TEAL,
    VL,
    WHITE,
    Axis,
    Plate,
    one,
    pale,
    subset,
)
from .values import rows, xblock


def boxset(c, a, stats, cols):
    for i, rec in enumerate(stats):
        x = a.xx(i + 0.5)
        u = a.w * 0.114
        q1, med, q3, lo, hi = [a.yy(float(rec[k])) for k in ("q1", "med", "q3", "whislo", "whishi")]
        assert a.y <= hi <= q3 <= med <= q1 <= lo <= a.bottom, (a.ylim, rec)
        c.line(x, lo, x, hi, DARK, 0.6)
        for y in (lo, hi):
            c.line(x - u * 0.55, y, x + u * 0.55, y, DARK, 0.6)
        c.rect(x - u, q3, 2 * u, q1 - q3, pale(cols[i], 0.77), DARK, 0.53)
        c.line(x - u, med, x + u, med, DARK, 0.96)


def logfit(c, a, base, cv, bins, assoc, yt, xt, xl, s=6.1, log=False):
    values = [tuple(float(r[k]) for k in ["x", "p", "lo", "hi"]) for r in cv]
    assert (
        max(v[3] * 100 for v in values) <= a.ylim[1]
        and min(v[0] for v in values) >= a.xlim[0]
        and max(v[0] for v in values) <= a.xlim[1]
    ), (a.xlim, a.ylim)

    def transform(v):
        return math.log10(v) if log else v

    if log:
        a.ylim = (-4.4, 1.8)
        for x, p, lo, hi in values:
            assert a.ylim[0] <= transform(lo * 100) < transform(hi * 100) <= a.ylim[1]
    a.shade([(x, transform(100 * lo), transform(100 * hi)) for x, p, lo, hi in values], "#D5E4EC")
    a.refy(transform(base), "#57656D", 0.54, [2.2, 1.8])
    if log:
        a.axes(
            xt,
            [-4, -3, -2, -1, 0, 1],
            xl,
            "",
            ym=["0.0001", "0.001", "0.01", "0.1", "1", "10"],
            sz=s,
            ts=6.35,
        )
    else:
        a.axes(xt, yt, xl, "", sz=s, ts=6.35)
    a.curve([(x, transform(100 * p)) for x, p, lo, hi in values], INK, 1)
    for r in bins:
        x, p, lo, hi = map(lambda k: float(r[k]), ("x", "p", "lo", "hi"))
        a.c.ci(
            a.xx(x),
            a.yy(transform(p * 100)),
            a.yy(transform(lo * 100)),
            a.yy(transform(hi * 100)),
            INK,
            1.27,
            fill=None,
            cap=1.1,
            lw=0.58,
        )
    odds = [float(assoc[k]) for k in ("or_per_sd", "or_lo", "or_hi")]
    c.text(a.x + 5, a.y + 8.8, "OR %.2f" % odds[0], 6.3, "B")
    c.text(a.x + 5, a.y + 17.1, "95%% CI %.2f–%.2f" % tuple(odds[1:]), 6.0, "A")


def status(c, y, title, desc):
    end = c.text(2, y, title, 7, "B")
    c.text(end + 12, y, desc, 6.35, "A", col=SUB)
    c.line(2, y + 4.3, c.w - 3, y + 4.3, LT, 0.48)


def catalogue(c, y):
    status(
        c,
        y,
        "Global candidate catalogue",
        "99,715 name entries matched to vegetation plots worldwide",
    )
    summ = rows("FR_group_summaries.csv")
    den = rows("full_candidate_density_curves.csv")
    for i, ind in enumerate(["F", "R"]):
        x = 2 + 257 * i
        h = 76
        c.panel(x, y + 17, "ij"[i], ["Community fit (F)", "Nearest-resident similarity (R)"][i])
        a = Axis(c, x + 25, y + 25, 211, h, (0, 3), (0.2, 1.01))
        a.axes([], [0.2, 0.4, 0.6, 0.8, 1], ym=lambda t: "%.1f" % t)
        mx = max(float(r["density"]) for r in den if r["indicator"] == ind)
        for j, (g, col) in enumerate(
            zip(["Neither register", "Other naturalised", "Invasive"], [GREY, BLUE, ORANGE])
        ):
            x0 = a.xx(0.5 + j)
            r = one(summ, indicator=ind, group=g)
            values = [
                (float(d["value"]), float(d["density"]))
                for d in subset(den, indicator=ind, group=g)
                if float(d["density"]) > 0
            ]
            coords = [(x0 - 20.5 * d / mx, a.yy(v)) for v, d in values] + [
                (x0 + 20.5 * d / mx, a.yy(v)) for v, d in values[::-1]
            ]
            c.path(coords, col if j else "#748492", 0.64, pale(col, 0.62), True)
            c.line(x0, a.yy(float(r["q25"])), x0, a.yy(float(r["q75"])), DARK, 1.58)
            c.dot(x0, a.yy(float(r["median"])), 1.78, WHITE, DARK, 0.59)
            c.mid(x0, a.bottom + 10, g, 6.1)
            c.mid(x0, a.bottom + 18, "n = " + format(int(r["n"]), ","), 5.9, col=SUB)


def second():
    c = Plate(2, 416)
    for i, (tag, title, n, let) in enumerate(
        [
            (
                "Naturalisation",
                "Naturalisation records",
                "8,273,654 species–country pairs across 83 countries",
                "abcd",
            ),
            (
                "Invasion",
                "Invasive designation",
                "11,899 naturalised species matched to vegetation plots worldwide",
                "efgh",
            ),
        ]
    ):
        y = 9 + 141 * i
        status(c, y, title, n)
        st = xblock(2, tag)
        ass = xblock(2, tag, 5)
        for j, (name, ind) in enumerate(
            zip(["Community fit", "Nearest-resident similarity"], ["F", "R"])
        ):
            g = 2 + j * 257
            c.panel(g, y + 17, let[2 * j], name + " (" + ind + ")", 6.55)
            c.panel(
                g + 117,
                y + 17,
                let[2 * j + 1],
                ["Records (%) on a log scale", "Invasive designations (%)"][i],
                6.55,
            )
            yl = (-0.08, 1.03) if i == 0 else (0.25, 1.025)
            yt = [0, 0.25, 0.5, 0.75, 1] if i == 0 else [0.25, 0.5, 0.75, 1]
            b = Axis(c, g + 21, y + 25, 85, 79, (0, 2), yl)
            b.axes([], yt, ym=lambda q: "%.2f" % q, sz=5.8)
            boxset(c, b, st[j * 2 : j * 2 + 2], [GREY, BLUE] if i == 0 else [BLUE, ORANGE])
            groups = ["Unlabelled", "Naturalised"] if i == 0 else ["Other\nnaturalised", "Invasive"]
            for z, l in enumerate(groups):
                for line, t in enumerate(l.split("\n")):
                    c.mid(b.xx(0.50 + z), b.bottom + 10 + line * 7, t, 6)
            ax = Axis(
                c, g + 134, y + 25, 106, 79, [(-0.4, 1.03), (0.25, 1.025)][i], [(0, 35), (0, 20)][i]
            )
            logfit(
                c,
                ax,
                100 * (46737 / 8273654 if i == 0 else 363 / 11899),
                xblock(2, tag, 2 + 2 * j),
                xblock(2, tag, 1 + 2 * j),
                one(ass, indicator=ind),
                ([0, 10, 20, 30] if i == 0 else [0, 5, 10, 15, 20]),
                ([-0.4, 0, 0.4, 0.8, 1] if i == 0 else [0.3, 0.5, 0.7, 0.9, 1]),
                ind,
                5.75,
                i == 0,
            )
        if i == 0:
            c.line(253, 31, 253, 132, VL, 0.4)
    catalogue(c, 9 + 282)
    return c.done()


def extra(sid):
    c = Plate("S" + str(sid), 284)
    u = 0 if sid == 2 else 1
    label = [
        ("Mean plot similarity", "Mean nearest-resident similarity"),
        ("Mean-vector similarity", "Pooled nearest-resident similarity"),
    ][u]
    ranges = [[(-0.5, 0.4), (-0.32, 0.48)], [(-0.7, 0.58), (0.4, 1.02)]][u]
    xticks = [
        [[-0.4, -0.2, 0, 0.2, 0.4], [-0.2, 0, 0.2, 0.4]],
        [[-0.6, -0.3, 0, 0.3], [0.4, 0.6, 0.8, 1]],
    ][u]
    xlimits = [[(-0.46, 0.65), (-0.31, 0.72)], [(-0.7, 1.0), (0.4, 1.01)]][u]
    cvticks = [
        [[-0.4, -0.2, 0, 0.2, 0.4, 0.6], [-0.2, 0, 0.2, 0.4, 0.6]],
        [[-0.6, -0.3, 0, 0.3, 0.6, 0.9], [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]],
    ][u]
    st = xblock("S" + str(sid), "Plot data")
    ass = xblock("S" + str(sid), "Plot data", 5)
    for j in range(2):
        y = 9 + j * 144
        c.panel(2, y, "ac"[j], label[j])
        c.panel(255, y, "bd"[j], "Invasive designations (%)")
        b = Axis(c, 31, y + 10, 197, 97, (0, 2), ranges[j])
        b.axes([], xticks[j], sz=6.2)
        boxset(c, b, st[2 * j : 2 * j + 2], [BLUE, ORANGE])
        for idx, t in enumerate(["Other naturalised", "Invasive"]):
            c.mid(b.xx(0.5 + idx), b.bottom + 10, t, 6.5)
            c.mid(b.xx(0.5 + idx), b.bottom + 18, ["n = 11,536", "n = 363"][idx], 6.1, col=SUB)
        yr = 15 if u == 1 and j == 1 else 65
        a = Axis(c, 281, y + 10, 220, 97, xlimits[j], (0, yr))
        logfit(
            c,
            a,
            100 * 363 / 11899,
            xblock("S" + str(sid), "Plot data", 2 + 2 * j),
            xblock("S" + str(sid), "Plot data", 1 + 2 * j),
            ass[j],
            ([0, 5, 10, 15] if yr == 15 else [0, 20, 40, 60]),
            cvticks[j],
            label[j],
            6.2,
        )
    return c.done()


def third():
    c = Plate(3, 292)
    c.key(178, 9, "Community fit (F)", BLUE, "o", 6.2, drawline=True)
    c.key(262, 9, "Nearest-resident similarity (R)", TEAL, "d", 6.2, True, True, dash=[3, 2])
    for i, (tag, title, desc, letters) in enumerate(
        [
            (
                "Naturalisation",
                "Naturalisation records",
                "8,273,654 species–country pairs in 83 countries",
                "ab",
            ),
            ("Invasion", "Invasive designation", "1,396 assessments in 83 countries", "cd"),
        ]
    ):
        base = 23 + 134 * i
        status(c, base, title, desc)
        c.panel(
            2,
            base + 17,
            letters[0],
            "Deviation from the overall proportion (percentage points)",
            6.7,
        )
        c.panel(277, base + 17, letters[1], "Pooled " + ["PU-AUC", "AUC"][i] + " (95% CI)", 6.7)
        a = Axis(c, 25, base + 26, 222, 76, (0, 100), [(-0.65, 1.65), (-11.5, 7.1)][i])
        a.refy(0)
        a.axes(
            [10, 30, 50, 70, 90],
            ([-0.5, 0, 0.5, 1, 1.5] if i == 0 else [-10, -5, 0, 5]),
            "Score percentile group",
            xm=["0–20", "20–40", "40–60", "60–80", "80–100"],
            sz=6,
            ts=6.45,
        )
        b = Axis(c, 303, base + 26, 123, 76, (0.4, 1), (0, 2))
        b.refx(0.5)
        b.axes(
            [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1],
            [],
            ["PU-AUC", "AUC"][i],
            xm=lambda x: "%.1f" % x,
            left=False,
            sz=6,
        )
        for j, (col, m) in enumerate([(BLUE, "o"), (TEAL, "d")]):
            data = xblock(3, tag, 1 + j)
            shift = 1.22 if j else -1.22
            a.curve(
                [(r["percentile"] + shift, r["difference_percentage_points"]) for r in data],
                col,
                0.78 if j else 1.16,
                [3, 2] if j else None,
            )
            for r in data:
                c.ci(
                    a.xx(r["percentile"] + shift),
                    a.yy(r["difference_percentage_points"]),
                    a.yy(r["difference_low_pp"]),
                    a.yy(r["difference_high_pp"]),
                    col,
                    1.82 if j else 2.0,
                    shape=m,
                    fill=WHITE if j else None,
                    lw=0.58,
                )
            pooled = xblock(3, tag)[j]
            y = b.yy(1.47 - j * 0.95)
            c.right(293, y + 2, "FR"[j], 6.8, "BI")
            c.ci(
                b.xx(pooled["auc"]),
                y,
                b.xx(pooled["lo"]),
                b.xx(pooled["hi"]),
                col,
                2.1,
                "h",
                m,
                WHITE if j else None,
                2.1,
                0.88,
            )
            c.right(
                507, y + 2, "%.3f (%.3f–%.3f)" % (pooled["auc"], pooled["lo"], pooled["hi"]), 6.15
            )
    return c.done()


def supp10():
    c = Plate("S10", 189)
    c.key(115, 9, "All invasive entries (n = 399)", INK, "o", 6.35)
    c.key(252, 9, "Invasive entries also in GloNAF (n = 363)", TEAL, "d", 6.35, True)
    data = rows("global_status_enrichment_cutoffs.csv")
    for j, name in enumerate(("Community fit (F)", "Nearest-resident similarity (R)")):
        x = 2 + 257 * j
        c.panel(x, 28, "ab"[j], name)
        a = Axis(c, x + 35, 39, 139, 116, (0, 10), (-0.5, 3.5))
        a.refx(1)
        a.axes([0, 2, 4, 6, 8, 10], [], "Proportion ratio", sz=6.2)
        c.mid(x + 213, 28, "Ratio (95% CI)", 6.1, "B")
        for i, q in enumerate([0.01, 0.05, 0.1, 0.2]):
            y = a.yy(3 - i)
            c.right(a.x - 6, y + 2, "Top " + format(q, ".0%"), 6.2, "B" if i == 2 else "A")
            for k, (g, col, m) in enumerate(
                [("full_catalogue_groups", INK, "o"), ("glonaf_restricted", TEAL, "d")]
            ):
                p = one(data, indicator="FR"[j], comparison=g, top_fraction=q)
                lo, hi, v = [
                    float(p[t]) for t in ("ratio_ci_low", "ratio_ci_high", "proportion_ratio")
                ]
                yy = y + (-5 if k == 0 else 5)
                c.ci(
                    a.xx(v),
                    yy,
                    a.xx(lo),
                    a.xx(hi),
                    col,
                    2.1,
                    "h",
                    m,
                    WHITE if k else None,
                    1.65,
                    0.78,
                )
                c.right(
                    x + 246, yy + 2.1, "%.2f (%.2f–%.2f)" % (v, lo, hi), 6.1, "B" if i == 2 else "A"
                )
    return c.done()
