"""Input coverage, recovery curves and paired contrasts."""
import math

import numpy as np

from .plates import (
    BLUE,
    INK,
    LT,
    ORANGE,
    PURPLE,
    SUB,
    TEAL,
    WHITE,
    Axis,
    Plate,
    one,
    pale,
    subset,
    vnum,
)
from .values import xblock


def logticks(vals):
    return ([math.log10(k) for k in vals], [f"{k:,}" for k in vals])


def bars(c, a, values, edges, col, edgew=0.3):
    for lo, hi, y in zip(edges, edges[1:], values):
        assert y <= a.ylim[1] and lo >= a.xlim[0] - 1e-5 and hi <= a.xlim[1] + 1e-5
        c.rect(a.xx(lo) + edgew / 2, a.yy(y), a.xx(hi) - a.xx(lo) - edgew, a.bottom - a.yy(y), col)


def s1():
    c = Plate("S1", 277)
    c.panel(2, 10, "a", "Contexts in the embedding corpus")
    ax = Axis(c, 81, 20, 398, 77, (3.93, 6.11), (0, 4))
    xt, xm = logticks([10000, 30000, 100000, 300000, 1000000])
    ax.axes(xt, [], "Contexts (log scale)", xm=xm, sz=6.2)
    a = xblock("S1", "Corpus")
    for j, (f, t) in enumerate(
        [
            ("fia", "FIA plots"),
            ("gbif", "GBIF cells"),
            ("splot", "sPlotOpen plots"),
            ("neon", "NEON plots"),
        ]
    ):
        y = ax.yy(3.5 - j)
        v = one(a, source=f)["contexts"]
        x = ax.xx(math.log10(v))
        c.right(74, y + 2.25, t, 6.6)
        c.line(ax.x + 0.5, y, x, y, LT, 0.78)
        c.dot(x, y, 2.4, INK, WHITE, 0.42)
        c.text(x + 6, y + 2.13, f"{int(v):,}", 6.35, "B")
    c.panel(2, 142, "b", "Full-archive recipient inputs")
    c.panel(260, 142, "c", "Eligible positives in held-out tests")
    d = xblock("S1", "Coverage", 1)
    allpos = [
        [
            r["n_positive"]
            for r in d
            if r["analysis"] == "full" and r["tier"] == 1 and r["split"] == k
        ]
        for k in ("cold_region", "cold_species")
    ]
    assert list(map(len, allpos)) == [126, 625]
    for i in [0, 1]:
        vals = allpos if i else [vnum(xblock("S1", "Coverage"), "n_contexts")]
        data = sum(vals, [])
        edges = np.geomspace(min(data), max(data) + 1, 25 if i else 30)
        counts = [np.histogram(val, bins=edges)[0] for val in vals]
        assert all(ct.sum() == len(v) for ct, v in zip(counts, vals))
        a = Axis(
            c,
            [29, 292][i],
            154,
            210 if i == 0 else 207,
            94,
            [(1.25, 4.78), (-0.012, 3.22)][i],
            (0, math.ceil(max(np.max(h) for h in counts) / 10) * 10 + 4),
        )
        xt, xm = logticks(
            [20, 100, 500, 2000, 10000, 50000] if not i else [1, 3, 10, 30, 100, 300, 1000]
        )
        bars(c, a, counts[0], np.log10(edges), INK if i == 0 else "#88BBD5", 0.48)
        if i:
            pts = []
            for lo, hi, k in zip(np.log10(edges), np.log10(edges)[1:], counts[1]):
                pts.extend([(lo, k), (hi, k)])
            a.curve(pts, "#6B387F", 0.97)
            c.rect(299, 158, 7, 5, "#88BBD5")
            c.text(310, 163, "Held-out regions (126)", 6.2)
            c.line(299, 170, 306, 170, "#6B387F", 1.05)
            c.text(310, 172, "Held-out species (625)", 6.2)
        else:
            c.right(a.right, 163, "633 regions", 6.3, "B")
        a.axes(
            xt,
            range(0, int(a.ylim[1]), 10),
            ["Contexts per region (log scale)", "Known positives per region (log scale)"][i],
            "Regions",
            xm=xm,
            yoff=18,
        )
    return c.done()


def s4():
    c = Plate("S4", 215)
    a = xblock("S4", "Recall")
    for i, (tag, title, x, lim, ticks) in enumerate(
        [
            ("recall_at_10", "First 10 candidates", 106, 10.5, [0, 2, 4, 6, 8, 10]),
            ("recall_at_100", "First 100 candidates", 318, 29, [0, 5, 10, 15, 20, 25]),
        ]
    ):
        c.panel(x - 2, 10, "ab"[i], title)
        ax = Axis(c, x, 21, 181, 164, (-lim * 0.028, lim), (0, 9))
        ax.refx(0, LT, 0.54, [])
        ax.axes(ticks, [], "Recall (%)", left=False)
        for j, (m, t) in enumerate(
            [
                ("invasion_neural", "Invasion model"),
                ("naturalisation_transfer", "Naturalisation transfer"),
                ("fr_nonlinear", "Nonlinear F + R"),
                ("fr_linear", "Linear F + R"),
                ("f_nonlinear", "Nonlinear F"),
                ("r_nonlinear", "Nonlinear R"),
                ("local_fit", "F"),
                ("negative_resident", "−R"),
                ("subtract", "F − R"),
            ]
        ):
            y = ax.yy(8.5 - j)
            r = one(a, method=m, metric=tag)
            if i == 0:
                c.right(98, y + 2.2, t, 6.6, "B" if j < 2 else "A")
            col = [ORANGE, BLUE][j] if j < 2 else SUB
            assert int(r["n_countries"]) == 83
            v, lo, hi = [ax.xx(r[k] * 100) for k in ("mean", "ci_low", "ci_high")]
            c.ci(
                v,
                y,
                lo,
                hi,
                col,
                2.34,
                "h",
                "so"[j] if j < 2 else "d",
                WHITE if j >= 2 else None,
                2,
                0.77,
            )
    return c.done()


def s5():
    c = Plate("S5", 187)
    a = xblock("S5", "Retrieval curves")
    for j, (target, t, models) in enumerate(
        [
            (
                "invasion",
                "Invasive designations",
                [
                    ("invasion_neural", "Invasion model", ORANGE),
                    ("naturalisation_transfer", "Naturalisation transfer", BLUE),
                    ("fr_nonlinear", "Nonlinear F + R", PURPLE),
                ],
            ),
            (
                "naturalisation",
                "Naturalisation records",
                [
                    ("embedding", "Naturalisation model", BLUE),
                    ("local_fit", "Community fit (F)", TEAL),
                ],
            ),
        ]
    ):
        x = 2 + j * 257
        c.panel(x, 9, "ab"[j], t)
        ax = Axis(c, x + 30, 20, 207, 138, (-0.045, 4.063), (-1.6, 101.5))
        ax.axes(
            range(5),
            [0, 25, 50, 75, 100],
            "Candidates examined (log scale)",
            "Recall (%)",
            xm=["1", "10", "100", "1,000", "10,000"],
            yoff=21,
        )
        sets = []
        for i, (model, name, col) in enumerate(models):
            data = sorted(subset(a, target=target, method=model), key=lambda r: r["k"])
            assert len(data) == 12
            u = [
                (math.log10(r["k"]), r["mean"] * 100, r["ci_low"] * 100, r["ci_high"] * 100)
                for r in data
            ]
            ax.shade([(n, l, h) for n, v, l, h in u], pale(col, 0.2))
            sets.append(
                (
                    [(n, v) for n, v, l, h in u],
                    col,
                    "s" if model == "invasion_neural" else "o" if col == BLUE else "d",
                )
            )
        sets.append(([(math.log10(r["k"]), r["random"] * 100) for r in data], SUB, None))
        for i, (pts, col, m) in enumerate(sets):
            ax.curve(pts, col, 0.9 if m else 0.64, None if m else [2.4, 1.5])
            if m:
                for u, v in pts:
                    c.dot(ax.xx(u), ax.yy(v), 1.65, col, WHITE, 0.32, m)
            c.key(
                ax.x + 10,
                ax.y + 10 + i * 11,
                "Random ranking" if not m else models[i][1],
                col,
                m,
                6.3,
                False,
                True,
                None if m else [2.4, 1.5],
            )
    return c.done()


def s6():
    c = Plate("S6", 215)
    a = xblock("S6", "Paired differences")
    c.text(4, 9, "Invasion model minus comparator", 7, "B")
    for j, (t, name) in enumerate(
        [
            ("fr_linear", "Linear F + R"),
            ("fr_nonlinear", "Nonlinear F + R"),
            ("naturalisation_transfer", "Naturalisation transfer"),
        ]
    ):
        x = 4 + j * 171
        c.panel(x, 31, "abc"[j], name, 6.7)
        ax = Axis(c, x + 31, 44, 124, 142, (-15, 15), (0, 3))
        ax.refx(0)
        ax.axes(
            [-15, -10, -5, 0, 5, 10, 15],
            [],
            "Recall difference (percentage points)",
            sz=6.05,
            left=False,
        )
        for i, k in enumerate((10, 50, 100)):
            r = one(a, reference=t, metric="recall_at_" + str(k))
            y = ax.yy(2.5 - i)
            v, lo, hi = [ax.xx(r[z] * 100) for z in ("difference", "ci_low", "ci_high")]
            assert lo >= ax.x and hi <= ax.right
            c.right(ax.x - 3, y + 2, "Top " + str(k), 6.2)
            c.ci(v, y, lo, hi, INK, 2.15, "h", "o", None, 1.95, 0.85)
            text = (
                "%.2f (%.2f to %.2f)"
                % tuple(float(r[z]) * 100 for z in ("difference", "ci_low", "ci_high"))
            ).replace("-", "−")
            c.rect((ax.x + ax.right) / 2 - 2, y - 15, 4, 8, WHITE)
            c.mid((ax.x + ax.right) / 2, y - 9, text, 6.15)
    return c.done()
