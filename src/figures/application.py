"""Regional ranking comparisons and register counts."""
import math
from collections import Counter

import numpy as np

from .plates import BLUE, DARK, GREY, INK, LT, ORANGE, WHITE, Axis, Plate, one, subset, width
from .values import xblock


def s7():
    c = Plate("S7", 198)
    a = subset(xblock("S7", "Target agreement", 1), corpus="all_known")
    assert len(set(r["unit"] for r in a)) == 957
    h = xblock("S7", "Target agreement")[0]
    c.panel(2, 9, "a", "Overlap between the two top-ten lists")
    c.panel(260, 9, "b", "Agreement across the full eligible rankings")
    u = Axis(c, 34, 25, 206, 142, (-0.55, 3.55), (0, 1030))
    u.axes(range(4), range(0, 1001, 250), "Shared entries", "Regions", yoff=23)
    w = Counter(r["top10_shared"] for r in a)
    assert sum(w.values()) == 957 and max(w) == 3
    for i in range(4):
        x = u.xx(i)
        y = u.yy(w[i])
        c.rect(x - 13.5, y, 27, u.bottom - y, INK)
        c.mid(x, y - 4, w[i], 6.35, "B")
    c.right(u.right, 34, "Mean %.3f shared entries" % h["mean_top10_shared"], 6.4, "B")
    v = [r["rank_spearman"] for r in a]
    edges = np.arange(-0.05, 0.501, 0.025)
    ns = np.histogram(v, bins=edges)[0]
    assert sum(ns) == 957
    limit = math.ceil(max(ns) / 25) * 25 + 15
    a = Axis(c, 289, 25, 209, 142, (-0.06, 0.505), (0, limit))
    a.axes(
        [0, 0.1, 0.2, 0.3, 0.4, 0.5],
        range(0, limit, 25),
        "Spearman rank correlation",
        "Regions",
        yoff=20,
    )
    for n, l, r in zip(ns, edges, edges[1:]):
        c.rect(a.xx(l) + 0.32, a.yy(n), a.xx(r) - a.xx(l) - 0.64, a.bottom - a.yy(n), "#87B4CC")
    a.refx(h["median_rank_spearman"], DARK, 0.88, [3, 2])
    c.right(a.right, 34, "Median %.3f" % h["median_rank_spearman"], 6.4, "B")
    return c.done()


def s8():
    c = Plate("S8", 205)
    c.key(159, 9, "Naturalisation model", BLUE, "o", 6.4)
    c.key(270, 9, "Invasion model", ORANGE, "s", 6.4)
    d = xblock("S8", "Source agreement", 1)
    h = xblock("S8", "Source agreement")
    c.panel(2, 29, "a", "Overlap between the two top-ten lists")
    c.panel(260, 29, "b", "Agreement across the full eligible rankings")
    a = Axis(c, 27, 42, 214, 133, (-0.63, 10.63), (0, 101))
    a.axes(range(11), [0, 20, 40, 60, 80, 100], "Shared entries", "Regions", yoff=19)
    b = Axis(c, 289, 42, 208, 133, (0.49, 1.01), (-2, 102))
    b.axes(
        [0.5, 0.6, 0.7, 0.8, 0.9, 1],
        [0, 25, 50, 75, 100],
        "Spearman rank correlation",
        "Cumulative share of regions (%)",
        yoff=20,
    )
    b.refy(50, LT, 0.6, [2, 2])
    for k, (g, col, mark) in enumerate([("naturalisation", BLUE, "o"), ("invasion", ORANGE, "s")]):
        s = subset(d, method=g)
        r = one(h, method=g)
        assert len(s) == 478
        w = Counter(l["top10_shared"] for l in s)
        for j in range(11):
            y = a.yy(w[j])
            x = a.xx(j)
            c.rect(x + (-6.9 if k == 0 else 0.44), y, 6.46, a.bottom - y, col)
        ps = [(0.5, 0)]
        for i, t in enumerate(sorted([v["rank_spearman"] for v in s])):
            ps.extend([(t, 100 * i / 478), (t, 100 * (i + 1) / 478)])
        ps.append((1, 100))
        b.curve(ps, col, 0.91)
        c.dot(b.xx(r["median_rank_spearman"]), b.yy(50), 2.52, col, WHITE, 0.45, mark)
        c.key(a.x + 67, a.y + 7 + k * 9.5, "Mean %.2f" % r["mean_top10_shared"], col, mark, 6.15)
        c.key(b.x + 9, b.y + 8 + k * 10, "Median %.3f" % r["median_rank_spearman"], col, mark, 6.15)
    return c.done()


def s9():
    c = Plate("S9", 159)
    d = xblock("S9", "Register composition")
    a = Axis(c, 96, 7, 402, 69, (0, 100), (0, 2))
    a.axes([0, 20, 40, 60, 80, 100], [], "Share of top-ten positions (%)", left=False)
    for i, (tag, title) in enumerate(
        [("naturalisation", "Naturalisation"), ("invasion", "Invasion")]
    ):
        l = 0
        y = a.yy(1.5 - i)
        c.right(a.x - 8, y + 2.25, title, 6.7, "B")
        c.right(a.x - 8, 132 + i * 15, title, 6.6)
        for j, (g, col, t) in enumerate(
            [
                ("GISD invasive", ORANGE, "Invasive"),
                ("Other GloNAF naturalised", BLUE, "Other naturalised"),
                ("Neither register", GREY, "Neither register"),
            ]
        ):
            r = one(d, method=tag, register_group=g)
            w = r["percent"]
            assert abs(w - r["n_positions"] * 100 / 9570) < 1e-10
            c.rect(a.xx(l), y - 7.9, a.xx(l + w) - a.xx(l), 15.8, col)
            l += w
            x = 160 + 134 * j
            if i == 0:
                start = x - (width(t, 6.55, "B") + 10) * 0.5
                c.rect(start, 109, 5, 5, col)
                c.text(start + 9, 114, t, 6.55, "B")
            c.mid(
                x,
                132 + i * 15,
                f"{int(r['n_positions']):,} ({w:.2f}%)",
                6.55,
                "B" if r["n_positions"] == 5 else "A",
            )
        assert abs(l - 100) < 0.00001
    c.line(4, 120, 501, 120, LT, 0.53)
    return c.done()
