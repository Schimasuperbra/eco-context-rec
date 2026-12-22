"""Application maps and the Victoria worked example."""
import math

from .map_geometry import BANDS
from .map_geometry import HEIGHT as sh
from .map_geometry import ORIGINS
from .map_geometry import VIRIDIS as viridis
from .map_geometry import WIDTH as sw
from .map_geometry import add_forms
from .plates import BLUE, INK, LINE, LT, ORANGE, PS, WHITE, Axis, Plate, nfmt, subset
from .values import rows


def maps(c):
    c.panel(2, 8.5, "a")
    for i in range(2):
        sx, sy = ORIGINS[i]
        cx = 127 + 256 * i
        c.text(cx - 65, 8.5, "Lantana camara", 6.9, "BI")
        c.text(cx - 8, 8.5, ["Naturalisation ranking", "Invasion ranking"][i], 6.9, "B")
        left = 4 + i * 257
        top = 14.5
        scale = 244 / sw
        tx = left - scale * sx
        ty = c.h - top - scale * (sy + sh)
        c.p._code.append("q %.9f 0 0 %.9f %.9f %.9f cm /Map%d Do Q" % (scale, scale, tx, ty, i))
    c.line(114, 119, 123, 119, "#000000", 0.96)
    c.text(127, 121, "Naturalised in reporting unit", 6.15)
    c.dot(264, 119, 2.38, WHITE, "#D95F02", 0.74)
    c.text(270, 121, "Invasive designation in country", 6.15)
    for i, b in enumerate(BANDS):
        x = 52.5 + i * 45
        if i < 9:
            c.rect(x, 128, 45.05, 6, viridis[i])
        c.line(x, 134, x, 136.2, LINE, 0.48)
        c.mid(x, 143, b, 5.9)
    c.mid(
        PS / 2,
        153,
        "Rank percentile within each region (unequal intervals, higher values indicate higher priority)",
        6.35,
    )
    c.line(2, 160, PS - 2, 160, LT, 0.55)


def mark(c, x, y, yes, j):
    if yes:
        cl = [BLUE, ORANGE][j]
        c.dot(x, y, 2.35, cl, cl, 0.52, "os"[j])
    else:
        c.line(x - 1.6, y, x + 1.6, y, "#788790", 0.65)


def rankings(c, j, x, y):
    c.panel(
        x,
        y,
        "bde"[j],
        [
            "Naturalisation model, top ten",
            "Invasion model, top ten",
            "Closest residents in the best-matching plot",
        ][j],
        6.8,
    )
    data = (
        subset(
            rows("Figure_4_percentile_bands_top10.csv"), method=["naturalisation", "invasion"][j]
        )
        if j < 2
        else rows("Figure_4_percentile_bands_residents.csv")
    )
    assert len(data) == 10
    a = Axis(c, x + 91, y + 14, 105, 94, [(5.40, 5.635), (5.935, 6.035), (0, 1.0)][j], (0, 10))
    a.axes(
        [[5.42, 5.48, 5.54, 5.60], [5.94, 5.97, 6.00, 6.03], [0, 0.25, 0.5, 0.75, 1]][j],
        [],
        "Model ranking score" if j < 2 else "Cosine similarity",
        xm=(lambda t: "%.2f" % t) if j < 2 else nfmt,
        sz=5.95,
        xoff=19,
    )
    for k, t in enumerate(("VIC", "AUS")):
        c.mid(x + 215 + 20 * k, y + 9.7, t, 5.85, "B")
    prev = float("inf")
    for k, r in enumerate(data):
        yy = a.yy(9.5 - k)
        score = float(r["score"] if j < 2 else r["cosine_similarity"])
        assert a.xlim[0] <= score <= a.xlim[1]
        assert score <= prev
        prev = score
        if j < 2:
            assert int(r["rank"]) == k + 1
        c.right(a.x - 4, yy + 2.06, r["species"].capitalize(), 6.36, "I", maxwid=84)
        u = a.xx(score)
        if j < 2:
            c.line(a.x + 0.45, yy, u, yy, "#9EB4C0", 0.7)
            c.dot(u, yy, 1.98, INK, WHITE, 0.38)
        else:
            c.rect(a.x + 0.27, yy - 2.27, u - a.x - 0.27, 4.54, "#648595")
        for l, field in enumerate(["glonaf_naturalised_unit", "gisd_invasive_country"]):
            assert r[field] in ("True", "False")
            mark(c, x + 215 + 20 * l, yy, r[field] == "True", l)


def recovery(c, x, y):
    c.panel(x, y, "c", "Cumulative recovery of known records", 6.8)
    a = Axis(c, x + 32, y + 14, 202, 94, (-0.045, 4.1), (-1.5, 102))
    a.axes(
        [0, 1, 2, 3, 4],
        [0, 25, 50, 75, 100],
        "Candidates examined",
        "Records recovered (%)",
        xm=["1", "10", "100", "1,000", "10,000"],
        sz=5.95,
        xoff=19,
        yoff=21,
    )
    data = rows("example_recovery.csv")
    for j, (key, col) in enumerate(
        [("naturalisation", BLUE), ("invasion", ORANGE), ("naturalisation", "#67747B")]
    ):
        s = subset(data, method=key)
        assert len(s) == 12 and int(s[-1]["n_positive"]) == [1417, 141, 1417][j]
        pts = [
            (math.log10(float(r["k"])), 100 * float(r["recall" if j != 2 else "random_recall"]))
            for r in s
        ]
        a.curve(pts, col, 0.98 if j < 2 else 0.75, None if j != 2 else [2.4, 1.5])
        if j < 2:
            for u, v in pts:
                c.dot(a.xx(u), a.yy(v), 1.53, col, WHITE, 0.33, "os"[j])
        c.key(
            a.x + 11,
            a.y + 9 + 9 * j,
            ["Naturalised in Victoria (1,417)", "Invasive in Australia (141)", "Random ranking"][j],
            col,
            ("os"[j] if j < 2 else None),
            6,
            False,
            True,
            None if j != 2 else [2.4, 1.5],
        )


def fourth():
    c = Plate(4, 467)
    maps(c)
    c.text(2, 173, "Victoria, Australia", 7, "B")
    c.text(73, 173, "99,659 eligible entries", 6.35)
    c.key(179, 173, "Naturalised (VIC)", BLUE, "o", 6.2)
    c.key(263, 173, "Invasive (AUS)", ORANGE, "s", 6.2)
    c.line(340, 171, 343.2, 171, "#788790", 0.65)
    c.text(348, 173, "No corresponding record", 6.2)
    rankings(c, 0, 2, 191)
    recovery(c, 262, 191)
    rankings(c, 1, 2, 334)
    rankings(c, 2, 262, 334)
    f = c.done()
    add_forms(f)
    return f
