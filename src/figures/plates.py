"""Common axes, typography and drawing primitives. Coordinates are PDF points."""
import os
from pathlib import Path

from reportlab import rl_config
from reportlab.lib.colors import Color, HexColor
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from runtime import output

rl_config.warnOnMissingFontGlyphs = 1


def install_fonts():
    # Fonts are not redistributed. Liberation Sans has Arial-compatible metrics.
    candidates = [
        (
            os.environ.get("FIGURE_FONT_DIR", ""),
            ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"),
        ),
        (
            os.environ.get("FIGURE_FONT_DIR", ""),
            tuple(
                "LiberationSans-" + s + ".ttf" for s in ("Regular", "Bold", "Italic", "BoldItalic")
            ),
        ),
        (
            Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
            ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"),
        ),
        (
            "/System/Library/Fonts/Supplemental",
            ("Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf", "Arial Bold Italic.ttf"),
        ),
    ]
    for folder in (
        "/usr/share/fonts/truetype/liberation2",
        "/usr/share/fonts/truetype/liberation",
        "/usr/share/fonts/liberation-sans",
    ):
        candidates.append((folder, candidates[1][1]))
    for folder, names in candidates:
        if folder and all((Path(folder) / f).is_file() for f in names):
            for tag, filename in zip(("A", "B", "I", "BI"), names):
                pdfmetrics.registerFont(TTFont(tag, str(Path(folder) / filename)))
            pdfmetrics.registerFontFamily("A", normal="A", bold="B", italic="I", boldItalic="BI")
            print("Figure typeface:", names[0])
            return
    raise FileNotFoundError(
        "Install Arial or Liberation Sans, or set FIGURE_FONT_DIR to the directory holding all four .ttf styles. See README."
    )


install_fonts()
ART = output("figures")
PS = 180 * mm
DARK = "#182329"
TXT = "#12191D"
SUB = "#39474F"
LINE = "#303A3F"
LT = "#B9C9CF"
VL = "#E6ECEE"
BLUE = "#0072B2"
TEAL = "#00836C"
ORANGE = "#CD5510"
GREY = "#A9B2BA"
PURPLE = "#8058A6"
INK = "#214D68"
WHITE = "#FFFFFF"


def rgb(k):
    if type(k) == tuple:
        return Color(*k)
    return HexColor(k)


def pale(k, v):
    c = rgb(k)
    return tuple(1 - (1 - x) * v for x in (c.red, c.green, c.blue))


def width(t, sz=6.2, f="A"):
    return pdfmetrics.stringWidth(str(t), f, sz)


def clamp(a, x, b):
    return max(a, min(b, x))


def nfmt(x):
    return ("%g" % x).replace("-", "−")


def vnum(a, k):
    return [float(r[k]) for r in a]


def subset(a, **keys):
    return [r for r in a if all(str(r[k]) == str(v) for k, v in keys.items())]


def one(a, **keys):
    b = subset(a, **keys)
    assert len(b) == 1, (len(b), keys)
    return b[0]


def fn(n):
    pre = "Supplementary_Figure_" if str(n).startswith("S") else "Figure_"
    return pre + str(n).lstrip("S")


class Plate:
    def __init__(self, id, h, w=PS):
        self.id = id
        self.h = h
        self.w = w
        self.file = ART / (fn(id) + ".pdf")
        self.p = canvas.Canvas(
            str(self.file),
            pagesize=(w, h),
            pageCompression=1,
            initialFontName="A",
            initialFontSize=6,
            initialLeading=7,
            invariant=1,
        )
        self.p.setTitle(fn(id).replace("_", " "))
        self.p.setAuthor("")
        self.p.setSubject("Plant naturalisation and invasion screening")
        self.p.setCreator("")
        self.p.setLineCap(1)
        self.p.setLineJoin(1)
        self.bounds = []

    def text(self, x, y, t, s=6.2, f="A", align="l", col=TXT, rot=0, maxwid=None):
        p = self.p
        text = str(t)
        if maxwid and width(text, s, f) > maxwid:
            s = max(5.2, s * maxwid / width(text, s, f))
        val = width(text, s, f)
        if maxwid and val > maxwid + 0.2:
            print("over", self.id, text, val, maxwid)
        p.saveState()
        p.translate(x, self.h - y)
        p.rotate(rot)
        p.setFillColor(rgb(col))
        p.setFont(f, s)
        {"l": p.drawString, "r": p.drawRightString, "c": p.drawCentredString}[align](0, 0, text)
        p.restoreState()
        x0 = {"c": x - val * 0.5, "l": x, "r": x - val}[align]
        if rot == 0:
            self.bounds.append(
                [
                    text,
                    round(x0, 2),
                    round(y - s * 0.73, 2),
                    round(x0 + val, 2),
                    round(y + s * 0.19, 2),
                    round(s, 2),
                    f,
                ]
            )
        return val

    def mid(self, x, y, t, s=6.2, f="A", **kw):
        return self.text(x, y, t, s, f, "c", **kw)

    def right(self, x, y, t, s=6.2, f="A", **kw):
        return self.text(x, y, t, s, f, "r", **kw)

    def line(self, x, y, a, b, col=LINE, lw=0.52, dash=None):
        p = self.p
        p.saveState()
        p.setStrokeColor(rgb(col))
        p.setLineWidth(lw)
        if dash:
            p.setDash(dash)
        p.line(x, self.h - y, a, self.h - b)
        p.restoreState()

    def path(self, pts, col=LINE, lw=0.7, fill=None, closed=False, dash=None):
        p = self.p
        p.saveState()
        path = p.beginPath()
        path.moveTo(pts[0][0], self.h - pts[0][1])
        for x, y in pts[1:]:
            path.lineTo(x, self.h - y)
        if closed:
            path.close()
        if col:
            p.setStrokeColor(rgb(col))
            p.setLineWidth(lw)
        if fill:
            p.setFillColor(rgb(fill))
        if dash:
            p.setDash(dash)
        p.drawPath(path, stroke=int(bool(col)), fill=int(bool(fill)))
        p.restoreState()

    def rect(self, x, y, w, h, fill=None, col=None, lw=0.5, rad=0):
        p = self.p
        p.saveState()
        if col:
            p.setStrokeColor(rgb(col))
            p.setLineWidth(lw)
        if fill:
            p.setFillColor(rgb(fill))
        p.roundRect(x, self.h - y - h, w, h, rad, fill=int(bool(fill)), stroke=int(bool(col)))
        p.restoreState()

    def dot(self, x, y, r=1.6, fill=INK, col=WHITE, lw=0.42, shape="o"):
        if shape == "d":
            return self.path(
                [(x - r * 1.17, y), (x, y - r * 1.17), (x + r * 1.17, y), (x, y + r * 1.17)],
                col,
                lw,
                fill,
                True,
            )
        if shape == "s":
            return self.rect(x - r * 0.92, y - r * 0.92, 1.84 * r, 1.84 * r, fill, col, lw)
        if shape == "t":
            return self.path(
                [(x - r, y + r * 0.8), (x, y - r * 1.2), (x + r, y + r * 0.8)], col, lw, fill, True
            )
        p = self.p
        p.saveState()
        if col:
            p.setStrokeColor(rgb(col))
            p.setLineWidth(lw)
        if fill:
            p.setFillColor(rgb(fill))
        p.circle(x, self.h - y, r, stroke=int(bool(col)), fill=int(bool(fill)))
        p.restoreState()

    def panel(self, x, y, l, t=None, s=6.9):
        self.text(x, y, l, 8, "B")
        if t:
            self.text(x + 11, y, t, s, "B")

    def ci(self, x, y, lo, hi, col=INK, r=1.6, orient="v", shape="o", fill=None, cap=1.6, lw=0.67):
        if orient == "v":
            self.line(x, lo, x, hi, col, lw)
            for q in (lo, hi):
                self.line(x - cap, q, x + cap, q, col, lw)
        else:
            self.line(lo, y, hi, y, col, lw)
            for q in (lo, hi):
                self.line(q, y - cap, q, y + cap, col, lw)
        self.dot(
            x, y, r, fill or col, col if fill == WHITE else WHITE, 0.6 if fill else 0.42, shape
        )

    def key(self, x, y, t, col, shape="o", s=6.1, open=False, drawline=False, dash=None):
        if drawline:
            self.line(x - 5, y - 2, x + 5, y - 2, col, 0.92, dash)
        if shape:
            self.dot(x, y - 2, 2.1, WHITE if open else col, col, 0.7, shape)
        self.text(x + (8 if drawline else 5), y, t, s)

    def done(self):
        self.p.showPage()
        self.p.save()
        for t, l, y, r, b, sz, f in self.bounds:
            if l < -0.3 or r > self.w + 0.3 or y < -0.3 or b > self.h + 0.3:
                print("bounds", self.id, t, round(l, 2), round(r, 2), y, b)
        return self.file


class Axis:
    def __init__(self, c, x, y, w, h, xlim, ylim):
        self.c = c
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.right = x + w
        self.bottom = y + h
        self.xlim = xlim
        self.ylim = ylim

    def xx(self, v):
        return self.x + (v - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * self.w

    def yy(self, v):
        return self.bottom - (v - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * self.h

    def axes(
        self,
        xt=(),
        yt=(),
        xl="",
        yl="",
        xm=nfmt,
        ym=nfmt,
        xoff=20,
        yoff=23,
        sz=6,
        ts=6.35,
        base=True,
        left=True,
        short=False,
    ):
        c = self.c
        x, y, a, b = self.x, self.y, self.right, self.bottom
        if left:
            c.line(x, y, x, b)
        if base:
            c.line(x, b, a, b)
        for i, t in enumerate(xt):
            v = self.xx(t)
            c.line(v, b, v, b + 2.35)
            text = xm(t) if callable(xm) else xm[i]
            for j, part in enumerate(str(text).split("\n")):
                c.mid(v, b + 9.1 + j * (sz + 1), part, sz)
        for i, t in enumerate(yt):
            v = self.yy(t)
            c.line(x - 2.35, v, x, v)
            label = ym(t) if callable(ym) else ym[i]
            c.right(x - 4.25, v + 0.34 * sz, label, sz)
        if xl:
            c.mid((a + x) / 2, b + xoff, xl, ts)
        if yl:
            c.mid(x - yoff, (b + y) / 2, yl, ts, rot=90)

    def curve(self, ps, col=INK, lw=0.9, dash=None):
        self.c.path([(self.xx(x), self.yy(y)) for x, y in ps], col, lw, dash=dash)

    def shade(self, ps, color):
        pts = [(self.xx(x), self.yy(lo)) for x, lo, hi in ps] + [
            (self.xx(x), self.yy(hi)) for x, lo, hi in ps[::-1]
        ]
        self.c.path(pts, None, 0, color, True)

    def refx(self, x, col="#69777F", lw=0.53, dash=[2.5, 2]):
        self.c.line(self.xx(x), self.y, self.xx(x), self.bottom, col, lw, dash)

    def refy(self, y, col="#69777F", lw=0.53, dash=[2.5, 2]):
        self.c.line(self.x, self.yy(y), self.right, self.yy(y), col, lw, dash)
