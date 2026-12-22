"""Schematic of the two models and the shared best assemblage."""
import math
import re
import xml.etree.ElementTree as E

from runtime import ASSETS

from .plates import PS, TXT, Plate, clamp, rgb, width


def first():
    k = PS / 1800
    doc = E.parse(ASSETS / "schematic.svg").getroot()
    c = Plate(1, 1060 * k)
    p = c.p
    texts = []

    def shape(el):
        tag = el.tag.split("}")[-1]
        att = el.attrib

        def n(f, default="0"):
            return float(att.get(f, default))

        if tag in ("defs", "marker"):
            return
        if tag == "text":
            texts.append(el)
            return
        p.saveState()
        if tag == "g":
            if "transform" in att:
                p.transform(*[float(x) for x in att["transform"][7:-1].split()])
            for q in el:
                shape(q)
            p.restoreState()
            return
        fill = att.get("fill", "none")
        col = att.get("stroke", "none")
        lw = n("stroke-width", "1")
        fi = int(fill != "none")
        st = int(col != "none")
        if fi:
            p.setFillColor(rgb(fill))
        if st:
            p.setStrokeColor(rgb(col))
            p.setLineWidth(lw)
        if "opacity" in att:
            p.setFillAlpha(n("opacity"))
            p.setStrokeAlpha(n("opacity"))
        if tag == "circle":
            p.circle(n("cx"), n("cy"), n("r"), stroke=st, fill=fi)
        if tag == "ellipse":
            p.ellipse(
                n("cx") - n("rx"),
                n("cy") - n("ry"),
                n("cx") + n("rx"),
                n("cy") + n("ry"),
                stroke=st,
                fill=fi,
            )
        if tag == "rect":
            p.roundRect(n("x"), n("y"), n("width"), n("height"), n("rx"), stroke=st, fill=fi)
        if tag == "line":
            p.line(n("x1"), n("y1"), n("x2"), n("y2"))
        if tag == "path":
            d = att["d"]
            path = p.beginPath()
            xx = []
            for cmd, num in re.findall(r"([MCZL])([^MCZL]*)", d):
                if cmd == "Z":
                    path.close()
                    continue
                nums = [float(x) for x in re.findall(r"-?\d*\.?\d+(?:e-?\d+)?", num)]
                xx += nums
                if cmd == "M":
                    path.moveTo(*nums[:2])
                    nums = nums[2:]
                if cmd == "C":
                    assert len(nums) % 6 == 0, (cmd, d)
                    for j in range(0, len(nums), 6):
                        path.curveTo(*nums[j : j + 6])
                else:
                    for j in range(0, len(nums), 2):
                        path.lineTo(*nums[j : j + 2])
            p.drawPath(path, stroke=st, fill=fi)
            if "marker-end" in att:
                x, y, a, b = xx[-4:]
                ang = math.atan2(b - y, a - x)
                p.saveState()
                p.translate(a, b)
                p.rotate(math.degrees(ang))
                p.setFillColor(rgb(col))
                arrow = p.beginPath()
                arrow.moveTo(0, 0)
                arrow.lineTo(-5.65 * lw, -2.16 * lw)
                arrow.lineTo(-5.65 * lw, 2.16 * lw)
                arrow.close()
                p.drawPath(arrow, fill=1, stroke=0)
                p.restoreState()
        p.restoreState()

    p.saveState()
    p.transform(k, 0, 0, -k, 0, c.h)
    for a in doc:
        shape(a)
    p.restoreState()
    for el in texts:
        x = float(el.get("x"))
        y = float(el.get("y"))
        t = "".join(el.itertext())
        b = el.get("font-weight") == "700"
        i = el.get("font-style") == "italic"
        align = "c" if el.get("text-anchor") == "middle" else "l"
        s = clamp(5.65, float(el.get("font-size")) * k * 0.885, 7)
        if t in ("a", "b", "c"):
            s = 8
        if t in ("1", "2", "3", "4"):
            s = 5.5
        f = ("B" if b else "") + ("I" if i else "") or "A"
        if not len(el):
            c.text(x * k, y * k, t, s, f, align, TXT)
            continue
        segs = [(el.text or "", s, "A", 0)]
        for child in el:
            script = child.get("baseline-shift", "")
            segs.append(
                (
                    child.text or "",
                    5.04 if script else s,
                    "I" if child.get("font-style") == "italic" else "A",
                    1.45 if "-" in script else (-1.75 if script else 0),
                )
            )
            segs.append((child.tail or "", s, "A", 0))
        x0 = x * k - (sum(width(t, sz, f) for t, sz, f, yoff in segs) / 2 if align == "c" else 0)
        for t, sz, f, off in segs:
            if t:
                x0 += c.text(x0, y * k + off, t, sz, f)
    return c.done()
