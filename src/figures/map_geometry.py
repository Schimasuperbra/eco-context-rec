"""Recolour the Figure 4 display geometry using numerical percentiles.

map_rings.tsv.gz contains one exterior ring per line. Coordinates are already
projected to the reference panel in PDF points. Blank identifiers denote the
background land layer. No colours, scores, text or figure PDFs are stored in it.
"""
import bisect
import csv
import gzip
import json
import zlib
from functools import lru_cache
from io import BytesIO

from pypdf import PdfReader, PdfWriter
from pypdf.generic import DictionaryObject, EncodedStreamObject, NameObject, RectangleObject
from runtime import ASSETS, reference

ORIGINS = [(122.3155212595, 516.0381525424), (498.9655212595, 516.0381525424)]
WIDTH, HEIGHT = 329.675207481, 132.7858474576
BANDS = [0, 25, 50, 75, 90, 99, 99.9, 99.99, 99.999, 100]
VIRIDIS = [
    (0.267004, 0.004874, 0.329415),
    (0.278826, 0.175490, 0.483397),
    (0.229739, 0.322361, 0.545706),
    (0.172719, 0.448791, 0.557885),
    (0.127568, 0.566949, 0.550556),
    (0.157851, 0.683765, 0.501686),
    (0.369214, 0.788888, 0.382914),
    (0.678489, 0.863742, 0.189503),
    (0.993248, 0.906157, 0.143936),
]


def encode_styles(method):
    styles = {}
    markers = set()
    with reference("focal_species_global_map.csv").open(encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream):
            if record["method"] != method:
                continue
            unit = record["unit"]
            value = float(record["ranking_percentile"])
            if unit in styles or not 0 <= value <= 100:
                raise ValueError(f"Invalid region or percentile for {unit}")
            band = min(8, bisect.bisect_right(BANDS, value) - 1)
            fill = b"%.6f %.6f %.6f rg " % VIRIDIS[band]
            edge = (
                b"0.5 w 0.0823529412 G\n"
                if record["glonaf_naturalised_unit"] == "True"
                else b"0.12 w 1 G\n"
            )
            styles[unit] = fill + edge
            markers.update(filter(None, record["gisd_invasive_countries"].split(";")))
    return styles, markers


@lru_cache(maxsize=40000)
def shift(x):
    # Relocate the second map at the same hundredth-point precision as the first.
    return b"%.2f" % (float(x) + ORIGINS[1][0] - ORIGINS[0][0])


def shifted_marker(path):
    lines = []
    for line in path.splitlines():
        terms = line.split()
        for j in range(0, len(terms) - 1, 2):
            token = terms[j]
            moved = float(token) + ORIGINS[1][0] - ORIGINS[0][0]
            terms[j] = ("%.6f" % moved).rstrip("0").rstrip(".")
        lines.append(" ".join(terms))
    return "\n".join(lines)


def panels():
    records = [encode_styles(k) for k in ("naturalisation", "invasion")]
    seen = set()
    streams = [BytesIO(), BytesIO()]
    outlines = json.loads((ASSETS / "map_markers.json").read_text(encoding="utf-8"))
    header = b"1 j 0 J 1 w 0 g 0 G\n"
    for stream in streams:
        stream.write(header)
    # Both maps use the same ring ordering. The clipping rectangle is the
    # form bounding box. Draw land first, then larger to smaller study units.
    old = [None, None]
    with gzip.open(ASSETS / "map_rings.tsv.gz", "rb") as source:
        next(source)
        for line in source:
            ident, coords, rounding = line.split(b"\t", 2)
            unit = ident.decode("ascii")
            if unit:
                seen.add(unit)
            points = coords.split()
            if len(points) % 2:
                raise ValueError("Unpaired coordinates in map ring")
            for j, stream in enumerate(streams):
                pairs = [
                    (shift(a) if j else a) + b" " + b for a, b in zip(points[::2], points[1::2])
                ]
                # Coordinates were rounded independently at each panel origin.
                # Preserve the second projection at exact half-centipoint ties.
                if j and len(rounding) > 3:
                    for idx, (east, north) in json.loads(rounding).items():
                        pairs[int(idx)] = b"%.2f %.2f" % (east / 100, north / 100)
                shape = pairs[0] + b" m\n" + b" l\n".join(pairs[1:]) + b" l\nh\nB\n"
                style = records[j][0][unit] if unit else b"0.9333333333 g 0.25 w 0.7333333333 G\n"
                if old[j] != style:
                    stream.write(style)
                    old[j] = style
                stream.write(shape)
    for j, stream in enumerate(streams):
        styles, markers = records[j]
        if set(styles) != seen:
            raise ValueError("Mismatch between unit-level rankings and map coverage.")
        stream.write(b"0.8352941176 0.368627451 0 RG 1 w\n")
        for country in sorted(markers):
            path = shifted_marker(outlines[country]) if j else outlines[country]
            stream.write(path.encode("ascii") + b"\nS\n")
    return [stream.getvalue() for stream in streams]


def add_forms(file):
    reader = PdfReader(BytesIO(file.read_bytes()))
    writer = PdfWriter()
    page = writer.add_page(reader.pages[0])
    resources = page["/Resources"]
    resources[NameObject("/XObject")] = DictionaryObject()

    def form(payload, resources=None):
        obj = EncodedStreamObject()
        obj._data = zlib.compress(payload, 8)
        obj.update(
            {
                NameObject("/Type"): NameObject("/XObject"),
                NameObject("/Subtype"): NameObject("/Form"),
                NameObject("/Filter"): NameObject("/FlateDecode"),
                NameObject("/BBox"): bbox,
                NameObject("/Resources"): resources or DictionaryObject(),
            }
        )
        return writer._add_object(obj)

    for i, payload in enumerate(panels()):
        x, y = ORIGINS[i]
        bbox = RectangleObject([x, y, x + WIDTH, y + HEIGHT])
        # Split at a closed ring to limit peak memory for PDF viewers. Carry
        # forward the active pen and fill state when continuing the same unit.
        point = payload.index(b"\nB\n", len(payload) // 2) + 3
        state = payload.rfind(b" rg ", 0, point)
        style = payload[payload.rfind(b"\n", 0, state) + 1 : payload.index(b"\n", state) + 1]
        layers = DictionaryObject()
        layers[NameObject("/Layer1")] = form(payload[:point])
        layers[NameObject("/Layer2")] = form(b"1 j 0 J\n" + style + payload[point:])
        maps = DictionaryObject({NameObject("/XObject"): layers})
        resources["/XObject"][NameObject("/Map" + str(i))] = form(
            b"q /Layer1 Do Q\nq /Layer2 Do Q\n", maps
        )
    writer.add_metadata(
        {
            "/Title": "Figure 4",
            "/Producer": "",
            "/Author": "",
            "/Subject": "Regional rankings and a species query",
        }
    )
    with file.open("wb") as stream:
        writer.write(stream)
