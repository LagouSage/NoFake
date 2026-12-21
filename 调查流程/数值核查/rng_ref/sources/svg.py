# Modified by NoFake. Restrict XML parsing and propagate malformed SVG errors.
"""Marker families from SVG files in document order (matplotlib <use>, ggplot/svglite <circle>, paths)."""

from __future__ import annotations

import math
import re
from pathlib import Path

from lxml import etree

from .. import config
from .common import Family, Marker, sequences_from_family
from .model import Sequence

PRECISION = 2e-3
MAX_MARKER = 30.0
_NS = "{http://www.w3.org/2000/svg}"
_XLINK = "{http://www.w3.org/1999/xlink}href"
_num = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _mat_mul(A, B):
    a, b, c, d, e, f = A
    a2, b2, c2, d2, e2, f2 = B
    return (a * a2 + c * b2, b * a2 + d * b2, a * c2 + c * d2, b * c2 + d * d2,
            a * e2 + c * f2 + e, b * e2 + d * f2 + f)


def _length(s: str | None) -> float:
    """Leading number of an attribute such as `3.7px`; 0 when absent or not a number."""
    m = _num.match((s or "").strip())
    return float(m.group(0)) if m else 0.0


def parse_transform(s: str | None):
    M = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    if not s:
        return M
    for name, args in re.findall(r"(\w+)\s*\(([^)]*)\)", s):
        v = [float(x) for x in _num.findall(args)]
        if not v:                                  # `translate()`: nothing to apply
            continue
        if name == "matrix" and len(v) == 6:
            T = tuple(v)
        elif name == "translate":
            T = (1, 0, 0, 1, v[0], v[1] if len(v) > 1 else 0.0)
        elif name == "scale":
            T = (v[0], 0, 0, v[1] if len(v) > 1 else v[0], 0, 0)
        elif name == "rotate":
            th = math.radians(v[0])
            R = (math.cos(th), math.sin(th), -math.sin(th), math.cos(th), 0, 0)
            if len(v) == 3:
                T = _mat_mul(_mat_mul((1, 0, 0, 1, v[1], v[2]), R), (1, 0, 0, 1, -v[1], -v[2]))
            else:
                T = R
        else:
            continue
        M = _mat_mul(M, T)
    return M


def _apply(M, x, y):
    a, b, c, d, e, f = M
    return a * x + c * y + e, b * x + d * y + f


def _path_bbox(d: str):
    """Approximate bbox of an SVG path (vertices and control points), absolute and relative commands."""
    tokens = re.findall(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", d)
    xs, ys = [], []
    cx = cy = 0.0
    sx = sy = 0.0
    cmd = None
    i = 0
    nargs = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "A": 7, "Z": 0}
    while i < len(tokens):
        t = tokens[i]
        if t.isalpha():
            cmd = t
            i += 1
            if cmd in "Zz":
                cx, cy = sx, sy
                continue
        if cmd is None:
            return None
        k = nargs[cmd.upper()]
        if k == 0:
            continue
        args = tokens[i:i + k]
        if len(args) < k:
            break
        vals = [float(a) for a in args]
        i += k
        rel = cmd.islower()
        u = cmd.upper()
        if u == "H":
            cx = cx + vals[0] if rel else vals[0]
            xs.append(cx); ys.append(cy)
        elif u == "V":
            cy = cy + vals[0] if rel else vals[0]
            xs.append(cx); ys.append(cy)
        elif u == "A":
            nx, ny = (cx + vals[5], cy + vals[6]) if rel else (vals[5], vals[6])
            xs += [cx, nx]; ys += [cy, ny]
            cx, cy = nx, ny
        else:
            pts = [(vals[j], vals[j + 1]) for j in range(0, k, 2)]
            for px, py in pts:
                if rel:
                    px, py = cx + px, cy + py
                xs.append(px); ys.append(py)
            cx, cy = xs[-1], ys[-1]
            if u == "M":
                sx, sy = cx, cy
                cmd = "l" if rel else "L"
    if not xs:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def extract(path: str | Path) -> list[Sequence]:
    path = str(path)
    try:
        # 工作台只读取本地几何形状，不展开实体，不接受外部引用或畸形文档。
        tree = etree.parse(path, etree.XMLParser(no_network=True, resolve_entities=False,
                                                 load_dtd=False, huge_tree=False, recover=False))
    except Exception:
        raise
    root = tree.getroot()
    defs: dict[str, tuple] = {}      # id -> (kind, bbox centre offset, size)
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        tag = el.tag.replace(_NS, "")
        eid = el.get("id")
        if eid and tag in ("path", "circle", "rect", "ellipse"):
            bb = _elem_bbox(el, tag)
            if bb is not None:
                defs[eid] = bb
    families: dict[tuple, Family] = {}
    order = 0
    # cumulative transforms by walking the tree
    ctm_of = {root: parse_transform(root.get("transform"))}
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        parent = el.getparent()
        M = ctm_of.get(parent, (1, 0, 0, 1, 0, 0)) if parent is not None else (1, 0, 0, 1, 0, 0)
        if el is not root:
            M = _mat_mul(M, parse_transform(el.get("transform")))
            ctm_of[el] = M
        tag = el.tag.replace(_NS, "")
        if el.get("id") in defs and parent is not None and parent.tag.replace(_NS, "") == "defs":
            continue
        centre, sig, grp = None, None, ()
        if tag == "use":
            href = (el.get(_XLINK) or el.get("href") or "").lstrip("#")
            if href in defs:
                bx0, by0, bx1, by1 = defs[href]
                w, h = bx1 - bx0, by1 - by0
                if 0 < w <= MAX_MARKER and 0 < h <= MAX_MARKER and 0.5 <= w / h <= 2.0:
                    x = _length(el.get("x")) + (bx0 + bx1) / 2
                    y = _length(el.get("y")) + (by0 + by1) / 2
                    centre = _apply(M, x, y)
                    sig = ("use", href, round(w, 1), round(h, 1))
                    grp = (el.get("style", "")[:60], el.get("fill"))
        elif tag in ("circle", "ellipse", "rect", "path"):
            bb = _elem_bbox(el, tag)
            if bb is not None:
                w, h = bb[2] - bb[0], bb[3] - bb[1]
                if 0 < w <= MAX_MARKER and 0 < h <= MAX_MARKER and 0.5 <= w / h <= 2.0:
                    centre = _apply(M, (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2)
                    sig = (tag, round(w, 1), round(h, 1))
                    grp = (el.get("style", "")[:60], el.get("fill"), el.get("stroke"))
        if centre is not None:
            panel = None
            anc = el
            while anc is not None:
                cp = anc.get("clip-path") if isinstance(anc.tag, str) else None
                if cp:
                    panel = cp
                    break
                anc = anc.getparent()
            key = (panel, sig)
            fam = families.get(key)
            if fam is None:
                fam = families[key] = Family(sig)
            fam.markers.append(Marker(centre[0], centre[1], order, grp))
            order += 1
    out: list[Sequence] = []
    k = 0
    for fam in families.values():
        if len(fam.markers) < config.MIN_POINTS:
            continue
        out.extend(sequences_from_family(fam, "svg", path, "", f"fam{k}", PRECISION, True))
        k += 1
    return out


def _elem_bbox(el, tag):
    try:
        if tag == "circle":
            cx, cy, r = float(el.get("cx", 0)), float(el.get("cy", 0)), float(el.get("r", 0))
            return cx - r, cy - r, cx + r, cy + r
        if tag == "ellipse":
            cx, cy = float(el.get("cx", 0)), float(el.get("cy", 0))
            rx, ry = float(el.get("rx", 0)), float(el.get("ry", 0))
            return cx - rx, cy - ry, cx + rx, cy + ry
        if tag == "rect":
            x, y = float(el.get("x", 0)), float(el.get("y", 0))
            w, h = float(el.get("width", 0)), float(el.get("height", 0))
            return x, y, x + w, y + h
        if tag == "path":
            d = el.get("d")
            return _path_bbox(d) if d else None
    except ValueError:
        return None
    return None
