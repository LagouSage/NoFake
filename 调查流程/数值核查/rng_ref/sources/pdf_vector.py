# Modified by NoFake. Text-table extraction is disabled and explicit requests raise an error.
"""Marker families from vector PDF pages, in drawing order; embedded images go to the raster adapter."""

from __future__ import annotations

from pathlib import Path

import pymupdf as fitz
import numpy as np

from .. import config
from .common import Family, Marker, sequences_from_family
from .model import Sequence
from .pdf_axes import calibrate, is_numeric_axis

PRECISION_PT = 2e-3        # coordinate rounding in typical PDF content streams
MIN_MARKER = 0.3           # pt
MAX_MARKER = 30.0          # pt
MIN_IMAGE_PX = 300         # embedded images smaller than this are ignored
MAX_IMAGE_PAGE_FRACTION = 0.8   # larger embedded images are page scans, not figures
MAX_PAGES = 60


def _signature(d) -> tuple | None:
    x0, y0, x1, y1 = d["rect"]
    w, h = max(0.0, x1 - x0), max(0.0, y1 - y0)
    if w < MIN_MARKER or h < MIN_MARKER or w > MAX_MARKER or h > MAX_MARKER:
        return None
    if not (0.5 <= w / h <= 2.0):
        return None
    ops = tuple(it[0] for it in d["items"])
    if not ops or set(ops) == {"l"} and len(ops) < 3:
        return None
    fill = d.get("fill")
    color = d.get("color")
    t = d.get("type")
    if t == "s" and ops.count("c") < 4:        # stroke-only shapes must look like circles
        return None
    def rc(c):
        return None if c is None else tuple(round(float(v), 2) for v in c)
    return (t, ops, round(w, 1), round(h, 1)), (rc(fill), rc(color))


MIN_PANEL_FRACTION = 0.004   # clip rectangles smaller than this fraction of the page are per-marker clips


def _panel_of(stack: dict, level: int, page_area: float):
    """Innermost active clip rectangle (x0, y0, x1, y1) that is large enough to be a plot panel."""
    best = None
    for k, r in stack.items():
        area = max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])
        if k < level and MIN_PANEL_FRACTION * page_area <= area < 0.95 * page_area:
            if best is None or k > best[0]:
                best = (k, r)
    if best is None:
        return None
    return tuple(round(v, 1) for v in best[1])


def families_on_page(page) -> list[Family]:
    """Marker families keyed by (plot panel, shape, size); colour kept as a sub-group.

    Panels come from clip rectangles (matplotlib, ggplot/cairo and most plotting libraries clip
    each axes to its plot area), so markers of the same style in different subplots form
    separate families with their own axes.
    """
    page_area = page.rect.get_area()
    groups: dict[tuple, Family] = {}
    stack: dict[int, object] = {}
    order = 0
    # get_cdrawings: the raw path dictionaries (rects and points as tuples). get_drawings wraps every
    # point in a Point object, which was half of the parse time of a PDF (2026-11-19 profile).
    for d in page.get_cdrawings(extended=True):
        lvl = d.get("level", 0)
        if d.get("type") == "clip":
            for k in [k for k in stack if k >= lvl]:
                del stack[k]
            sc = d.get("scissor")
            if sc is not None:
                stack[lvl] = tuple(sc)
            continue
        if d.get("type") == "group":
            continue
        for k in [k for k in stack if k >= lvl]:
            del stack[k]
        order += 1
        sig = _signature(d)
        if sig is None:
            continue
        shape, colour = sig
        panel = _panel_of(stack, lvl, page_area)
        key = (panel, shape)
        x0, y0, x1, y1 = d["rect"]
        fam = groups.get(key)
        if fam is None:
            fam = groups[key] = Family(shape, panel=panel)
        fam.markers.append(Marker((x0 + x1) / 2, (y0 + y1) / 2, order, colour))
    fams = [f for f in groups.values() if len(f.markers) >= config.MIN_POINTS]
    # drop legend-like families: nearly all markers at identical positions
    out = []
    for f in fams:
        xs, ys = f.xs, f.ys
        if len(np.unique(np.round(xs, 2))) < 3 and len(np.unique(np.round(ys, 2))) < 3:
            continue
        out.append(f)
    return out


def _image_array(doc, page, info) -> np.ndarray | None:
    """RGB array of an embedded figure image, or None for small images and page scans."""
    xref = info[0]
    if info[2] < MIN_IMAGE_PX or info[3] < MIN_IMAGE_PX or info[2] * info[3] > config.MAX_IMAGE_PIXELS:
        return None
    rects = page.get_image_rects(xref)
    if rects and max(r.get_area() for r in rects) > MAX_IMAGE_PAGE_FRACTION * page.rect.get_area():
        return None
    pix = fitz.Pixmap(doc, xref)
    if pix.colorspace is None:                 # stencil/mask images: treat as grey
        pix = fitz.Pixmap(fitz.csGRAY, pix) if pix.n - pix.alpha == 1 else None
        if pix is None:
            return None
    if pix.n - pix.alpha not in (1, 3):
        pix = fitz.Pixmap(fitz.csRGB, pix)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.alpha:
        arr = arr[..., :pix.n - 1]
    return arr


def extract(path: str | Path, include_images: bool = True, max_pages: int = MAX_PAGES,
            include_tables: bool = False) -> list[Sequence]:
    path = str(path)
    with fitz.open(path) as doc:
        return _extract(doc, path, include_images, max_pages, include_tables)


def _extract(doc, path: str, include_images: bool, max_pages: int, include_tables: bool) -> list[Sequence]:
    out: list[Sequence] = []
    if include_tables:                        # text tables, which carry no drawn markers
        raise ValueError("本地仅引入图像适配器，文字原表由数值核查清单登记。")
    for pno in range(min(len(doc), max_pages)):
        page = doc[pno]
        try:
            fams = families_on_page(page)
        except Exception:
            continue
        words = page.get_text("words") if fams else []
        for k, fam in enumerate(fams):
            name = f"p{pno + 1}-fam{k}"
            frame = fam.panel or fam.bbox
            cx = calibrate(words, frame, "x")
            cy = calibrate(words, frame, "y")
            nx = is_numeric_axis(words, frame, "x")
            ny = is_numeric_axis(words, frame, "y")
            out.extend(sequences_from_family(fam, "pdf_vector", path, f"page {pno + 1}", name,
                                             PRECISION_PT, True, cx, cy, nx, ny))
        if include_images:
            from .raster import extract_array
            for ino, info in enumerate(page.get_images(full=True)):
                try:                                   # one undecodable image must not hide the others
                    arr = _image_array(doc, page, info)
                    if arr is not None:
                        out.extend(extract_array(arr, "pdf_image", path, f"page {pno + 1} image {ino + 1}"))
                except Exception:  # noqa: BLE001
                    continue
    return out


def inventory(path: str | Path, max_pages: int = MAX_PAGES) -> dict:
    """What kinds of graphics a PDF contains, for triage and coverage statistics."""
    with fitz.open(str(path)) as doc:
        return _inventory(doc, max_pages)


def _inventory(doc, max_pages: int) -> dict:
    inv = {"pages": len(doc), "pages_with_text": 0, "images_total": 0, "images_small": 0,
           "images_page_scan": 0, "images_figure": 0, "pages_with_figure_images": 0}
    for pno in range(min(len(doc), max_pages)):
        page = doc[pno]
        if len(page.get_text("words")) > 50:
            inv["pages_with_text"] += 1
        fig_here = False
        page_area = page.rect.get_area()
        for info in page.get_images(full=True):
            inv["images_total"] += 1
            if info[2] < MIN_IMAGE_PX or info[3] < MIN_IMAGE_PX:
                inv["images_small"] += 1
                continue
            rects = page.get_image_rects(info[0])
            if rects and max(r.get_area() for r in rects) > MAX_IMAGE_PAGE_FRACTION * page_area:
                inv["images_page_scan"] += 1
                continue
            inv["images_figure"] += 1
            fig_here = True
        inv["pages_with_figure_images"] += fig_here
    return inv
