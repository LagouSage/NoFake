"""Marker blobs from raster images. Pixel order carries no data order, so sequences are unordered.

Pipeline: threshold against the dominant background colour, take connected components, estimate
the unit marker size, split touching markers at distance-transform peaks, and group blobs into
families by size and colour (one plotted series each). Each family is then judged for whether it
plausibly consists of plot markers; implausible families (text, histology, hatching, dotted
lines) are still returned, flagged, so callers can count them, but the screener skips them.
Line-drawn 'x' and '+' markers are found separately (strokes.py), one family per colour.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .. import config
from . import strokes
from .common import Family, Marker, sequences_from_family
from .model import Sequence

PRECISION_PX = 0.5
MIN_AREA = 4
MAX_AREA = 2500
TEMPLATE = 16

# A family is a plausible set of plot markers only if its single (unmerged) blobs are copies of
# one glyph and stand apart from other ink:
#  - shape identity: each blob's mask scaled to 16x16 is compared with the family's median
#    template; median L1 difference / template ink is <= 0.115 for markers in PNG and JPEG
#    renderings at 100-300 dpi, and >= 0.117 for text-polluted or cell groups;
#  - isolation: letters have neighbouring ink of other shapes beside them (left/right for
#    horizontal text, above/below for rotated labels); neighbours from the same family (other
#    markers) do not count;
#  - size: blobs under ~9 px (3x3) are dither, hatching or noise;
#  - no lattice: bar-chart dot hatching repeats on a grid;
#  - no dotted lines: blobs whose two nearest neighbours are equidistant and opposite are links
#    of an evenly spaced chain (gridlines, dashed curves, marker-decorated model lines).
# Calibrated on synthetic matplotlib figures (PNG and JPEG) against 16 randomly sampled
# biomedical papers whose blob families were text, histology, hatching or dotted lines.
PLAUSIBLE_MAX_SHAPE_DIFF = 0.11
PLAUSIBLE_MAX_ADJACENT = 0.5
PLAUSIBLE_MIN_AREA = 9
LATTICE_UNIQUE_FRACTION = 0.35
DOTTED_MIN_RUN = 5            # blobs sharing a column/row needed to test for regular spacing
DOTTED_MAX_SPACING_CV = 0.1   # robust CV of gaps below which a run is a dotted line
DOTTED_MAX_FRACTION = 0.5     # families with more of their blobs in dotted runs are rejected
# Character recognition (Tesseract) rejects families made of text glyphs, chiefly repeated digits
# in tick labels and tables, which pass the shape rules. It runs only on images that still hold a
# plausible family of OCR_GATE_POINTS or more, reads the image upright and rotated 90 degrees,
# and counts a blob as text only when it lies in a recognised word that contains a character no
# plot marker resembles (a digit 1-9, or a letter outside the round/symmetric set below) and
# that has 2+ characters or spans several separate blobs. Rows of circles or squares that
# Tesseract reads as "oo", "00" or "OD" therefore never count; tick labels like "100" do.
OCR_GATE_POINTS = 20
OCR_MIN_CONF = 60
OCR_MAX_TEXT_FRACTION = 0.3
MARKER_LIKE_CHARS = set("oO0QDCceaunvVxXsSzZ")
# Plot-canvas gates. The marker tests above only ask whether blobs look like markers; nothing
# asked whether the image is a plot at all, and on a CT, MRI or fluorescence image the modal
# colour is black, so bright specks of anatomy or noise became "markers" and could pass.
#  - image level: plots in papers are drawn on a light canvas; an image whose background
#    (modal colour) is darker than DARK_BG_MAX_LUMA is not screened at all;
#  - family level, for composite figures (a scan panel beside a plot on a white page): the
#    padded bounding box of a plot's markers is mostly background, while a scan, micrograph,
#    photo or map is mostly ink. A family is rejected when the background fraction of its box is
#    below TONE_MIN_BG_FRACTION. The grey-level entropy of the ink is recorded but not used:
#    calibrated on 327 images from a 345-paper corpus (2026-11-08), coloured anti-aliased
#    scatterplots measure 4.0-4.8 bits, the same as photos, so it does not separate them
#    (the Yuan 2025 Fig. 2 JPEG positive measures 4.08). Background fraction does: photos, maps
#    and renderings fell below 0.5, real plot panels above 0.6 (the Yuan figure: 0.96).
DARK_BG_MAX_LUMA = 180
TONE_PAD_FRACTION = 0.1
TONE_MIN_BG_FRACTION = 0.5
TONE_MAX_ENTROPY: float | None = None      # measured only; see above
#  - marker level (measured, not gated): the median background fraction of a thin ring around
#    each marker. Specks in a CT/PET panel sit on tissue (ring ~0), but so do markers in dense
#    real scatterplots, whose neighbours are other markers (measured 0.10-0.35 on real dense
#    scatters in the same calibration set), so a threshold would discard genuine data. Recorded
#    as `ring_bg` for audit; RING_MIN_BG stays None.
RING_MIN_BG: float | None = None
#: (locator, reason) of images skipped by the canvas gate since the last reset; screen_file
#: resets it per file and records it, so coverage can say how many were skipped and why.
SKIPPED: list[tuple[str, str]] = []
MAX_IMAGE_PIXELS = config.MAX_IMAGE_PIXELS


def _is_text_word(t: str) -> bool:
    return any(ch.isalnum() and ch not in MARKER_LIKE_CHARS for ch in t)


def _background_colour(img: np.ndarray) -> np.ndarray:
    """The modal colour (quantised to 16 levels per channel), as RGB."""
    q = (img // 16).reshape(-1, 3)
    keys = q[:, 0].astype(np.int64) * 256 + q[:, 1] * 16 + q[:, 2]
    bg_key = int(np.bincount(keys).argmax())
    return np.array([bg_key // 256, (bg_key // 16) % 16, bg_key % 16]) * 16 + 8


def _background_mask(img: np.ndarray, bg: np.ndarray | None = None) -> np.ndarray:
    if bg is None:
        bg = _background_colour(img)
    diff = np.abs(img.astype(np.int16) - bg[None, None, :]).sum(axis=2)
    return (diff > 60).astype(np.uint8)


def luminance(rgb) -> float:
    r, g, b = (float(v) for v in rgb[:3])
    return 0.299 * r + 0.587 * g + 0.114 * b


def region_tone(img: np.ndarray, bg: np.ndarray, bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    """(background fraction, grey-level entropy in bits of the non-background pixels) inside a
    padded bounding box. Plots: mostly background, few flat inks. Scans/photos: continuous tone."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = bbox
    pad = TONE_PAD_FRACTION * max(x1 - x0, y1 - y0, 20)
    xa, xb = int(max(0, x0 - pad)), int(min(w, x1 + pad + 1))
    ya, yb = int(max(0, y0 - pad)), int(min(h, y1 + pad + 1))
    reg = img[ya:yb, xa:xb]
    if reg.size == 0:
        return 1.0, 0.0
    ink = _background_mask(reg, bg).astype(bool)
    bg_frac = 1.0 - float(ink.mean())
    if not ink.any():
        return bg_frac, 0.0
    grey = (reg[ink].astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32))
    hist = np.bincount(np.clip(grey // 8, 0, 31).astype(int), minlength=32).astype(float)
    p = hist[hist > 0] / hist.sum()
    return bg_frac, float(-(p * np.log2(p)).sum())


def _tone_gate(fam, img: np.ndarray, bg: np.ndarray) -> None:
    """Reject a still-plausible family whose surroundings are continuous tone."""
    if not fam.extra.get("plausible") or not len(fam.markers):
        return
    bg_frac, ent = region_tone(img, bg, (float(fam.xs.min()), float(fam.ys.min()),
                                         float(fam.xs.max()), float(fam.ys.max())))
    ring = ring_background(img, bg, fam.xs, fam.ys, float(fam.extra.get("area") or fam.extra.get("marker_px", 3) ** 2))
    fam.extra["bg_fraction"] = round(bg_frac, 3)
    fam.extra["tone_entropy"] = round(ent, 2)
    fam.extra["ring_bg"] = round(ring, 3)
    if bg_frac < TONE_MIN_BG_FRACTION or (TONE_MAX_ENTROPY is not None and ent > TONE_MAX_ENTROPY):
        fam.extra["plausible"] = False
        fam.extra["reason"] = "continuous-tone region (scan, micrograph or photo)"
    elif RING_MIN_BG is not None and ring < RING_MIN_BG:
        fam.extra["plausible"] = False
        fam.extra["reason"] = "markers sit on image content, not on the plot canvas (scan or photo)"


def ring_background(img: np.ndarray, bg: np.ndarray, xs: np.ndarray, ys: np.ndarray, area: float) -> float:
    """Median over markers of the background fraction in a 3-px ring just outside each marker."""
    h, w = img.shape[:2]
    r_in = max(2.0, 0.75 * np.sqrt(max(area, 4.0))) + 1.0
    r_out = r_in + 3.0
    k = int(np.ceil(r_out))
    dy, dx = np.mgrid[-k:k + 1, -k:k + 1]
    d = np.hypot(dx, dy)
    sel = (d >= r_in) & (d <= r_out)
    oy, ox = dy[sel], dx[sel]
    fr = []
    step = max(1, len(xs) // 400)                      # at most ~400 markers sampled
    for x, y in zip(xs[::step], ys[::step]):
        px = np.clip(np.round(x).astype(int) + ox, 0, w - 1)
        py = np.clip(np.round(y).astype(int) + oy, 0, h - 1)
        diff = np.abs(img[py, px].astype(np.int16) - bg[None, :]).sum(axis=1)
        fr.append(float((diff <= 60).mean()))
    return float(np.median(fr)) if fr else 1.0


def _unit_area(stats: np.ndarray) -> float | None:
    """Modal area of compact (roughly square, well filled) components: the unit marker size."""
    compact = []
    for x, y, bw, bh, area in stats[1:]:
        if MIN_AREA <= area <= MAX_AREA and bw > 0 and bh > 0 and 0.8 <= bw / bh <= 1.25 and area >= 0.6 * bw * bh:
            compact.append(area)
    if len(compact) < 5:
        return None
    bins = np.round(np.sqrt(compact)).astype(int)
    vals, counts = np.unique(bins, return_counts=True)
    if counts.max() < 5:
        return None
    mode = vals[counts.argmax()]
    return float(np.median([a for a, b in zip(compact, bins) if b == mode]))


def _split_merged(sub: np.ndarray, x: int, y: int, ys: np.ndarray, xs: np.ndarray,
                  area: int, unit_area: float) -> list[tuple[float, float]]:
    """Centres of touching markers inside one component, from distance-transform peaks.
    Hollow or thin shapes (text glyphs, axis ticks) are not unions of discs: none returned."""
    cnts, _ = cv2.findContours(sub.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull_area = sum(cv2.contourArea(cv2.convexHull(c)) for c in cnts) or 1.0
    if area / hull_area < 0.75:
        return []
    unit_r = np.sqrt(unit_area / np.pi)
    dist = cv2.distanceTransform(sub.astype(np.uint8), cv2.DIST_L2, 5)
    k = max(3, int(0.6 * unit_r))
    dil = cv2.dilate(dist, np.ones((k | 1, k | 1), np.uint8))
    peaks = np.argwhere((dist >= dil - 1e-6) & (dist >= 0.55 * unit_r))
    if len(peaks) < 2:
        return []
    kept: list[tuple[int, int]] = []
    for py, px in peaks:
        if all((py - qy) ** 2 + (px - qx) ** 2 > (0.6 * unit_r) ** 2 for qy, qx in kept):
            kept.append((py, px))
    K = np.array(kept, dtype=np.float64)
    owner = ((ys[:, None] - K[None, :, 0]) ** 2 + (xs[:, None] - K[None, :, 1]) ** 2).argmin(axis=1)
    centres = []
    for j in range(len(kept)):
        sel = owner == j
        if sel.sum() >= 0.5 * unit_area:
            centres.append((x + xs[sel].mean(), y + ys[sel].mean()))
    return centres


def _has_foreign_neighbour(labels: np.ndarray, comp_family: np.ndarray, i: int,
                           x: int, y: int, bw: int, bh: int) -> bool:
    """Other ink, not from the same family, within 0.8 blob widths left/right on the same line
    or 0.8 heights above/below in the same column (rotated text)."""
    H, W = labels.shape
    cy, cx = y + bh // 2, x + bw // 2
    horiz = labels[max(0, cy - bh // 4): cy + bh // 4 + 1, max(0, x - int(0.8 * bw) - 1): min(W, x + bw + int(0.8 * bw) + 1)]
    vert = labels[max(0, y - int(0.8 * bh) - 1): min(H, y + bh + int(0.8 * bh) + 1), max(0, cx - bw // 4): cx + bw // 4 + 1]
    me = comp_family[i]
    for band in (horiz, vert):
        other = np.unique(band)
        other = other[(other != 0) & (other != i)]
        if len(other) and (me < 0 or (comp_family[other] != me).any()):
            return True
    return False


def _run_fraction(xs: np.ndarray, ys: np.ndarray) -> float:
    """Fraction of blobs lying in runs that share a column or row and have constant spacing."""
    in_line = np.zeros(len(xs), dtype=bool)
    for a, b in ((xs, ys), (ys, xs)):
        key = np.round(a / 1.5).astype(np.int64)
        for k in np.unique(key):
            idx = np.nonzero(key == k)[0]
            if len(idx) < DOTTED_MIN_RUN:
                continue
            gaps = np.diff(np.sort(b[idx]))
            gaps = gaps[gaps > 0]
            if len(gaps) < DOTTED_MIN_RUN - 1:
                continue
            med = float(np.median(gaps))
            if med > 0 and 1.4826 * float(np.median(np.abs(gaps - med))) / med <= DOTTED_MAX_SPACING_CV:
                in_line[idx] = True
    return float(in_line.mean())


def _chain_fraction(xs: np.ndarray, ys: np.ndarray) -> float:
    """Fraction of blobs that are links of an evenly spaced chain in any direction: their two
    nearest neighbours are at nearly equal distances in nearly opposite directions."""
    from scipy.spatial import cKDTree
    P = np.column_stack([xs, ys])
    if len(P) < DOTTED_MIN_RUN:
        return 0.0
    _, idx = cKDTree(P).query(P, k=3)
    v1 = P[idx[:, 1]] - P
    v2 = P[idx[:, 2]] - P
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    ok = (n1 > 0) & (n2 > 0)
    cos = np.ones(len(P))
    cos[ok] = (v1[ok] * v2[ok]).sum(axis=1) / (n1[ok] * n2[ok])
    ratio = np.where(n2 > 0, n1 / np.maximum(n2, 1e-12), 0.0)
    return float((ok & (ratio >= 1 - DOTTED_MAX_SPACING_CV) & (cos <= -0.97)).mean())


def _dotted_fraction(xs: np.ndarray, ys: np.ndarray) -> float:
    """Dotted lines, dashed curves and marker-decorated model lines: evenly spaced runs in a
    column/row, or evenly spaced chains in any direction."""
    return max(_run_fraction(xs, ys), _chain_fraction(xs, ys))


_OCR_OK: bool | None = None


def ocr_available() -> bool:
    global _OCR_OK
    if _OCR_OK is None:
        try:
            import pytesseract
            pytesseract.get_tesseract_version()
            _OCR_OK = True
        except Exception:  # noqa: BLE001
            _OCR_OK = False
    return _OCR_OK


def _rotate_bound(img: np.ndarray, angle: float):
    """Rotate counter-clockwise by `angle` degrees onto an enlarged canvas; also return the
    inverse affine map from rotated to original pixel coordinates."""
    H, W = img.shape[:2]
    M = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nW, nH = int(H * sin + W * cos), int(H * cos + W * sin)
    M[0, 2] += nW / 2 - W / 2
    M[1, 2] += nH / 2 - H / 2
    rot = cv2.warpAffine(img, M, (nW, nH), borderValue=255)
    return rot, cv2.invertAffineTransform(M)


def _ocr_words(img: np.ndarray) -> list[tuple[int, int, int, int, str]]:
    """Word boxes (x0, y0, x1, y1, text) in original image coordinates. Text is read upright and
    rotated 90 degrees (vertical axis labels). Reading at +-45 degrees was tried and rejected:
    Tesseract then reads tilted triangles and squares as letters and digits."""
    import pytesseract
    grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    words = []
    for angle in (0, 90):
        if angle == 0:
            im, inv = grey, None
        else:
            im, inv = _rotate_bound(grey, angle)
        d = pytesseract.image_to_data(im, config="--psm 11", output_type=pytesseract.Output.DICT)
        for text, conf, x, y, w, h in zip(d["text"], d["conf"], d["left"], d["top"], d["width"], d["height"]):
            t = "".join(ch for ch in str(text) if ch.isalnum())
            try:
                c = float(conf)
            except ValueError:
                continue
            if not t or c < OCR_MIN_CONF:
                continue
            if inv is None:
                words.append((x, y, x + w, y + h, t))
            else:
                corners = np.array([[x, y, 1], [x + w, y, 1], [x, y + h, 1], [x + w, y + h, 1]], dtype=np.float64)
                pts = corners @ inv.T
                words.append((int(pts[:, 0].min()), int(pts[:, 1].min()), int(pts[:, 0].max()), int(pts[:, 1].max()), t))
    return words


def _text_fraction(words, labels: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> float:
    """Fraction of a family's markers lying inside qualifying OCR word boxes."""
    boxes = []
    for x0, y0, x1, y1, t in words:
        if not _is_text_word(t):
            continue
        if len(t) >= 2:
            boxes.append((x0, y0, x1, y1))
            continue
        ids = np.unique(labels[max(0, y0):y1 + 1, max(0, x0):x1 + 1])
        if (ids != 0).sum() >= 2:
            boxes.append((x0, y0, x1, y1))
    if not boxes:
        return 0.0
    B = np.array(boxes, dtype=np.float64)
    inside = ((xs[:, None] >= B[None, :, 0] - 1) & (xs[:, None] <= B[None, :, 2] + 1) &
              (ys[:, None] >= B[None, :, 1] - 1) & (ys[:, None] <= B[None, :, 3] + 1)).any(axis=1)
    return float(inside.mean())


def _plausibility(singles: list[tuple], xs: np.ndarray, ys: np.ndarray) -> dict:
    """singles: (area, 16x16 template, has foreign neighbour) of the family's unmerged blobs."""
    out = {"plausible": False, "n_single": len(singles)}
    if len(singles) < 5:
        out["reason"] = "too few single blobs"
        return out
    area = float(np.median([t[0] for t in singles]))
    M = np.stack([t[1] for t in singles])
    tpl = np.median(M, axis=0)
    shape_diff = float(np.median(np.abs(M - tpl).sum(axis=(1, 2))) / max(float(tpl.sum()), 1e-9))
    adjacent = float(np.mean([t[2] for t in singles]))
    ux = len(np.unique(np.round(xs))) / len(xs)
    uy = len(np.unique(np.round(ys))) / len(ys)
    dotted = _dotted_fraction(xs, ys)
    out.update({"area": area, "shape_diff": round(shape_diff, 3), "adjacent": round(adjacent, 3),
                "unique_x": round(ux, 3), "unique_y": round(uy, 3), "dotted": round(dotted, 3)})
    if area < PLAUSIBLE_MIN_AREA:
        out["reason"] = "blobs too small (dither, hatching)"
    elif shape_diff > PLAUSIBLE_MAX_SHAPE_DIFF:
        out["reason"] = "blob shapes differ (text, cells)"
    elif adjacent > PLAUSIBLE_MAX_ADJACENT:
        out["reason"] = "blobs touch other ink (text, ticks)"
    elif ux < LATTICE_UNIQUE_FRACTION and uy < LATTICE_UNIQUE_FRACTION:
        out["reason"] = "lattice (hatching or pattern fill)"
    elif dotted > DOTTED_MAX_FRACTION:
        out["reason"] = "evenly spaced chains (dotted or marker-decorated lines)"
    else:
        out["plausible"] = True
    return out


def extract_array(img: np.ndarray, kind: str, file: str, locator: str, ocr: bool = True) -> list[Sequence]:
    if img.ndim == 3 and img.shape[2] in (1, 2):      # grey (+ alpha)
        img = img[..., 0]
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    img = np.ascontiguousarray(img[..., :3])
    h, w = img.shape[:2]
    if h < 50 or w < 50:
        return []
    if h * w > MAX_IMAGE_PIXELS:
        SKIPPED.append((locator, "too_many_pixels"))
        return []
    bg = _background_colour(img)
    if luminance(bg) < DARK_BG_MAX_LUMA:
        SKIPPED.append((locator, "dark_background"))
        return []
    mask = _background_mask(img, bg)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    unit_area = _unit_area(stats)

    # pass 1: assign every usable component to a family (size bin, colour); find marker centres
    family_ids: dict[tuple, int] = {}
    comp_family = np.full(n, -1, dtype=np.int64)
    comp_centres: dict[int, list[tuple[float, float]]] = {}
    comp_single: dict[int, np.ndarray] = {}           # unmerged blobs: 16x16 template
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < MIN_AREA or bw == 0 or bh == 0:
            continue
        sub = labels[y:y + bh, x:x + bw] == i
        ys_, xs_ = np.nonzero(sub)
        grp = tuple((img[y + ys_, x + xs_].mean(axis=0) // 32).astype(int))
        if unit_area and 1.6 * unit_area < area <= 40 * unit_area:
            centres = _split_merged(sub, x, y, ys_, xs_, area, unit_area)
            if not centres:
                continue
            sig = ("unit", grp)
        elif area <= MAX_AREA and 0.5 <= bw / bh <= 2.0 and area >= 0.4 * bw * bh:
            centres = [(float(cents[i][0]), float(cents[i][1]))]
            size = "unit" if unit_area and 0.6 * unit_area <= area <= 1.5 * unit_area else int(round(np.sqrt(area) / 3))
            sig = (size, grp)
            comp_single[i] = cv2.resize(sub.astype(np.float32), (TEMPLATE, TEMPLATE), interpolation=cv2.INTER_AREA)
        else:
            continue
        comp_family[i] = family_ids.setdefault(sig, len(family_ids))
        comp_centres[i] = centres

    # pass 2: build families; isolation needs to know which neighbours share the family
    families: dict[int, Family] = {}
    singles: dict[int, list] = {}
    order = 0
    for i in sorted(comp_centres):
        f = int(comp_family[i])
        fam = families.setdefault(f, Family(("raster", f)))
        for cx, cy in comp_centres[i]:
            fam.markers.append(Marker(cx, cy, order, ()))
            order += 1
        if i in comp_single:
            x, y, bw, bh, area = stats[i]
            singles.setdefault(f, []).append(
                (float(area), comp_single[i], _has_foreign_neighbour(labels, comp_family, i, x, y, bw, bh)))

    kept = [(f, fam) for f, fam in families.items() if len(fam.markers) >= config.MIN_POINTS]
    for f, fam in kept:
        fam.extra = _plausibility(singles.get(f, []), fam.xs, fam.ys)

    # stroke markers ('x', '+'): one family per coloured series; blob families that are just
    # the arms of those markers are flagged so the screener skips them
    stroke_fams = []
    for k, ser in enumerate(strokes.detect(img)):
        c = ser["centres"]
        fam = Family(("stroke", ser["hue"], ser["shape"]))
        for j, (cx, cy, _) in enumerate(c):
            fam.markers.append(Marker(float(cx), float(cy), j, ()))
        fam.extra = {"plausible": True, "marker": ser["shape"], "hue": ser["hue"], "arm_px": ser["arm"],
                     "marker_px": round(ser["size"], 1), "stroke_markers": True}
        stroke_fams.append(fam)
    if stroke_fams:
        from scipy.spatial import cKDTree
        allc = np.concatenate([np.column_stack([f.xs, f.ys]) for f in stroke_fams])
        reach = 0.75 * max(ser_f.extra["marker_px"] for ser_f in stroke_fams) * 1.5
        tree = cKDTree(allc)
        for _, fam in kept:
            d, _ = tree.query(np.column_stack([fam.xs, fam.ys]))
            if fam.extra.get("plausible") and np.mean(d <= reach) >= 0.8:
                fam.extra["plausible"] = False
                fam.extra["reason"] = "fragments of stroke markers ('x'/'+'), extracted separately"
    # plot-canvas gate: the markers must sit on flat background, not in a scan or photo
    for _, fam in kept:
        _tone_gate(fam, img, bg)
    for fam in stroke_fams:
        _tone_gate(fam, img, bg)
    # character recognition, only where a sizeable family survived the shape rules
    if ocr and any(fam.extra.get("plausible") and len(fam.markers) >= OCR_GATE_POINTS for _, fam in kept):
        if ocr_available():
            try:
                words = _ocr_words(img)
            except Exception:  # noqa: BLE001
                words = None
            for _, fam in kept:
                if not fam.extra.get("plausible") or words is None:
                    continue
                tf = _text_fraction(words, labels, fam.xs, fam.ys)
                fam.extra["text_fraction"] = round(tf, 3)
                if tf > OCR_MAX_TEXT_FRACTION:
                    fam.extra["plausible"] = False
                    fam.extra["reason"] = "recognised as text (OCR)"
        else:
            for _, fam in kept:
                fam.extra["ocr"] = "unavailable"
    out: list[Sequence] = []
    for k, (f, fam) in enumerate(kept):
        out.extend(sequences_from_family(fam, kind, file, locator, f"fam{k}", PRECISION_PX, False))
    for k, fam in enumerate(stroke_fams):
        out.extend(sequences_from_family(fam, kind, file, locator, f"stroke{k}", PRECISION_PX, False))
    return out


def _pil_size(path: str) -> tuple[int, int] | None:
    """(width, height) from the file header, without decoding the image."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception:  # noqa: BLE001 -- no Pillow, or a format it does not know
        return None


def extract(path: str | Path) -> list[Sequence]:
    path = str(path)
    size = _pil_size(path)
    if size is not None and size[0] * size[1] > MAX_IMAGE_PIXELS:
        SKIPPED.append(("", "too_many_pixels"))
        return []
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        # OpenCV has no GIF reader (and lacks some TIFF variants): first frame through Pillow
        try:
            from PIL import Image
            with Image.open(path) as im:
                rgb = np.asarray(im.convert("RGB"))
        except Exception:  # noqa: BLE001
            SKIPPED.append(("", "unreadable_image"))
            return []
        return extract_array(rgb, "raster", path, "")
    return extract_array(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), "raster", path, "")
