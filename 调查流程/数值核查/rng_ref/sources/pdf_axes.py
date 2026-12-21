"""Optional tick-label calibration so hits can be reported in data units."""

from __future__ import annotations

import re

import numpy as np

from .model import Affine

_NUM = re.compile(r"^[−\-+]?\d+(?:[.,]\d+)?%?$")
_THOUSANDS = re.compile(r"^[−\-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?%?$")     # 1,000 or 12,345.6


def _parse(text: str) -> float | None:
    """A tick label as a number. `1,000` and `12,500` are thousands (a comma followed by exactly three
    digits; until 2026-11-19 they read as 1.0 and 12.5); any other single comma is a decimal comma."""
    raw = text.strip()
    if _THOUSANDS.match(raw):
        t = raw.replace("−", "-").replace(",", "").rstrip("%")
    elif _NUM.match(raw):
        t = raw.replace("−", "-").replace(",", ".").rstrip("%")
    else:
        return None
    try:
        return float(t)
    except ValueError:
        return None


def _tick_points(words, bbox, axis):
    x0, y0, x1, y1 = bbox
    pts = []
    for w in words:
        wx0, wy0, wx1, wy1, text = w[:5]
        val = _parse(text)
        if val is None:
            continue
        cx, cy = (wx0 + wx1) / 2, (wy0 + wy1) / 2
        if axis == "x" and y1 - 2 <= cy <= y1 + 25 and x0 - 15 <= cx <= x1 + 15:
            pts.append((cx, val))
        elif axis == "y" and x0 - 45 <= cx <= x0 + 2 and y0 - 10 <= cy <= y1 + 10:
            pts.append((cy, val))
    return pts


def is_numeric_axis(words, bbox, axis: str) -> bool:
    """True when the axis carries any numeric tick label, linear or not (a log axis may show
    only one decade label). Category axes carry text labels."""
    return len(_tick_points(words, bbox, axis)) >= 1


def calibrate(words, bbox: tuple[float, float, float, float], axis: str) -> Affine | None:
    """Fit value = a + b*coord from numeric words aligned with the family's bounding box.

    `words` is page.get_text("words"): (x0, y0, x1, y1, text, ...). For axis 'x' tick labels
    sit just below the markers; for 'y' they sit just left of them.
    """
    x0, y0, x1, y1 = bbox
    pts = []
    for w in words:
        wx0, wy0, wx1, wy1, text = w[:5]
        val = _parse(text)
        if val is None:
            continue
        cx, cy = (wx0 + wx1) / 2, (wy0 + wy1) / 2
        if axis == "x" and y1 - 2 <= cy <= y1 + 25 and x0 - 15 <= cx <= x1 + 15:
            pts.append((cx, val))
        elif axis == "y" and x0 - 45 <= cx <= x0 + 2 and y0 - 10 <= cy <= y1 + 10:
            pts.append((cy, val))
    if len(pts) < 3:
        return None
    coords_all = np.array([p[0] for p in pts])
    if len(np.unique(np.round(coords_all, 0))) < len(pts) * 0.8:
        return None
    coords = np.array([p[0] for p in pts])
    vals = np.array([p[1] for p in pts])
    if len(np.unique(vals)) < 3 or np.ptp(coords) <= 0:
        return None
    b, a = np.polyfit(coords, vals, 1)
    pred = a + b * coords
    ss_res = float(((vals - pred) ** 2).sum())
    ss_tot = float(((vals - vals.mean()) ** 2).sum())
    if ss_tot <= 0 or 1 - ss_res / ss_tot < 0.999:
        return None
    return Affine(float(a), float(b))
