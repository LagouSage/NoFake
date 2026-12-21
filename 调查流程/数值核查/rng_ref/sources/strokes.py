"""Stroke markers ('x' and '+') in raster images.

Line-drawn markers are not blobs: thin anti-aliased strokes break into arm fragments after
thresholding, and overlapping crosses merge into tangles, so the blob pipeline returns a cloud
of fragments. Here each saturated colour is handled on its own mask:

1. Colour masks. Pixels whose colour excess (max - min channel) is high are grouped by hue;
   each hue with enough ink is one candidate series. Grey ink (axes, text, gridlines, grey
   legend glyphs) never enters.
2. Arm responses. The mask is averaged along short line segments in the two diagonal
   directions (for 'x') and the horizontal/vertical ones (for '+'). A marker centre is where
   both of its arms are inked: response = min(arm A, arm B).
3. Centres: local maxima of the response at least one arm length apart, above a threshold
   set from the response distribution of isolated markers; refined to subpixel by the
   response-weighted centroid in a small window.

The arm length is estimated from compact components of the colour mask (isolated markers),
using a low quantile of their size so that the smallest markers still register; larger
markers respond more strongly, not less.
"""

from __future__ import annotations

import cv2
import numpy as np

MIN_EXCESS = 35          # colour excess (max - min channel, 0-255) for a pixel to count as coloured ink
HUE_BINS = 18
MIN_HUE_SHARE = 0.03     # a hue needs this share of coloured pixels (and MIN_HUE_PIXELS) to be a series
MIN_HUE_PIXELS = 400
ARM_THRESHOLD = 0.45     # mean ink along each arm at a centre
MIN_MARKERS = 15
MAX_PEAKS = 5000         # more candidate centres than this in one colour layer: texture, not a scatter


def _hue_masks(img: np.ndarray) -> list[tuple[int, np.ndarray]]:
    rgb = img.astype(np.int16)
    excess = rgb.max(axis=2) - rgb.min(axis=2)
    col = excess >= MIN_EXCESS
    if col.sum() < MIN_HUE_PIXELS:
        return []
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hue = (hsv[..., 0].astype(np.int32) * HUE_BINS) // 180
    counts = np.bincount(hue[col], minlength=HUE_BINS)
    total = counts.sum()
    out = []
    # merge each significant bin with its significant neighbours (hues straddling a bin edge)
    sig = [b for b in range(HUE_BINS) if counts[b] >= max(MIN_HUE_PIXELS / 4, 0.01 * total)]
    groups: list[list[int]] = []
    for b in sig:
        if groups and (b - groups[-1][-1]) <= 1:
            groups[-1].append(b)
        else:
            groups.append([b])
    if len(groups) > 1 and groups[0][0] == 0 and groups[-1][-1] == HUE_BINS - 1:   # hue wraps (reds)
        groups[0] = groups.pop() + groups[0]
    for g in groups:
        n = int(counts[g].sum())
        if n < MIN_HUE_PIXELS or n < MIN_HUE_SHARE * total:
            continue
        m = col & np.isin(hue, g)
        # ink strength in [0, 1]: anti-aliased stroke edges count partially
        w = np.clip((excess - MIN_EXCESS / 2) / 120.0, 0, 1) * m
        out.append((int(np.mean(g) * 180 / HUE_BINS), w.astype(np.float32)))
    return out


def _arm_size(mask: np.ndarray) -> float | None:
    n, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0.25).astype(np.uint8), connectivity=8)
    sizes = []
    for x, y, bw, bh, area in stats[1:]:
        if area >= 6 and bw >= 5 and bh >= 5 and 0.7 <= bw / bh <= 1.4 and area < 0.6 * bw * bh:
            sizes.append(max(bw, bh))
    if len(sizes) < 5:
        return None
    return float(np.percentile(sizes, 20))


def _line_kernel(r: int, direction: str) -> np.ndarray:
    k = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
    for i in range(-r, r + 1):
        if direction == "d1":
            k[r + i, r + i] = 1
        elif direction == "d2":
            k[r + i, r - i] = 1
        elif direction == "h":
            k[r, r + i] = 1
        else:
            k[r + i, r] = 1
    return k / k.sum()


def _centres(resp: np.ndarray, r: int, thr: float) -> np.ndarray:
    """Local maxima of the arm response at least `sep` apart, refined to subpixel.

    Non-maximum suppression is the dilation test itself (a pixel is kept only if it is the
    maximum of its disc); plateaus (equal neighbouring maxima) are collapsed by taking one
    pixel per connected peak region. Images whose colour layer yields more than MAX_PEAKS
    candidates are texture or photographs, not a scatter, and return nothing."""
    sep = max(3, int(round(0.8 * r)))
    dil = cv2.dilate(resp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * sep + 1, 2 * sep + 1)))
    peak = ((resp >= dil - 1e-7) & (resp >= thr)).astype(np.uint8)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(peak, connectivity=8)
    if n - 1 > MAX_PEAKS:
        return np.zeros((0, 3))
    H, W = resp.shape
    out = []
    for i in range(1, n):
        x, y = int(round(cents[i][0])), int(round(cents[i][1]))
        v = float(resp[y, x])
        y0, y1, x0, x1 = max(0, y - 2), min(H, y + 3), max(0, x - 2), min(W, x + 3)
        win = np.clip(resp[y0:y1, x0:x1].astype(np.float64) - 0.5 * v, 0, None)
        if win.sum() <= 0:
            out.append((x, y, v))
            continue
        gy, gx = np.mgrid[y0:y1, x0:x1]
        out.append((float((gx * win).sum() / win.sum()), float((gy * win).sum() / win.sum()), v))
    return np.array(out, dtype=np.float64).reshape(-1, 3)


def detect(img: np.ndarray) -> list[dict]:
    """Stroke-marker series in an RGB image: [{'hue', 'shape', 'arm', 'centres': (k, 3) x, y, score}]."""
    series = []
    for hue, mask in _hue_masks(img):
        size = _arm_size(mask)
        if size is None:
            continue
        r = max(3, int(round(0.4 * size)))
        best = None
        for shape, dirs in (("x", ("d1", "d2")), ("+", ("h", "v"))):
            a = cv2.filter2D(mask, -1, _line_kernel(r, dirs[0]))
            b = cv2.filter2D(mask, -1, _line_kernel(r, dirs[1]))
            resp = np.minimum(a, b)
            c = _centres(resp, r, ARM_THRESHOLD)
            if best is None or len(c) > len(best[1]):
                best = (shape, c)
        if best is not None and len(best[1]) >= MIN_MARKERS:
            series.append({"hue": hue, "shape": best[0], "arm": r, "size": size, "centres": best[1]})
    return series
