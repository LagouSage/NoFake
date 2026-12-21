"""Helpers shared by the figure adapters: marker families, axis roles, cluster splits."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import config
from .model import Affine, Provenance, Sequence

MAX_CLUSTERS = 16          # a jitter/categorical axis has at most this many groups
MAX_CATEGORICAL_DISTINCT = 16


@dataclass
class Marker:
    x: float
    y: float
    order: int                     # drawing order index
    group: tuple = ()              # colour/style sub-group within the family


@dataclass
class Family:
    signature: tuple
    markers: list[Marker] = field(default_factory=list)
    panel: tuple[float, float, float, float] | None = None    # plot-area rectangle when known
    extra: dict = field(default_factory=dict)                   # adapter-specific facts, copied to provenance

    @property
    def xs(self) -> np.ndarray:
        return np.array([m.x for m in self.markers], dtype=np.float64)

    @property
    def ys(self) -> np.ndarray:
        return np.array([m.y for m in self.markers], dtype=np.float64)

    def colour_groups(self) -> list[np.ndarray]:
        """Index arrays of markers sharing a colour/style, ordered by first appearance."""
        seen: dict[tuple, list[int]] = {}
        for i, m in enumerate(self.markers):
            seen.setdefault(m.group, []).append(i)
        return [np.array(v) for v in seen.values()]

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        xs, ys = self.xs, self.ys
        return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def gap_clusters(v: np.ndarray, rel_gap: float = 0.12) -> list[np.ndarray]:
    """Split 1-D values at gaps larger than rel_gap * range. Returns index arrays (source order)."""
    if len(v) == 0:
        return []
    rng = np.ptp(v)
    if rng <= 0:
        return [np.arange(len(v))]
    order = np.argsort(v, kind="stable")
    sv = v[order]
    cuts = np.nonzero(np.diff(sv) > rel_gap * rng)[0] + 1
    parts = np.split(order, cuts)
    return [np.sort(p) for p in parts]


def structured_clusters(v: np.ndarray) -> list[np.ndarray] | None:
    """Groups separated by clear empty bands, of balanced size and width: a jittered category axis.

    Returns index arrays (source order) or None. A data axis has no interior empty bands except
    around sparse outliers, which fail the balance tests.
    """
    n = len(v)
    rng = np.ptp(v)
    if n < 2 * config.MIN_POINTS or rng <= 0:
        return None
    order = np.argsort(v, kind="stable")
    sv = v[order]
    gaps = np.diff(sv)
    pos = gaps[gaps > 0]
    if len(pos) == 0:
        return None
    thr = max(20.0 * float(np.median(pos)), 0.02 * rng)
    cuts = np.nonzero(gaps > thr)[0] + 1
    k = len(cuts) + 1
    if not (2 <= k <= MAX_CLUSTERS):
        return None
    parts = np.split(order, cuts)
    sizes = np.array([len(p) for p in parts])
    if sizes.min() < max(3, 0.03 * n):
        return None
    widths = np.array([np.ptp(v[p]) for p in parts])
    if widths.min() <= 0 or widths.max() / widths.min() > 4:
        return None
    centres = np.sort([v[p].mean() for p in parts])
    if widths.max() >= 0.9 * np.diff(centres).min():
        return None
    return [np.sort(p) for p in parts]


def axis_roles(xs: np.ndarray, ys: np.ndarray, cal_x: bool | None = None,
               cal_y: bool | None = None) -> tuple[str, str, list[np.ndarray]]:
    """Classify the two axes of a marker family.

    Returns (role_x, role_y, clusters) where roles are 'data' | 'jitter' | 'categorical' |
    'unknown', and clusters are index arrays of the groups along the categorical/jitter axis
    (one array with all points when no such structure exists).

    When exactly one axis carries numeric tick labels (cal_*), the other axis is the
    categorical one: its values are either constant per group or jitter. Geometry alone cannot
    tell a jitter axis from a row of panels, so this signal takes precedence when available.
    """
    n = len(xs)
    all_idx = [np.arange(n)]
    if n < config.MIN_POINTS:
        return "unknown", "unknown", all_idx
    if cal_x is not None and cal_y is not None and cal_x != cal_y:
        cat_vals = ys if cal_x else xs
        distinct = len(np.unique(np.round(cat_vals, 1)))
        groups = gap_clusters(cat_vals, 0.02 if distinct <= MAX_CATEGORICAL_DISTINCT else 0.05)
        role = "categorical" if distinct <= MAX_CATEGORICAL_DISTINCT and n >= 2 * distinct else "jitter"
        return ("data", role, groups) if cal_x else (role, "data", groups)

    def describe(v: np.ndarray) -> tuple[str, list[np.ndarray]]:
        distinct = len(np.unique(np.round(v, 1)))
        if distinct <= MAX_CATEGORICAL_DISTINCT and n >= 2 * distinct:
            return "categorical", gap_clusters(v, 0.02)
        cl = structured_clusters(v)
        if cl is not None:
            return "jitter", cl
        return "data", all_idx

    rx, cx = describe(xs)
    ry, cy = describe(ys)
    if rx in ("categorical", "jitter") and ry == "data":
        return rx, "data", cx
    if ry in ("categorical", "jitter") and rx == "data":
        return "data", ry, cy
    if rx == "data" and ry == "data":
        return "unknown", "unknown", all_idx
    # both structured (grid-like) or degenerate
    return rx, ry, all_idx


STRIP_MAX_FRAC = 0.25      # a jitter strip spans under this share of its panel along the jitter axis ...
STRIP_RATIO = 2.5          # ... and the other (data) axis spans at least this many times that share


def strip_jitter(v: np.ndarray, w: np.ndarray, panel: tuple | None, axis: str) -> bool:
    """True when points look like one jittered strip of a strip/violin/box/dot plot along `axis`.

    The values of a category in such plots are drawn as a narrow band: category position plus a
    small random offset (ggplot2 geom_jitter, seaborn stripplot, matplotlib scatter with added
    noise), each category often its own marker family or colour, so `structured_clusters` (which
    needs several groups inside one family) cannot see it. Plot ranges are fitted to the data, so
    measured values almost never fill less than a quarter of their panel along one axis while
    spreading widely along the other. Matches on such an axis are the plotting software's jitter,
    not data (tier 3); the other axis is kept as data.
    """
    if panel is None or len(v) < config.MIN_POINTS:
        return False
    x0, y0, x1, y1 = panel
    pa, pb = (x1 - x0, y1 - y0) if axis == "x" else (y1 - y0, x1 - x0)
    if pa <= 0 or pb <= 0:
        return False
    fa, fb = float(np.ptp(v)) / pa, float(np.ptp(w)) / pb
    return 0 < fa < STRIP_MAX_FRAC and fb >= STRIP_RATIO * fa


def sequences_from_family(fam: Family, kind: str, file: str, locator: str, name: str,
                          precision: float, ordered: bool,
                          calib_x: Affine | None = None, calib_y: Affine | None = None,
                          numeric_x: bool | None = None, numeric_y: bool | None = None) -> list[Sequence]:
    """numeric_* says whether an axis carries numeric tick labels (None = unknown, e.g. SVG/raster)."""
    xs, ys = fam.xs, fam.ys
    if numeric_x is None and numeric_y is None and (calib_x is not None or calib_y is not None):
        numeric_x, numeric_y = calib_x is not None, calib_y is not None
    rx, ry, clusters = axis_roles(xs, ys, numeric_x, numeric_y)
    colour = fam.colour_groups()
    if len(colour) > 1:                      # separate plot calls (categories/panels): use them as clusters
        clusters = colour
    bbox = fam.bbox
    out: list[Sequence] = []

    def mk(values, axis, role, scope, calib, extra=None, cov=None, cov_label="", other_vals=None, strip=False):
        ex = {**fam.extra, **(extra or {})}
        if other_vals is not None:
            # the same markers' positions on the other axis, in the same order: the post-match
            # jitter test (rngdetect/match/jitter.py) compares a matched block with them
            ex["other_axis"] = [float(v) for v in other_vals]
        if strip or (role != "jitter" and other_vals is not None and strip_jitter(values, other_vals, fam.panel, axis)):
            role = "jitter"
            ex["artefact"] = "plot jitter: a narrow strip along this axis, spread along the other"
        prov = Provenance(kind, file, locator, name, axis, scope, bbox, ex)
        return Sequence(values, ordered, prov, precision, role, calib, cov, cov_label)

    for axis, vals, role, calib, other, other_role in (("x", xs, rx, calib_x, ys, ry), ("y", ys, ry, calib_y, xs, rx)):
        if role == "categorical":
            continue
        hint = {"data": "data", "jitter": "jitter"}.get(role, "unknown")
        # the other axis is a trend covariate only when it is itself a continuous variable
        cov_ok = other_role in ("data", "unknown")
        olabel = "y" if axis == "x" else "x"
        # A family that is one jittered strip along this axis is jitter in every sub-group too:
        # re-testing a cluster on its own made it data again (2026-11-18 audit: 15 of 150 plot-jitter
        # screen artefacts).
        strip = hint != "jitter" and strip_jitter(vals, other, fam.panel, axis)
        out.append(mk(vals, axis, hint, "family", calib, {"n_markers": len(fam.markers)},
                      other if cov_ok else None, olabel if cov_ok else "", other_vals=other, strip=strip))
        if hint != "jitter" and not strip and len(clusters) > 1:
            for k, idx in enumerate(clusters):
                if len(idx) >= config.MIN_POINTS:
                    out.append(mk(vals[idx], axis, hint, f"cluster {k}", calib,
                                  {"n_markers": int(len(idx)), "member_indices": idx.tolist()},
                                  other[idx] if cov_ok else None, olabel if cov_ok else "", other_vals=other[idx]))
    return out
