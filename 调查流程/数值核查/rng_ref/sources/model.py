"""The one contract every input adapter honours and every matcher consumes."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

import numpy as np


@dataclass
class Provenance:
    source_kind: str            # 'pdf_vector' | 'pdf_image' | 'svg' | 'raster' | 'tabular'
    file: str
    locator: str                # 'page 6' | 'sheet Top1' | 'image 3' | ''
    family: str                 # marker family id or column/row label
    axis: str                   # 'x' | 'y' | 'column' | 'row'
    scope: str = "family"       # 'family' | 'cluster <k>'
    bbox: tuple[float, float, float, float] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Affine:
    """value = a + b * coordinate. Only used to report hits in data units."""
    a: float
    b: float

    def __call__(self, coord: np.ndarray | float) -> np.ndarray | float:
        return self.a + self.b * coord


@dataclass
class Sequence:
    values: np.ndarray                  # float64, in source order
    ordered: bool                       # True when source order is believed to be data order
    provenance: Provenance
    precision: float                    # absolute rounding scale of `values` (pt, px, or 0.5*10^-decimals)
    role_hint: str = "unknown"          # 'data' | 'jitter' | 'unknown'
    calibration: Affine | None = None
    covariate: np.ndarray | None = None  # paired values in the same order (the other axis), for trend matching
    covariate_label: str = ""           # e.g. 'x' when values are y

    def __len__(self) -> int:
        return int(self.values.shape[0])

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values, dtype=np.float64)
