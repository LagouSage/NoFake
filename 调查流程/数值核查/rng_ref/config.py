"""Paths and tunables shared across the package."""

from __future__ import annotations

import os
from pathlib import Path


def index_dir() -> Path:
    """Where the stream index lives. Outside the project tree by default (the main index is about 12 GB)."""
    env = os.environ.get("RNGDETECT_INDEX")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "rngdetect" / "index"


# Raw stream length kept per (generator, family, alignment, seed).
RAW_LENGTH = 16_000
# Number of leading positions of each stream that are fingerprinted for stage A lookup.
FINGERPRINT_LENGTH = 16_000
# Quantisation step for the two affine invariants of a 4-point window.
BUCKET = 2e-3
# A window whose denominator span is smaller than this fraction of the sequence IQR is skipped.
MIN_SPAN_FRACTION = 0.1
# Reading limits for big tables. A tall sheet gives one short "row" sequence per table row, and a
# 100,000-row sheet once grew a screening worker past 16 GB. A table generated row by row matches
# the stream from its first rows, so only the first ROW_SEQS_PER_FILE row sequences of a file are kept.
SHEET_MAX_ROWS = 100_000
ROW_SEQS_PER_FILE = 2_000
# Minimum sequence length considered at all.
MIN_POINTS = 8
# Minimum number of agreeing fingerprint windows before a candidate is verified.
MIN_SUPPORT = 3
# Seeds every pass covers without --deep: the order-free, coarse, trend (CPU) and paired scans are
# limited to these unless --deep (or, for trend, --gpu) is given.
SHORTLIST_SEEDS = [0, 1, 2, 3, 4, 5, 7, 10, 11, 12, 13, 42, 100, 123, 1234, 12345, 2020, 2021,
                   2022, 2023, 2024, 2025, 2026, 31415, 666, 777, 999, 1000, 9999, 4242,
                   5489,        # MT19937 default: MATLAB rng(0)/rng('default')/fresh session
                   123456789]   # Stata's launch seed (fresh session, no set seed)

# Native generators per file type: a data file saved by a program was most likely made with that
# program's own generator. `screen` runs an extra pass per file over only these streams, at every
# seed (order-free matching: every offset with --gpu or --deep, the first 4,000 draws otherwise), so
# the search is smaller and the bar lower. The pass is a second family of tests, so it pays one
# extra bit of margin (NATIVE_EXTRA_BITS). Every file is still screened against every generator. An
# ordered hit here ends the search for that sequence; an order-free hit does not. Prefixes match stream-type names (rngdetect.generators.STREAM_SPECS); a file type whose
# native generators are not in the loaded index (e.g. VBA under the main index) gets no extra pass.
NATIVE_GENERATORS = {
    ".dta": ("stata_",),
    ".sav": ("spss_", "numpy_legacy:uniform"), ".zsav": ("spss_", "numpy_legacy:uniform"),   # SPSS MT uniform
    ".por": ("spss_", "numpy_legacy:uniform"),                                              # = NumPy legacy uniform
    ".rds": ("r_mt",), ".rdata": ("r_mt",), ".rda": ("r_mt",),
    ".mat": ("matlab", "numpy_legacy:uniform"),                     # MATLAB rand = NumPy legacy uniform
    ".xls": ("atp_",), ".xlsx": ("atp_",), ".xlsm": ("atp_",), ".xlsb": ("atp_",),   # VBA: OPT_IN_GENERATORS
}
# Generators left out of default index builds and of the file-type pass; indexed only on request
# (`build-index --generators vba_`). VBA Rnd (Dan, 2026-11-17): 0 hits in 19,556 spreadsheet articles
# (15.3 M sequences, all VBA streams incl. the unseeded session) where the main index found 88 papers
# in the same 110k-article set; not worth screening by default.
OPT_IN_GENERATORS = ("vba_",)
NATIVE_EXTRA_BITS = 1.0

# Images above this are not decoded. The raster reader's working arrays take 30-40 bytes per pixel,
# so a 100-megapixel scan cost a worker 3-4 GB. 50 MP covers a US-letter page scanned at 700 dpi.
MAX_IMAGE_PIXELS = 50_000_000
