"""VBA's Rnd (Excel/Access/Word macros, VB6, VBScript) and how a macro seeds it.

Rnd is a 24-bit linear congruential generator (Microsoft KB 231847):
    x <- (1140671485 x + 12820163) mod 2^24,   Rnd = x / 2^24   (a Single)
and a fresh session starts at x = 327680, so the first Rnd of every unseeded Excel session
is 0.7055475 (then 0.533424, 0.5795186, ...).

Seeding, reverse-engineered and checked bit for bit against Wine's VBScript runtime (a
reimplementation tested against Windows) for seeds 0, 1, 2, 42, 1234, 12345, 123456789,
2.5 and -7 (tests/test_vba.py):
  Rnd(v), v < 0   x <- (b + (b >> 24)) mod 2^24 with b the IEEE-754 Single bits of v, then
                  one step; Rnd(-1) = 0.224007.
  Randomize v     h = the high 32 bits of the Double v; x keeps its low byte and takes
                  ((h & 0xFFFF) ^ (h >> 16)) as its upper 16 bits. Not a reset: the result
                  depends on the state before, which is why `Rnd -1: Randomize s` is the
                  documented idiom for a repeatable sequence.

Streams (the `mode` of each generator name):
  vba_randomize        Rnd -1 : Randomize s : Rnd, Rnd, ...      (the repeatable idiom)
  vba_randomize_fresh  Randomize s as the first call of a session (repeatable only per session)
  vba_rnd_neg          Rnd(-s) once, then Rnd, Rnd, ...           (Rnd(-s) is the first draw)
  vba_fresh            no seeding at all: a fresh session. One stream, indexed once (seed 0).
Each in two families: uniform (Rnd, a + (b-a)*Rnd, Int(...) of it) and normal as
NORM.S.INV(Rnd) / WorksheetFunction.Norm_S_Inv(Rnd) (variant 'invnormal'), one Rnd per draw.

Excel's worksheet RAND()/RANDARRAY() cannot be seeded and are out of scope; the Analysis
ToolPak's seeded generator is a different one (the C library's rand()), see atp.py.
"""

from __future__ import annotations

import struct

import numpy as np

A, C, MOD = 1140671485, 12820163, 1 << 24
FRESH_STATE = 327680
MODES = ("vba_randomize", "vba_randomize_fresh", "vba_rnd_neg", "vba_fresh")


def _step(x):
    return (x * A + C) % MOD


def rnd_negative_state(v: float) -> int:
    """State after Rnd(v) for v < 0 (that call returns state / 2^24)."""
    b = struct.unpack("<I", struct.pack("<f", np.float32(v)))[0]
    return _step((b + (b >> 24)) & 0xFFFFFF)


def randomize(state: int, v: float) -> int:
    """State after `Randomize v` from `state`."""
    h = struct.unpack("<Q", struct.pack("<d", float(v)))[0] >> 32
    return (state & 0xFF) | ((((h & 0xFFFF) ^ (h >> 16)) & 0xFFFF) << 8)


def start_state(mode: str, seed: int) -> tuple[int, bool]:
    """(state, first_draw_is_state): the state the stream starts from, and whether that
    state is itself the first value (Rnd(-s) returns the value it seeds)."""
    if mode == "vba_randomize":
        return randomize(rnd_negative_state(-1.0), seed), False
    if mode == "vba_randomize_fresh":
        return randomize(FRESH_STATE, seed), False
    if mode == "vba_rnd_neg":
        if seed <= 0:
            raise ValueError("Rnd(-s) needs s > 0: Rnd(0) repeats the last value, it does not seed")
        return rnd_negative_state(-float(seed)), True
    if mode == "vba_fresh":
        return FRESH_STATE, False
    raise ValueError(mode)


def _uniform_many(mode: str, seeds: list[int], length: int) -> np.ndarray:
    x = np.empty(len(seeds), dtype=np.int64)
    out = np.empty((len(seeds), length), dtype=np.float64)
    first = np.zeros(len(seeds), dtype=bool)
    for i, s in enumerate(seeds):
        x[i], first[i] = start_state(mode, int(s))
    # Rows whose seeded state is the first draw emit it, then step; the others step first.
    out[first, 0] = x[first] / MOD
    x[~first] = _step(x[~first])
    out[~first, 0] = x[~first] / MOD
    for k in range(1, length):
        x = _step(x)
        out[:, k] = x / MOD
    return out


def generate_many(mode: str, family: str, seeds: list[int], length: int) -> np.ndarray:
    u = _uniform_many(mode, seeds, length)
    if family == "uniform":
        return u
    if family == "invnormal":
        from scipy.special import ndtri
        # Rnd = 0 recurs once per 2^24 draws; Excel's NORM.S.INV(0) is #NUM!, which stops the
        # macro, so no value exists there. NaN keeps every window over it out of the index.
        with np.errstate(divide="ignore"):
            z = ndtri(u)
        z[u == 0] = np.nan
        return z
    raise ValueError(family)


def generate(mode: str, family: str, seed: int, length: int) -> np.ndarray:
    return generate_many(mode, family, [seed], length)[0]


def index_seeds(mode: str, seeds: list[int]) -> list[int]:
    """Seeds worth indexing: one for the unseeded stream, and for the Randomize modes the
    first seed of each distinct starting state (Randomize hashes a Double into 16 bits, so
    different seeds can collide)."""
    if mode == "vba_fresh":
        return [0]
    if mode == "vba_rnd_neg":
        seeds = [s for s in seeds if s > 0]
    seen: set[tuple[int, bool]] = set()
    out = []
    for s in seeds:
        st = start_state(mode, int(s))
        if st not in seen:
            seen.add(st)
            out.append(s)
    return out
