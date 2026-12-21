"""Excel's Analysis ToolPak: Data > Data Analysis > Random Number Generation with a Random Seed.

Read from the disassembly of the add-in shipped with Excel for Mac 16.116
(ATP.framework/ATP.xll). The tool calls the C library: srand(floor(seed)) once, then one
rand() per cell,
    u = rand() / RAND_MAX
    Uniform(a, b)    a + (b - a) * u
    Normal(m, s)     m + s * z(u)
z(u) is not NORM.S.INV. It is a bisection on [-1e7/2^19, 1e7/2^19] (at most 99 halvings)
against the Abramowitz & Stegun 26.2.17 polynomial normal CDF, returning the first midpoint
whose CDF is within 3e-7 of u; u within 3e-7 of 1 is replaced by 0.999999697. So z is only
good to about 1e-6, and every z is a dyadic fraction of the bracket.

rand() is the platform's, so the same seed gives different numbers on each:
  atp_win  Microsoft CRT: x <- 214013 x + 2531011 mod 2^32, rand = (x >> 16) & 0x7FFF,
           RAND_MAX = 32767. Every uniform is k/32767; a normal takes one of 32768 values.
  atp_mac  Apple libc: x <- 16807 x mod (2^31 - 1) (state 0 becomes 123459876),
           RAND_MAX = 2^31 - 1.

What is and is not checked: the Mac algorithm is the disassembly, and Apple's rand() here
was compared with the C library itself. The Windows variant assumes the Windows add-in is
the same source over Microsoft's rand(); nothing here has been compared with numbers
produced by Excel on either platform. The Windows dialog is reported to take seeds
1..32767, so larger seeds are not indexed for atp_win. A blank seed box (unseeded run) and
the fill order across several variables were not traced. The other distributions of the
dialog (Bernoulli, binomial, Poisson, patterned, discrete) are not covered.
"""

from __future__ import annotations

import numpy as np

MODES = ("atp_win", "atp_mac")
MAX_SEED = {"atp_win": 32767, "atp_mac": 2**31 - 2}
RAND_MAX = {"atp_win": 32767, "atp_mac": 2**31 - 1}

BRACKET = 19.073486328125      # 1e7 / 2^19
TOL = 3e-7
P_CLAMP = 0.999999697          # the constant the binary substitutes when 1 - u < TOL


def _rand_many(mode: str, seeds: list[int], length: int) -> np.ndarray:
    """[n_seeds, length] raw rand() integers after srand(seed)."""
    out = np.empty((len(seeds), length), dtype=np.int64)
    if mode == "atp_win":
        x = np.array(seeds, dtype=np.uint64) & np.uint64(0xFFFFFFFF)
        for k in range(length):
            x = (x * np.uint64(214013) + np.uint64(2531011)) & np.uint64(0xFFFFFFFF)
            out[:, k] = (x >> np.uint64(16)) & np.uint64(0x7FFF)
        return out
    if mode == "atp_mac":
        x = np.array(seeds, dtype=np.int64)
        x[x == 0] = 123459876
        for k in range(length):
            x = (x * 16807) % 0x7FFFFFFF      # < 2^46, exact in int64
            out[:, k] = x
        return out
    raise ValueError(mode)


def _cdf(z: np.ndarray) -> np.ndarray:
    """Abramowitz & Stegun 26.2.17, with the add-in's constants."""
    t = 1.0 / (1.0 + 0.2316419 * np.abs(z))
    poly = (0.31938153 * t - 0.356563782 * t * t + 1.781477937 * t**3
            - 1.821255978 * t**4 + 1.330274429 * t**5)
    c = 1.0 + -0.39894228040143287 * np.exp(-0.5 * z * z) * poly
    return np.where(z < 0, 1.0 - c, c)


def norminv(u: np.ndarray) -> np.ndarray:
    """The add-in's inverse normal. NaN where 99 halvings do not converge (the tool then
    reports an error instead of a value)."""
    p = np.asarray(u, dtype=np.float64).ravel().copy()
    p[1.0 - p < TOL] = P_CLAMP
    z = np.full(p.shape, np.nan)
    lo = np.full(p.shape, -BRACKET)
    hi = np.full(p.shape, BRACKET)
    live = np.arange(len(p))
    for _ in range(99):
        if not len(live):
            break
        mid = lo[live] + (hi[live] - lo[live]) * 0.5
        c = _cdf(mid)
        done = np.abs(c - p[live]) < TOL
        z[live[done]] = mid[done]
        below = c < p[live]
        lo[live] = np.where(below, mid, lo[live])
        hi[live] = np.where(below, hi[live], mid)
        live = live[~done]
    return z.reshape(np.shape(u))


def generate_many(mode: str, family: str, seeds: list[int], length: int) -> np.ndarray:
    r = _rand_many(mode, [int(s) for s in seeds], length)
    if family == "uniform":
        return r / RAND_MAX[mode]
    if family == "bisect":
        if mode == "atp_win":                 # only 32768 possible inputs: tabulate once
            return norminv(np.arange(32768) / 32767.0)[r]
        return norminv(r / RAND_MAX[mode])
    raise ValueError(family)


def generate(mode: str, family: str, seed: int, length: int) -> np.ndarray:
    return generate_many(mode, family, [seed], length)[0]
