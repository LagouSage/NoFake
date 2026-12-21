"""Stata's generators: mt64 (Stata 14+, default) and kiss32 (Stata 13 and earlier).

Both are reimplemented bit-exactly from Stata's own documentation and checked against the
reference values printed in the manuals ([R] set seed, [FN] Random-number functions):

mt64   `set seed s` is the reference MT19937-64 init_genrand64(s); runiform() is the top
       53 bits of each 64-bit output with the lowest of them set, times 2^-53 (always an odd
       multiple of 2^-53, so never 0; found from a Stata 19 export, 2026-12-14: the manual's
       printed values do not show the last bit). Stata 14+ manual: seed 123456789 (the
       launch seed) -> 0.348871704556195, 0.266885709753138; seed 472195 ->
       0.713028143573182, 0.920524469911484; seed 12345 -> .3576297 .4004426 .6893833.
kiss32 Marsaglia's KISS: x <- 69069x + 1234567, y xorshift (13, 17, 5), two 16-bit
       multiply-with-carry words z (65184) and w (63663); R = x + y + z + 2^16 w mod 2^32,
       runiform() = R / 2^32 with zeros skipped. `set seed s` sets x0 = s, restarts y, z, w
       at their defaults and discards the first 100 outputs, except for s = 123456789 (the
       launch state), which discards none. Stata 13 manual: launch -> 0.136984078446403146,
       0.643220667960122228; seed 472195 -> 0.247166610788553953, 0.593119932804256678.

Families
  uniform    runiform(), runiform(a,b), and floor() of them (affine images). runiformint(a,b)
             is a floor() image only when b-a+1 is a power of two: on mt64 it takes the top
             k = ceil(log2(b-a+1)) bits of each 64-bit output and skips outputs out of range
             (`mt64_runiformint`, `runiformint_from_raw`). The screen does not search it as a
             family of its own yet. kiss32 runiformint() uses 6-8 outputs per call and is not
             reimplemented.
  invnormal  invnormal(runiform()) - the classic Stata idiom for normal draws, and the only
             way before rnormal() existed (Stata 10.1); one uniform per draw.
  normal     rnormal(): Marsaglia-MacLaren-Bray rectangle-wedge-tail with a Walker alias
             table (Knuth's Algorithm M with 31 cells of width 1/8). Undocumented; the mt64
             version was worked out from a Stata/MP 19.0 export (2026-12-14) and is generated
             natively (`mt64_rnormal`): equal to Stata within 5e-14 on all 35 million
             exported draws (4 in 10 bit for bit; the table constants are recomputed, not
             Stata's own). Three 64-bit outputs per draw 95% of the time, two more per
             rejection. Under kiss32 (four outputs per draw) it is not reimplemented: those
             streams come from scripts/stata_export.do (the zip for a Stata user is built by
             scripts/make_stata_package.py) and the spec is skipped at index-build time
             without the export. The export writes rnormal_<rng>_part<p>.dta; the first load
             caches them as rnormal_<rng>.bin. `rngdetect stata-check` reads the export's
             checks against this module.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# Stata sets the seed to 123456789 at every launch ([R] set seed; confirmed by StataCorp on
# Statalist), unchanged across versions and kept when Stata 14 moved to mt64. A fresh session's
# stream therefore equals `set seed 123456789` only up to the first draw: once numbers have been
# generated the state has moved on. User seeds must lie in 0 .. 2^31-1.
LAUNCH_SEED = 123456789
_U64 = np.uint64
_NN, _MM = 312, 156
_MATRIX_A = _U64(0xB5026F5AA96619E9)
_UM, _LM = _U64(0xFFFFFFFF80000000), _U64(0x7FFFFFFF)


# ---------------------------------------------------------------- mt64 (vectorised over seeds)
def _mt64_init(seeds: np.ndarray) -> np.ndarray:
    mt = np.empty((len(seeds), _NN), dtype=_U64)
    mt[:, 0] = seeds.astype(_U64)
    mul = _U64(6364136223846793005)
    with np.errstate(over="ignore"):
        for i in range(1, _NN):
            p = mt[:, i - 1]
            mt[:, i] = mul * (p ^ (p >> _U64(62))) + _U64(i)
    return mt


def _mag(y: np.ndarray) -> np.ndarray:
    return np.where((y & _U64(1)).astype(bool), _MATRIX_A, _U64(0))


def _mt64_twist(mt: np.ndarray) -> None:
    n, m = _NN, _MM
    y = (mt[:, :n - m] & _UM) | (mt[:, 1:n - m + 1] & _LM)
    mt[:, :n - m] = mt[:, m:] ^ (y >> _U64(1)) ^ _mag(y)
    y = (mt[:, n - m:n - 1] & _UM) | (mt[:, n - m + 1:n] & _LM)
    mt[:, n - m:n - 1] = mt[:, :m - 1] ^ (y >> _U64(1)) ^ _mag(y)
    y = (mt[:, n - 1] & _UM) | (mt[:, 0] & _LM)
    mt[:, n - 1] = mt[:, m - 1] ^ (y >> _U64(1)) ^ _mag(y)


def _temper(x: np.ndarray) -> np.ndarray:
    x = x ^ ((x >> _U64(29)) & _U64(0x5555555555555555))
    x = x ^ ((x << _U64(17)) & _U64(0x71D67FFFEDA60000))
    x = x ^ ((x << _U64(37)) & _U64(0xFFF7EEE000000000))
    return x ^ (x >> _U64(43))


def mt64_raw(seeds, length: int) -> np.ndarray:
    """The 64-bit outputs after `set seed s`, one row per seed."""
    seeds = np.asarray(seeds, dtype=np.int64)
    mt = _mt64_init(seeds)
    out = np.empty((len(seeds), length), dtype=_U64)
    for k in range(0, length, _NN):
        _mt64_twist(mt)
        take = min(_NN, length - k)
        out[:, k:k + take] = _temper(mt[:, :take])
    return out


def _mt64_u(raw: np.ndarray) -> np.ndarray:
    return ((raw >> _U64(11)) | _U64(1)).astype(np.float64) * 2.0 ** -53


def mt64_uniform(seeds, length: int) -> np.ndarray:
    return _mt64_u(mt64_raw(seeds, length))


# ---------------------------------------------------------------- runiformint() on mt64
def runiformint_from_raw(raw: np.ndarray, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
    """runiformint(a, b) from one row of 64-bit mt64 outputs: a + the top k bits of each output,
    k = ceil(log2(b - a + 1)), skipping outputs whose top bits are >= b - a + 1 (rejection).
    Worked out from the Stata 19 export (2026-12-19; equal on all 15 exported series). It is not
    a + floor((b-a+1)*runiform()) unless b - a + 1 is a power of two. Returns (values, index of the
    raw output each value used), so a draw that starts anywhere in a session can be followed."""
    n = int(b) - int(a) + 1
    if n < 1:
        raise ValueError("runiformint needs b >= a")
    k = max(int(n - 1).bit_length(), 0)
    top = (np.asarray(raw, dtype=_U64) >> _U64(64 - k)) if k else np.zeros(len(raw), dtype=_U64)
    used = np.flatnonzero(top < _U64(n))
    return int(a) + top[used].astype(np.int64), used


def mt64_runiformint(seeds, a: int, b: int, length: int) -> np.ndarray:
    """`set seed s` then runiformint(a, b), `length` values per seed (one row per seed)."""
    seeds = list(np.atleast_1d(seeds))
    n = int(b) - int(a) + 1
    out = np.empty((len(seeds), length), dtype=np.int64)
    for i, s in enumerate(seeds):
        words = int(length * 2 ** max(int(n - 1).bit_length(), 0) / n) + 64     # expected outputs, with room
        while True:
            v, _ = runiformint_from_raw(mt64_raw([s], words)[0], a, b)
            if len(v) >= length:
                out[i] = v[:length]
                break
            words = int(words * 1.2) + 64
    return out


# ---------------------------------------------------------------- rnormal() on mt64
_H, _TAIL = 0.125, 3.875            # cell width; the tail starts after 31 cells
_WEDGE, _TAIL_CODE = 100, 200       # outcome codes above the 31 rectangle cells


def _rnormal_tables():
    """The 64-bucket alias table. A bucket's first outcome (probability t) is a rectangle cell, a
    wedge (100 + cell) or the tail (200); its second is always a rectangle cell. t is 64 x the
    probability of a small region (rectangles 15-30, the wedges, the tail); buckets 1-14 share
    rectangles 0-14 by mass balance. The second outcomes of buckets 16-63 are Stata's own choice,
    read off the export."""
    from math import erfc, exp, expm1, pi, sqrt
    phi2 = lambda x: 2 * exp(-x * x / 2) / sqrt(2 * pi)          # half-normal density
    sf2 = lambda x: erfc(x / sqrt(2))                             # P(|z| > x)
    rect = [_H * phi2((i + 1) * _H) for i in range(31)]
    wedge = [sf2(i * _H) - sf2((i + 1) * _H) - rect[i] for i in range(31)]
    a, b, t = np.zeros(64, np.int64), np.zeros(64, np.int64), np.ones(64)
    a[15] = b[15] = 14
    for k in range(1, 15):
        a[k], b[k] = k - 1, k
    for k in range(16, 32):
        a[k], t[k] = k - 1, 64 * rect[k - 1]
    for k in range(32, 63):
        a[k], t[k] = _WEDGE + k - 32, 64 * wedge[k - 32]
    a[63], t[63] = _TAIL_CODE, 64 * sf2(_TAIL)
    b[16:] = [1, 1, 1, 2, 2, 3, 3, 5, 5, 7, 8, 8, 9, 10, 11, 12, 0, 1, 2, 3, 0, 1, 4, 2, 5, 3, 0, 1, 4, 6, 2, 5,
              3, 7, 0, 1, 4, 6, 2, 8, 5, 3, 7, 9, 0, 1, 4, 6]
    share = np.zeros(31)
    for k in range(16, 64):
        share[b[k]] += 1 - t[k]
    share[0] += 1
    share[14] += 1
    for k in range(1, 15):
        t[k] = 64 * rect[k - 1] - share[k - 1]
        share[k] += 1 - t[k]
    # wedge acceptance: max - min <= e[c] * expm1((S^2 - x^2) / 2), S the cell's upper edge
    e = np.array([1 / ((c + 1) * _H * _H) if c < 8 else 1 / expm1((((c + 1) * _H) ** 2 - (c * _H) ** 2) / 2)
                  for c in range(31)])
    return a, b, t, e


_TABLES = None


def rnormal_from_raw(raw: np.ndarray, n: int, start: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """n rnormal() draws for each row of 64-bit outputs `raw`, the first draw starting at output
    `start`. Returns (draws, outputs used per row). Vectorised over rows; raises if a row runs out
    of outputs (give about 3.2 per draw)."""
    global _TABLES
    if _TABLES is None:
        _TABLES = _rnormal_tables()
    A, B, T, E = _TABLES
    rows = np.arange(len(raw))
    width = raw.shape[1]
    p = np.full(len(raw), start, dtype=np.int64)
    out = np.empty((len(raw), n))

    for k in range(n):
        if p.max() + 3 > width:
            raise ValueError("not enough 64-bit outputs for the requested rnormal() draws")
        neg = (raw[rows, p] >> _U64(63)).astype(bool)
        bk = (_mt64_u(raw[rows, p + 1]) * 64).astype(np.int64)
        u3 = _mt64_u(raw[rows, p + 2])
        p += 3
        t = T[bk]
        low = u3 < t
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.where(low, (A[bk] + u3 / t) * _H, (B[bk] + (u3 - t) / (1 - t)) * _H)
        todo = np.flatnonzero(low & (A[bk] >= _WEDGE))
        while len(todo):                                     # wedges and tail: pairs until accepted
            if p[todo].max() + 2 > width:
                raise ValueError("not enough 64-bit outputs for the requested rnormal() draws")
            a1 = _mt64_u(raw[todo, p[todo]])
            a2 = _mt64_u(raw[todo, p[todo] + 1])
            p[todo] += 2
            code = A[bk[todo]]
            tail = code == _TAIL_CODE
            c = np.where(tail, 0, code - _WEDGE)
            lo, hi = np.minimum(a1, a2), np.maximum(a1, a2)
            xw = (c + lo) * _H
            s = (c + 1) * _H
            ok_w = hi - lo <= E[c] * np.expm1((s * s - xw * xw) / 2)
            xt = np.sqrt(_TAIL * _TAIL - 2 * np.log(a2))
            ok_t = a1 * xt < _TAIL
            ok = np.where(tail, ok_t, ok_w)
            x[todo[ok]] = np.where(tail, xt, xw)[ok]
            todo = todo[~ok]
        out[:, k] = np.where(neg, -x, x)
    return out, p - start


def mt64_rnormal(seeds, length: int) -> np.ndarray:
    """rnormal() after `set seed s`, one row per seed."""
    seeds = np.asarray(seeds, dtype=np.int64)
    words = int(length * 3.2) + 600
    while True:
        try:
            return rnormal_from_raw(mt64_raw(seeds, words), length)[0]
        except ValueError:
            words = int(words * 1.1) + 600


# ---------------------------------------------------------------- kiss32 (vectorised over seeds)
def _kiss32_raw(seeds: np.ndarray, length: int) -> np.ndarray:
    M = _U64(0xFFFFFFFF)
    x = seeds.astype(_U64)
    y = np.full_like(x, 521288629)
    z = np.full_like(x, 362436069)
    w = np.full_like(x, 2262615)
    out = np.empty((len(seeds), length), dtype=_U64)
    for k in range(length):
        x = (_U64(69069) * x + _U64(1234567)) & M
        y = y ^ ((y << _U64(13)) & M)
        y = y ^ (y >> _U64(17))
        y = y ^ ((y << _U64(5)) & M)
        z = _U64(65184) * (z & _U64(0xFFFF)) + (z >> _U64(16))
        w = _U64(63663) * (w & _U64(0xFFFF)) + (w >> _U64(16))
        out[:, k] = (x + y + z + ((w << _U64(16)) & M)) & M
    return out


def kiss32_uniform(seeds, length: int) -> np.ndarray:
    seeds = np.asarray(seeds, dtype=np.int64)
    extra = 8                                         # room for skipped zeros (probability 2^-32 each)
    raw = _kiss32_raw(seeds, 100 + length + extra)
    out = np.empty((len(seeds), length), dtype=np.float64)
    for i, s in enumerate(seeds):
        r = raw[i, 0 if s == LAUNCH_SEED else 100:]
        r = r[r != 0][:length]
        out[i] = r.astype(np.float64) * 2.0 ** -32
    return out


# ---------------------------------------------------------------- rnormal export
def export_dir() -> Path:
    env = os.environ.get("RNGDETECT_STATA_EXPORT")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "rngdetect" / "stata_export"


def export_seeds() -> list[int]:
    """Seeds of the export: the main index's (those Stata accepts) then the decoy index's."""
    from .seeds import decoy_seeds, default_seeds
    main = [s for s in default_seeds() if s <= 2**31 - 1]
    taken = set(main)
    return main + [s for s in decoy_seeds(len(default_seeds())) if s not in taken]


def _read_seeds(d: Path) -> list[int]:
    return [int(s) for s in (d / "seeds.txt").read_text().split()]


def _bin_from_parts(d: Path, rng: str) -> Path | None:
    """Join rnormal_<rng>_part*.dta (variable z<k> = seed number k of seeds.txt) into
    rnormal_<rng>.bin, float64 little endian, seed after seed in seeds.txt order."""
    parts = sorted(d.glob(f"rnormal_{rng}_part*.dta"), key=lambda p: int(p.stem.rsplit("part", 1)[1]))
    if not parts or not (d / "seeds.txt").exists():
        return None
    import pandas as pd
    have = _read_seeds(d)
    cols: dict[int, np.ndarray] = {}
    for p in parts:
        df = pd.read_stata(p, convert_categoricals=False)
        for c in df.columns:
            if c.startswith("z") and c[1:].isdigit():
                cols[int(c[1:])] = df[c].to_numpy(np.float64)
    missing = [k for k in range(1, len(have) + 1) if k not in cols]
    if missing:
        raise RuntimeError(f"Stata export {d}: rnormal {rng} parts lack {len(missing)} of {len(have)} seeds")
    L = {len(v) for v in cols.values()}
    if len(L) != 1:
        raise RuntimeError(f"Stata export {d}: rnormal {rng} parts have unequal lengths {sorted(L)}")
    out = d / f"rnormal_{rng}.bin"
    np.stack([cols[k] for k in range(1, len(have) + 1)]).astype("<f8").tofile(out)
    return out


def _load_rnormal(rng: str, seeds: list[int], length: int) -> np.ndarray:
    d = export_dir()
    seeds_f, data_f = d / "seeds.txt", d / f"rnormal_{rng}.bin"
    if seeds_f.exists() and not data_f.exists():
        _bin_from_parts(d, rng)
    if not (seeds_f.exists() and data_f.exists()):
        raise RuntimeError(f"no Stata rnormal export in {d} (run scripts/stata_export.do in Stata)")
    have = _read_seeds(d)
    arr = np.fromfile(data_f, dtype="<f8")
    L = arr.size // len(have)
    if L * len(have) != arr.size or L < length:
        raise RuntimeError(f"Stata export has {L} draws per seed, {length} needed")
    arr = arr.reshape(len(have), L)[:, :length]
    row = {s: i for i, s in enumerate(have)}
    missing = [s for s in seeds if s not in row]
    if missing:
        raise RuntimeError(f"Stata export lacks {len(missing)} seeds (e.g. {missing[:5]})")
    return np.stack([arr[row[s]] for s in seeds])


# ---------------------------------------------------------------- stata-check
def _close(a: np.ndarray, b: np.ndarray) -> bool:
    """Equal up to the 17 significant digits the export prints (%24.16e)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return a.shape == b.shape and bool(np.all(np.abs(a - b) <= 2e-16 * np.maximum(1.0, np.abs(b))))


def _native(rng: str, seed: int, n: int) -> np.ndarray:
    return (mt64_uniform if rng == "mt64" else kiss32_uniform)([seed], n)[0]


def _offset(stream: np.ndarray, block: np.ndarray) -> int | None:
    for k in np.flatnonzero(np.abs(stream - block[0]) <= 2e-16):
        if k + len(block) <= len(stream) and _close(stream[k:k + len(block)], block):
            return int(k)
    return None


def check_export(d: Path | None = None, search: int = 200_000) -> list[str]:
    """Report on an export made by scripts/stata_export.do: the mt64/kiss32 reimplementations
    against Stata's runiform(), the rnormal parts against their text copies, and what each other
    function does to the uniform stream (offsets found by locating the runiform() draws that
    follow it). Raises RuntimeError if runiform() disagrees (then nothing else can be trusted)."""
    import pandas as pd
    d = Path(d or export_dir())
    out = [f"Stata export {d}"]
    log = d / "log.txt"
    if log.exists():
        for line in log.read_text(errors="replace").splitlines():
            if line.startswith(("stata_version=", "os=", "edition_real=")):
                out.append("  " + line.strip())

    ck = pd.read_csv(d / "checks.csv", dtype={"test": str, "rng": str}, float_precision="round_trip",
                     na_values=["."], skipinitialspace=True)      # Stata prints a missing value as "."
    groups = {k: g.sort_values("i")["value"].to_numpy(np.float64) for k, g in ck.groupby(["test", "rng", "seed"])}
    streams: dict[tuple[str, int], np.ndarray] = {}

    def native(rng: str, seed: int, n: int) -> np.ndarray:
        key = (rng, seed)
        if key not in streams or len(streams[key]) < n:
            streams[key] = _native(rng, seed, n)
        return streams[key][:n]

    # 1. runiform(): must match, or stop
    bad = []
    for rng in ("mt64", "kiss32"):
        ks = [k for k in groups if k[0] == "runiform" and k[1] == rng]
        # bit for bit: the export prints 17 significant digits, which round-trips a double
        miss = [k[2] for k in ks if not np.array_equal(groups[k], native(rng, int(k[2]), len(groups[k])))]
        bad += [f"{rng} runiform seed {s}" for s in miss]
        out.append(f"{rng} runiform(): {len(ks) - len(miss)} of {len(ks)} seeds match stata_{rng} bit for bit")
    # `version 13: set seed` then `version 13: generate` on separate lines: which generator a modern
    # Stata really uses there is an observation, not a test of the reimplementation
    ks = [k for k in groups if k[0] == "uniform" and k[1] == "v13"]
    for rng in ("mt64", "kiss32"):
        n = sum(_close(groups[k], native(rng, int(k[2]), len(groups[k]))) for k in ks)
        if ks:
            out.append(f"version 13 prefix, uniform(): {n} of {len(ks)} seeds are stata_{rng}")
    if bad:
        raise RuntimeError("runiform() differs from the reimplementation: " + "; ".join(bad[:10]))

    fs = d / "fresh_session.csv"
    if fs.exists():
        f = pd.read_csv(fs, float_precision="round_trip")
        rng = str(f["rng_current"].iloc[0])
        u = f.sort_values("i")["u"].to_numpy(np.float64)
        ok = rng in ("mt64", "kiss32") and _close(u, native(rng, LAUNCH_SEED, len(u)))
        out.append(f"fresh session ({rng}): {'equals' if ok else 'is NOT'} set seed {LAUNCH_SEED}")

    # 2. rnormal: parts against the text copy; version 13 against set rng kiss32; (m, s) form
    for rng in ("mt64", "kiss32"):
        ks = [k for k in groups if k[0] == "rnormal" and k[1] == rng]
        try:
            prev = os.environ.get("RNGDETECT_STATA_EXPORT")
            os.environ["RNGDETECT_STATA_EXPORT"] = str(d)
            try:
                have = set(_read_seeds(d))       # the text copies cover a few seeds more
                ks = [k for k in ks if int(k[2]) in have]
                full = {k: _load_rnormal(rng, [int(k[2])], len(groups[k]))[0] for k in ks}
            finally:
                if prev is None:
                    os.environ.pop("RNGDETECT_STATA_EXPORT")
                else:
                    os.environ["RNGDETECT_STATA_EXPORT"] = prev
            n_ok = sum(_close(groups[k], full[k]) for k in ks)
            out.append(f"rnormal {rng}: parts agree with checks.csv on {n_ok} of {len(ks)} seeds")
            if rng == "mt64":
                ex_seeds = _read_seeds(d)[:200]
                z = _load_rnormal(rng, ex_seeds, 2000)
                diff = float(np.abs(mt64_rnormal(ex_seeds, 2000) - z).max())
                out.append(f"rnormal mt64: native generator against the export, {len(ex_seeds)} seeds x 2000: "
                           f"largest difference {diff:.1e}")
        except RuntimeError as e:
            out.append(f"rnormal {rng}: parts not usable ({e})")
        aff = [k for k in groups if k[0] == "rnormal_120_15" and k[1] == rng]
        n_ok = sum(_close(groups[k], 120 + 15 * groups[("rnormal", rng, k[2])]) for k in aff
                   if ("rnormal", rng, k[2]) in groups)
        out.append(f"rnormal(120,15) {rng}: equals 120 + 15*rnormal() on {n_ok} of {len(aff)} seeds")
    v13 = [k for k in groups if k[0] == "rnormal" and k[1] == "v13"]
    n_ok = sum(_close(groups[k], groups[("rnormal", "kiss32", k[2])]) for k in v13 if ("rnormal", "kiss32", k[2]) in groups)
    out.append(f"version 13 rnormal(): equals set rng kiss32 rnormal() on {n_ok} of {len(v13)} seeds")

    # 3. uniforms consumed: where the runiform() draws after n calls sit in the stream
    #    ("default" is mt64: the export needs Stata 14 or later)
    for test in sorted({k[0] for k in groups if k[0].startswith("after_")}, key=lambda t: (t.rsplit("_", 1)[0], int(t.rsplit("_", 1)[1]))):
        n = int(test.rsplit("_", 1)[1])
        for rng in ("mt64", "kiss32", "default"):
            offs = []
            for k in [k for k in groups if k[0] == test and k[1] == rng]:
                offs.append(_offset(native("mt64" if rng == "default" else rng, int(k[2]), search), groups[k]))
            if not offs:
                continue
            found = [o for o in offs if o is not None]
            per = ", ".join(f"{o / n:.3g}" for o in found)
            out.append(f"{test} {rng}: offsets {found}{' (+%d not found)' % (len(offs) - len(found)) if len(found) < len(offs) else ''}"
                       f"; uniforms per call {per}")

    # 3b. rnormal() call by call: the runiform() after each call gives the uniforms that call used
    for rng in ("mt64", "kiss32"):
        ks = [k for k in groups if k[0] == "interleaved_runiform" and k[1] == rng]
        used: dict[int, int] = {}
        lost = 0
        for k in ks:
            u_after = groups[k]
            stream = native(rng, int(k[2]), 20 * len(u_after) + 1000)
            pos = -1
            for v in u_after:
                at = _offset(stream[pos + 1:pos + 1 + 64], np.array([v]))
                if at is None:
                    lost += 1
                    break
                used[at] = used.get(at, 0) + 1
                pos += at + 1
        if ks:
            tot = sum(used.values())
            dist = ", ".join(f"{c} uniform{'s' if c != 1 else ''}: {100 * m / tot:.2f}%" for c, m in sorted(used.items()))
            out.append(f"rnormal() {rng}, uniforms per call over {tot} calls: {dist}" + (f" ({lost} seeds lost track)" if lost else ""))

    # 3c. a uniform on (a,b): its formula and its storage as float; -if- and skipped rows
    forms = {"runiform_ab_double": lambda u: .03 + (.05 - .03) * u,
             "runiform_ab_float": lambda u: (.03 + (.05 - .03) * u).astype(np.float32).astype(np.float64),
             "affine_float": lambda u: (.03 + .02 * u).astype(np.float32).astype(np.float64)}
    for test, f in forms.items():
        ks = [k for k in groups if k[0] == test]
        if ks:
            n_ok = sum(np.array_equal(groups[k], f(native("mt64", int(k[2]), len(groups[k])))) for k in ks)
            out.append(f"{test}: equals the formula (stored as {'double' if 'double' in test else 'float'}) on {n_ok} of {len(ks)} seeds")
    ks = [k for k in groups if k[0] == "uniform_old_name"]
    if ks:
        for rng in ("mt64", "kiss32"):
            n_ok = sum(_close(groups[k], native(rng, int(k[2]), len(groups[k]))) for k in ks)
            out.append(f"uniform() (old name, no version statement): equals stata_{rng} on {n_ok} of {len(ks)} seeds")
    ks = [k for k in groups if k[0] == "runiform_if_mod3"]
    if ks:
        packed = every = 0
        for k in ks:
            x = groups[k]
            u = native("mt64", int(k[2]), len(x))
            sel = x[np.isfinite(x)]
            packed += _close(sel, u[:len(sel)])
            every += _close(sel, u[np.flatnonzero(np.isfinite(x))])
        out.append(f"runiform() if mod(id,3)==0: draws only for the kept rows on {packed} of {len(ks)} seeds, "
                   f"one draw for every row on {every} of {len(ks)}")

    # 4. runiformint(a,b): mt64 against the reimplementation; both against a + floor((b-a+1)*u)
    for test in sorted({k[0] for k in groups if k[0].startswith("runiformint(")}):
        a, b = (int(x) for x in test[len("runiformint("):-1].split(";"))
        ks = [k for k in groups if k[0] == test and k[1] == "mt64"]
        n_ok = sum(np.array_equal(groups[k], mt64_runiformint([int(k[2])], a, b, len(groups[k]))[0]) for k in ks)
        out.append(f"{test} mt64: equals the reimplementation (top bits, rejection) on {n_ok} of {len(ks)} seeds")
        for rng in ("mt64", "kiss32"):
            ks = [k for k in groups if k[0] == test and k[1] == rng]
            n_ok = sum(np.array_equal(groups[k], a + np.floor((b - a + 1) * native(rng, int(k[2]), len(groups[k])))) for k in ks)
            out.append(f"{test} {rng}: equals {a} + floor({b - a + 1}*runiform()) on {n_ok} of {len(ks)} seeds")

    # 5. Mata fill order (default rng = mt64 in Stata 14+)
    for test in ("mata_runiform_10x3",):
        ks = sorted({k[2] for k in groups if k[0] == f"{test}_col1"})
        n_ok = 0
        for s in ks:
            m = np.column_stack([groups[(f"{test}_col{c}", "default", s)] for c in (1, 2, 3)])
            u = native("mt64", int(s), 30)
            n_ok += _close(m.ravel(), u)          # row-major
        out.append(f"Mata runiform(10,3): fills row by row on {n_ok} of {len(ks)} seeds")

    other = sorted({k[0] for k in groups} - {"runiform", "uniform", "rnormal", "rnormal_120_15", "interleaved_runiform",
                                             "runiform_if_mod3", "uniform_old_name", *forms}
                   - {k[0] for k in groups if k[0].startswith(("after_", "runiformint(", "mata_runiform"))})
    out.append("stored for later (not checked here): " + ", ".join(other))
    return out


# ---------------------------------------------------------------- registry entry points
def generate_many(rng: str, family: str, seeds: list[int], length: int) -> np.ndarray:
    if family == "normal":
        return mt64_rnormal(seeds, length) if rng == "mt64" else _load_rnormal(rng, seeds, length)
    u = (mt64_uniform if rng == "mt64" else kiss32_uniform)(seeds, length)
    if family == "uniform":
        return u
    if family == "invnormal":
        from scipy.special import ndtri
        return ndtri(u)
    raise ValueError(family)


def generate(rng: str, family: str, seed: int, length: int) -> np.ndarray:
    return generate_many(rng, family, [seed], length)[0]
