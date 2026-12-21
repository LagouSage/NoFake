"""Seed lists. Everything 0..1023 plus the seeds people actually type."""

from __future__ import annotations

SPECIAL_SEEDS = [
    42, 123, 1234, 12345, 123456, 1234567, 54321, 4321, 321,
    1111, 2222, 3333, 4444, 5555, 6666, 7777, 8888, 9999, 99999,
    10_000, 20_000, 50_000, 100_000, 1_000_000,
    *range(1990, 2031),
    3141, 31415, 314159, 3141592, 27182, 1618, 4242, 666, 777, 999, 2718,
    8675309, 1337, 13371337, 1701, 7919, 65535, 65536, 1_000_003,
    2**31 - 1, 2**32 - 1,
    5489,   # MT19937's default seed: MATLAB rng(0)/rng('default')/fresh session, C++ std::mt19937{}
    123456789,   # Stata's launch seed (fresh session, no set seed), all its generators
    2_000_000,   # SPSS's installation default for SET SEED and SET MTINDEX (generators/spss.py), and
                 # a habit users carry to R, Stata or Python
]


def default_seeds(max_sequential: int = 1023) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for s in [*range(0, max_sequential + 1), *SPECIAL_SEEDS]:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def decoy_seeds(n: int, rng_seed: int = 20261108) -> list[int]:
    """n random seeds in [2^24, 2^31) that are not in the default list. A real program is not
    expected to use any of them, so matches against a decoy index measure the chance-hit rate
    of a screen. Kept below 2^31 so every generator (R, Stata) accepts them."""
    import numpy as np
    taken = set(default_seeds())
    rng = np.random.default_rng(rng_seed)
    out: list[int] = []
    while len(out) < n:
        s = int(rng.integers(2**24, 2**31 - 1))
        if s not in taken:
            taken.add(s)
            out.append(s)
    return out
