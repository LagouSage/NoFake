"""np.random.seed / np.random.RandomState (MT19937, legacy seeding, polar-method normals).

Also covers scipy.stats.<dist>.rvs(random_state=int) and unseeded scipy.stats draws after
np.random.seed(), which both use this RandomState.

The polar method consumes raw uniforms two at a time, so a normal block that starts after an
odd number of raw draws is a window of a different ("odd-aligned") stream. Two streams cover
both cases. Doubles are built from two 32-bit words, and shuffle/randint/choice consume single
words, so an odd number of such words before a block needs the word-shifted streams.
"""

from __future__ import annotations

import numpy as np


def generate(family: str, alignment: str, seed: int, length: int, word_shift: int = 0) -> np.ndarray:
    rs = np.random.RandomState(seed)
    for _ in range(word_shift):
        rs.randint(0, 2**16)          # consumes exactly one 32-bit word (power-of-two range, no rejection)
    if family == "uniform":
        return rs.random_sample(length)
    if family == "normal":
        if alignment == "odd":
            rs.random_sample(1)
        return rs.standard_normal(length)
    raise ValueError(family)
