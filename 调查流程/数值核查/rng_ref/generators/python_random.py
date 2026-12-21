"""The stdlib `random` module seeded with an int.

random.random() is one 53-bit double per call. random.gauss() is a Box-Muller pair with a
cached second value, so parity of prior draws matters (even/odd streams). normalvariate()
is a rejection sampler with variable consumption; only its pure stream is indexed.
"""

from __future__ import annotations

import random

import numpy as np


def generate(family: str, alignment: str, seed: int, length: int, word_shift: int = 0) -> np.ndarray:
    r = random.Random(seed)
    for _ in range(word_shift):
        r.getrandbits(32)             # one 32-bit word, as consumed by randbelow() in shuffle/choice
    if family == "uniform":
        return np.fromiter((r.random() for _ in range(length)), dtype=np.float64, count=length)
    if family == "normal":
        if alignment == "odd":
            r.random()
        return np.fromiter((r.gauss(0.0, 1.0) for _ in range(length)), dtype=np.float64, count=length)
    if family == "normalvariate":
        return np.fromiter((r.normalvariate(0.0, 1.0) for _ in range(length)), dtype=np.float64, count=length)
    raise ValueError(family)
