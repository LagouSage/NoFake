"""只索引统计软件参考流。六点仿射指纹、粗精度窗口与趋势的候选检索。"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows
from scipy.spatial import cKDTree

from rng_library import COMMON, PRIMARY, SECONDARY, groups

WIDTH = 6
LOW = np.uint64(0xFFFFFFFF)
BAD = np.uint32(0xFFFFFFFF)


def fingerprint(v):
    """记录最小/大值位置与其余四点的相对高度。取反号时保持同一编码。"""
    w = windows(v, WIDTH)
    n = len(w)
    low = w.argmin(1)
    high = w.argmax(1)
    row = np.arange(n)
    start, end = np.minimum(low, high), np.maximum(low, high)
    origin = w[row, start]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        span = w[row, end] - origin
        valid = (span != 0) & np.isfinite(span)
        key = (start * WIDTH + end).astype(np.uint32)
        for j in range(WIDTH):
            q = np.where(valid, (w[:, j] - origin) / span, 0.0)
            digit = np.clip(q * 96, 0, 95).astype(np.uint32)
            key = np.where((start == j) | (end == j), key, key * 96 + digit)
    key[~valid] = BAD
    return key


def normalized(x):
    a = x - x.mean(axis=1, keepdims=True)
    d = np.sqrt(np.einsum("ij,ij->i", a, a))
    return a / np.where(d > 0, d, 1)[:, None]


class StreamIndex:
    def __init__(self, mode="standard", refs=(), *, controls=None):
        self.mode = mode
        self.names, self.series, self.families = [], [], []
        self.schedule = []
        source = ((k, s, v, s) for k, s, v in groups(mode, refs)) if controls is None else controls
        for kind, seeds, values, schedule in source:
            self.names.extend((kind, s) for s in seeds)
            self.schedule.extend((kind, s) for s in schedule)
            self.series.extend(values)
            self.families.append(dict(kind=kind, seeds=seeds, length=values.shape[1]))
        self.starts = np.cumsum([0] + [len(v) for v in self.series], dtype=np.int64)
        self.size = int(self.starts[-1])
        if self.size >= 2**32:
            raise ValueError("单轮参考流超过 32 位索引容量")
        self.keys = self._build()
        self.common = [
            i for i, (kind, seed) in enumerate(self.schedule) if seed in COMMON or kind.startswith("export_")
        ]
        self._projection = None
        self._sorted = None

    def _build(self):
        # 每个窗口存一个 64 位整数，高位是特征，低位是原始参考地址。禁止跨流连接。
        out = np.empty(self.size, np.uint64)
        count = 0
        for first in range(0, len(self.series), 64):
            last = min(len(self.series), first + 64)
            a = np.concatenate(self.series[first:last])
            code = fingerprint(a)
            cuts = self.starts[first + 1 : last] - self.starts[first]
            code[cuts[:, None] - np.arange(1, WIDTH)] = BAD
            valid = np.flatnonzero(code != BAD)
            address = (valid + self.starts[first]).astype(np.uint64)
            out[count : count + len(valid)] = (code[valid].astype(np.uint64) << 32) | address
            count += len(valid)
        out = out[:count]
        out.sort()
        return out

    def lookup(self, y, budget):
        """返回每条流、位移、指纹起点。计数超限项，绝不把它们当成已查阴性。"""
        k = fingerprint(y).astype(np.uint64) << 32
        lo, hi = self.keys.searchsorted(k), self.keys.searchsorted(k | LOW, "right")
        positions = np.flatnonzero(hi > lo)
        pairs = []
        missed = 0
        for pos in positions:
            count = int(hi[pos] - lo[pos])
            if count > 128 or len(pairs) + count > budget:
                missed += count
                continue
            addr = (self.keys[lo[pos] : hi[pos]] & LOW).astype(np.int64)
            idx = self.starts.searchsorted(addr, side="right") - 1
            pairs.extend(zip(idx.tolist(), (addr - self.starts[idx] - pos).tolist(), [int(pos)] * count))
        return pairs, missed

    def _pool(self, width, limit, extended=False, marks=None):
        # 粗精度与无序另设有限搜索范围，和精确指纹搜索的覆盖分开报告。
        ids, blocks, starts = [], [], [0]
        for i in range(len(self.series)) if extended else self.common:
            kind, seed = self.schedule[i]
            core = kind in PRIMARY + SECONDARY or kind.startswith("export_")
            depth = limit if core else min(limit, 128)
            if extended and seed not in COMMON and not kind.startswith("export_"):
                depth = {"quick": 16, "standard": 32, "deep": 128}[self.mode]
            if extended and core and (seed < 5 or seed == 5489):
                depth = len(self.series[i])
            z = self.series[i][: depth + width - 1]
            if len(z) < width:
                continue
            ids.append(i)
            blocks.append(windows(z, width))
            starts.append(starts[-1] + len(blocks[-1]))
        if marks is None:
            return np.array(ids), np.array(starts), np.vstack(blocks)
        # 长段只保留分位点特征。先分块排序再标准化，避免同时保留多份全宽矩阵。
        features = np.empty((starts[-1], len(marks)))
        for first in range(0, len(blocks), 32):
            last = min(first + 32, len(blocks))
            part = np.vstack(blocks[first:last])
            part.sort(axis=1)
            features[starts[first] : starts[last]] = normalized(part)[:, marks]
        return np.array(ids), np.array(starts), features

    def coarse(self, queries, width=32):
        """对整数段、扰动以及多项式趋势同时批量搜索。只返回提名。"""
        if not queries:
            return []
        limit = {"quick": 128, "standard": 512, "deep": 2048}[self.mode]
        if self._projection is None or self._projection[0] != width:
            basis = np.linalg.qr(np.vander(np.linspace(-1, 1, width), 4))[0]
            ids, starts, ref = self._pool(width, limit, True)
            ref = normalized(ref)
            ref[~np.isfinite(ref)] = 0
            # 去趋势相关系数的分母。分子只需投影观测侧。
            inv = 1 / np.sqrt(np.maximum(1 - np.sum((ref @ basis) ** 2, axis=1), 1e-12))
            self._projection = (width, basis, ids, starts, ref.astype("f"), inv.astype("f"))
        _, basis, ids, starts, ref, inv = self._projection
        hits = []
        for start in range(0, len(queries), 48):
            q = normalized(np.array(queries[start : start + 48]))
            rem = normalized(q - (q @ basis) @ basis.T)
            scores = np.vstack((q, rem)).astype("f") @ ref.T
            np.abs(scores, out=scores)
            scores[len(q) :] *= inv
            for j, values in enumerate(scores):
                pos = int(values.argmax())
                corr = float(values[pos])
                trend = j >= len(q)
                threshold = (0.996 if trend else 0.985) if width < 24 else (0.995 if trend else 0.86)
                if threshold <= corr <= 1.001:
                    index = starts.searchsorted(pos, side="right") - 1
                    hits.append((start + j % len(q), int(ids[index]), int(pos - starts[index]), trend, corr))
        return hits

    def unordered(self, arr):
        """对全段按秩比较。以标准化分位数提名，后续仍按每个原格核对。"""
        n = len(arr[0])
        limit = {"quick": 32, "standard": 128, "deep": 512}[self.mode]
        if self._sorted is None or self._sorted[0] != n:
            marks = np.linspace(0, n - 1, 10).round().astype(int)
            ids, starts, feat = self._pool(n, limit, marks=marks)
            feat[~np.isfinite(feat)] = -1e6
            self._sorted = n, ids, starts, marks, cKDTree(feat)
        _, ids, starts, marks, tree = self._sorted
        q = normalized(np.sort(np.array(arr), axis=1))
        both = np.vstack([q[:, marks], -q[:, n - 1 - marks]])
        distances, indexes = tree.query(both, k=3)
        for j, (ds, loc) in enumerate(zip(distances, indexes)):
            for dist, index in zip(ds, loc):
                if dist > 0.12:
                    break
                block = starts.searchsorted(index, side="right") - 1
                yield (j % len(arr), int(ids[block]), int(index - starts[block]), j >= len(arr))


@lru_cache(maxsize=1)
def get_index(mode, refs_json="[]"):
    return StreamIndex(mode, json.loads(refs_json))
