"""可复现的统计软件参考流。所有序号在报告中从 1 开始，内部从 0 开始。"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import ndtri

from rng_ref.config import SHORTLIST_SEEDS
from rng_ref.generators import atp, numpy_legacy, python_random, stata, vba
from rng_ref.generators.seeds import default_seeds

# 种子集合在搜索之前固定。常用子集沿用上游配置。通用序列不读论文信息。
COMMON = tuple(dict.fromkeys([*SHORTLIST_SEEDS, 2_000_000, 123456]))
PRIMARY = ("numpy_legacy.normal", "numpy_legacy.uniform", "pcg64.normal", "pcg64.uniform")
SECONDARY = (
    "r.normal",
    "r.uniform",
    "matlab.randn",
    "python.uniform",
    "python.normal",
    "python.normalvariate",
    "mt19937.normal",
    "mt19937.uniform",
)
EXTRA = (
    "r.normal_odd",
    "numpy_legacy.normal_odd",
    "numpy_legacy.normal_shift",
    "numpy_legacy.normal_odd_shift",
    "numpy_legacy.uniform_shift",
    "python.normal_odd",
    "stata_mt64.uniform",
    "stata_mt64.normal",
    "stata_mt64.invnormal",
    "stata_kiss32.uniform",
    "stata_kiss32.invnormal",
    "atp_win.uniform",
    "atp_win.bisect",
    "atp_mac.uniform",
    "atp_mac.bisect",
    *(
        f"{mode}.{family}"
        for mode in ("vba_fresh", "vba_randomize", "vba_randomize_fresh", "vba_rnd_neg")
        for family in ("uniform", "invnormal")
    ),
)
NOTES = [
    "NumPy 旧版均匀流也可对应 MATLAB twister 的 rand 和 SPSS MT 的均匀流，不能唯一识别软件。",
    "MATLAB rng(0) 的底层种子为 5489。正态流采用兼容实现。R 采用默认 MT 与反函数法。",
    "Excel 分析工具库与 VBA 为模型复现。工作表 RAND 等仅核公式。SPSS 特有流须有外部参考。",
    "未枚举所有初始状态、分布、调用交错和非线性处理。未命中只说明本轮搜索结果。",
]


def r_mt(seed, n, family):
    # R RNG_Init 做 50 次预热，MT 状态表首项随后由游标替换。
    words = np.empty(624, np.uint32)
    state = seed
    for i in range(51 + len(words)):
        state = (69069 * state + 1) & 0xFFFFFFFF
        if i >= 51:
            words[i - 51] = state
    rng = np.random.RandomState(0)
    rng.set_state(("MT19937", words, 624, 0, 0.0))
    offset = int(family == "normal_odd")
    count = n if family == "uniform" else 2 * n + offset
    u = rng.randint(0, 2**32, size=count, dtype=np.uint32).astype(float) * 2**-32
    u[u == 0] = 0.5 / (2**32 - 1)
    if family == "uniform":
        return u
    if family not in ("normal", "normal_odd"):
        raise ValueError(family)
    # R 的 Inversion 每次合并两次均匀抽取，再求正态分位数。
    a, b = u[offset:].reshape(-1, 2).T
    return ndtri((np.floor(a * 2**27) + b) * 2**-27)


@lru_cache(maxsize=1)
def _layers():
    # 256 层等面积分块。以递推计算各层的宽度，不依赖某篇论文的任何读数。
    tail, area = 3.6541528853610088, 0.004928673233974655
    edges = [0.0] * 257
    edges[255] = tail
    edges[256] = area * math.exp(0.5 * tail**2)
    for i in range(254, 0, -1):
        x = edges[i + 1]
        edges[i] = math.sqrt(-2 * math.log(math.exp(-x * x / 2) + area / x))
    return edges, [math.exp(-v * v / 2) for v in edges]


def matlab_normal(seed, n):
    """兼容 MATLAB twister 的标量 randn。使用公开的 uint32 接口逐对读字。"""
    edges, height = _layers()
    mt = np.random.RandomState(seed or 5489)

    def pairs():
        while True:
            buf = mt.randint(0, 2**32, size=4096, dtype=np.uint32).tolist()
            yield from zip(buf[::2], buf[1::2])

    source = pairs()

    def unit():
        a, b = next(source)
        return ((a // 32) * 2**26 + b // 64) * 2**-53

    result = np.empty(n)
    count = 0
    for first, second in source:
        if count == n:
            break
        level = second // 2**24
        signed = ((first // 8) * 2**23 + (second % 2**24) // 2) * 2**-51 - 1
        value = edges[level + 1] * signed
        if abs(value) >= edges[level]:
            if level < 255:
                y = height[level + 1] + unit() * (height[level] - height[level + 1])
                if y >= math.exp(-value * value / 2):
                    continue
            else:
                while True:
                    u, v = unit(), unit()
                    if u > 0 and v > 0:
                        x = -math.log(u) / edges[level]
                        if x * x <= -2 * math.log(v):
                            value = math.copysign(edges[level] + x, signed)
                            break
        result[count] = value
        count += 1
    return result


def _native(kind, seed, length):
    mode, family = kind.split(".")
    if mode == "r":
        return r_mt(seed, length, family)
    if mode == "matlab" and family == "randn":
        return matlab_normal(seed, length)
    if mode in ("numpy_legacy", "python"):
        api = numpy_legacy if mode == "numpy_legacy" else python_random
        return api.generate(
            family.split("_")[0], "odd" if "_odd" in family else "even", seed, length, int("_shift" in family)
        )
    if mode in ("pcg64", "mt19937"):
        bg = np.random.PCG64(seed) if mode == "pcg64" else np.random.MT19937(seed)
        gen = np.random.Generator(bg)
        if family == "normal":
            return gen.standard_normal(length)
        if family == "uniform":
            return gen.random(length)
    raise ValueError(kind)


def _group(kind, seeds, length):
    mode, family = kind.split(".")
    if mode.startswith("stata_"):
        return stata.generate_many(mode[6:], family, seeds, length)
    if mode.startswith("atp_"):
        return atp.generate_many(mode, family, seeds, length)
    if mode.startswith("vba_"):
        return vba.generate_many(mode, family, seeds, length)
    return np.stack([_native(kind, s, length) for s in seeds])


def _read_export(ref):
    # 仅接收明确登记并固定哈希的单列参考数据，禁止把待核数据写进全局索引。
    from inputs import sha

    path = Path(ref["path"])
    if sha(path) != ref["sha256"]:
        raise ValueError(f"参考流版本变化 {path.name}")
    if path.suffix.lower() == ".sav":
        try:
            import pyreadstat
        except ImportError as exc:
            raise ValueError("导入 .sav 需要 pyreadstat，或改用同一列导出的 CSV") from exc
        df, _ = pyreadstat.read_sav(str(path), output_format="dict")
        if len(df) != 1:
            raise ValueError("参考 SAV 只能有一个变量")
        values = np.asarray(next(iter(df.values())), dtype=float)
    elif path.suffix.lower() == ".csv":
        values = np.loadtxt(path, ndmin=1, delimiter=",", encoding="utf-8-sig")
    else:
        raise ValueError("参考流仅支持 CSV 或 SAV")
    if values.ndim != 1 or len(values) < 8 or not np.isfinite(values).all():
        raise ValueError("参考流须为至少八个有限实数的单列")
    return values


def replay(kind, seed, length, refs=()):
    """单独生成指定参考序列。复核不读取发现时的预计算数组。"""
    if kind.startswith("export_"):
        ref = next(x for x in refs if x["kind"] == kind and x["seed"] == seed)
        values = _read_export(ref)
        if length > len(values):
            raise ValueError("导出参考不足")
        return values[:length]
    if kind not in PRIMARY + SECONDARY + EXTRA:
        raise ValueError(kind)
    return _group(kind, [int(seed)], length)[0]


def library_plan(mode):
    # 标准层全搜常用 NumPy 家族，其他家族按生成及核查成本分级。
    if mode not in ("standard", "deep", "quick"):
        raise ValueError(mode)
    length = {"quick": 2048, "standard": 2048, "deep": 8192}[mode]
    for kind in PRIMARY + SECONDARY + EXTRA:
        if mode == "quick":
            seeds = list(COMMON)
        elif kind in PRIMARY or (mode == "deep" and kind in SECONDARY):
            seeds = default_seeds()
        elif kind in SECONDARY or mode == "deep":
            seeds = default_seeds(127)
        else:
            seeds = list(COMMON)
        if kind.startswith(("r.", "stata_")):
            seeds = [s for s in seeds if s < 2**31]
        if kind.startswith("atp_win."):
            seeds = [s for s in seeds if s < 32768]
        if kind.startswith("matlab."):
            seeds = [s for s in seeds if s != 5489]
        if kind.startswith("vba_"):
            seeds = vba.index_seeds(kind.split(".")[0], seeds)
        yield kind, seeds, length


def groups(mode, refs=()):
    for kind, seeds, length in library_plan(mode):
        yield kind, seeds, _group(kind, seeds, length)
    for ref in refs:
        yield ref["kind"], [ref["seed"]], _read_export(ref)[None, :]


def describe(kind):
    return (
        {
            "numpy_legacy": "NumPy RandomState",
            "pcg64": "NumPy PCG64",
            "mt19937": "NumPy Generator(MT19937)",
            "r": "R MT",
            "matlab": "MATLAB twister",
            "python": "Python random",
        }.get(kind.split(".")[0], kind.split(".")[0])
        + " "
        + kind.split(".")[-1]
    )
