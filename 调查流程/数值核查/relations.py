"""对齐后的两列或两行筛查。只提出候选，不推断方向、独立性或意图。

先按原序找相邻实值支持的参数，再向两边逐格复算。候选筛选看过
整段，未参与定参的格也不是独立留出集。所有下标均回指输入序列。
"""

import numpy as np


def _pair(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("请输入等长的一维数列")
    return x, y


def _valid(x, y):
    # 零与非零配对仍要检查。缺失和共同零不能为规则增加支持。
    return np.isfinite(x) & np.isfinite(y) & ((x != 0) | (y != 0))


def masks(x, y, rule):
    """返回有效、吻合两个布尔向量。按传入全长复算，不自动裁切区间。"""
    x, y = _pair(x, y)
    valid = _valid(x, y)
    with np.errstate(over="ignore", invalid="ignore"):
        error = np.abs(y - (rule["a"] * x + rule["b"]))
        limit = rule["atol"] + rule["rtol"] * np.abs(y)
    return valid, valid & np.isfinite(error) & (error <= limit)


def _spans(hit, required, is_full):
    """先保留全组分母，再找局部。局部最多跨过 3 个连续不符的有效对。"""
    pos = np.flatnonzero(hit)
    if pos.size < required:
        return
    if is_full and 10 * pos.size >= 7 * hit.size:
        yield 0, hit.size
        return
    # 一个零星的吻合不应把两个相距很远的区段连在一起。
    bounds = np.r_[0, np.flatnonzero(np.diff(pos) > 4) + 1, pos.size]
    for k in np.flatnonzero(np.diff(bounds) >= required):
        group = pos[bounds[k]:bounds[k + 1]]
        # i 至 j 的吻合率 ≥ 70% 等价于 score[j] ≥ score[i] - 3。
        # 查后缀最大值，可找到各起点最远的合格终点，不必枚举全部区间。
        score = 10 * np.arange(group.size) - 7 * group
        suffix = np.maximum.accumulate(score[::-1])
        ends = group.size - 1 - np.searchsorted(suffix, score - 3)
        next_start = 0
        for i in np.flatnonzero(ends - np.arange(group.size) + 1 >= required):
            if i >= next_start:
                yield int(group[i]), int(group[ends[i]] + 1)
                next_start = ends[i] + 1


def _diversity(values, indices, rtol, atol):
    """0 排除，1 至少一半实值相同，2 其余。优先核对填补、取整和刻度。"""
    ordered = np.sort(values)
    if np.count_nonzero(np.diff(ordered) > atol + rtol * np.abs(ordered[1:])) < 3:
        return 0
    # 排除等间隔编号或时间轴，即便其中一些格属于例外或缺失。
    delta = values[-1] - values[0]
    if delta != 0:
        expected = values[0] + delta * ((indices - indices[0]) / (indices[-1] - indices[0]))
        if np.all(np.abs(values - expected) <= atol + rtol * np.abs(values)):
            return 0
    # 排序后只需比较长度为半组的窗口两端，即可识别高频实值。
    offset = (values.size - 1) // 2
    return 1 if np.any(ordered[offset:] == ordered[:-offset]) else 2


def _seeds(kind, x, y, tol):
    """相邻两项提出规则。仿射还要求邻近的第三项支持，避免两点必过。"""
    if kind == "shift":
        b = y - x
        agree = np.abs(np.diff(b)) <= tol[:-1] + tol[1:]
        a = np.ones_like(x)
    elif kind == "scale":
        a = y / x
        radius = tol / np.abs(x)
        agree = np.abs(np.diff(a)) <= radius[:-1] + radius[1:]
        agree &= np.isfinite(a[1:]) & np.isfinite(a[:-1])
        agree &= (x[1:] != 0) & (x[:-1] != 0)
        b = np.zeros_like(y)
    else:
        a = np.diff(y) / np.diff(x)
        b = y[:-1] - a * x[:-1]
        agree = np.zeros(a.size, dtype=bool)
        # 容许局部有替换格。预筛略宽，最终仍以逐格原容差为准。
        for lag in (2, 3, 4):
            n = x.size - lag
            if n <= 0:
                break
            after = a[:n] * x[lag:] + b[:n] - y[lag:]
            before = a[-n:] * x[:n] + b[-n:] - y[:n]
            agree[:n] |= np.abs(after) <= 3 * tol[lag:]
            agree[-n:] |= np.abs(before) <= 3 * tol[:n]
    seeds = np.flatnonzero(agree)
    # 同值复制、零斜率和不可计算的规则均无需重复提名。
    keep = np.isfinite(a[seeds]) & np.isfinite(b[seeds]) & (a[seeds] != 0)
    if kind != "scale":
        keep &= b[seeds] != 0
    if kind != "shift":
        keep &= a[seeds] != 1
    return a, b, seeds[keep]


def _fit(kind, x, y, points):
    """用一对或两对真实观测定参，每个候选保留原格下标。"""
    if kind == "affine":
        # 在支持点中取自变量相距最远的两对，减小近等两点相除的误差。
        i = points[np.argmin(x[points])]
        j = points[np.argmax(x[points])]
        slope = (y[j] - y[i]) / (x[j] - x[i])
        return float(slope), float(y[i] - slope * x[i]), [int(i), int(j)]
    # 取接近中位数的一对实际观察值，不用拟合平均值代替原格。
    if kind == "scale":
        points = points[x[points] != 0]
        if not points.size:
            return 0.0, 0.0, []
        params = y[points] / x[points]
    else:
        params = y[points] - x[points]
    i = np.argmin(np.abs(params - np.median(params)))
    if kind == "scale":
        return float(params[i]), 0.0, [int(points[i])]
    return 1.0, float(params[i]), [int(points[i])]


def _regions(kind, x, y, tol, required):
    """合并彼此能复现的相邻定参点。不同区段各自留候选，不按全批排名截断。"""
    a, b, seeds = _seeds(kind, x, y, tol)
    if not seeds.size:
        return
    # 整组规则偶有连续两格被另一条规则替换，逐段扫描会把主体切碎。
    # 先用实际中位参数附近的种子复算，已被覆盖的相邻对不重复计票。
    if seeds.size * 5 >= x.size:
        if kind == "affine":
            i = seeds[np.argmin(np.abs(a[seeds] - np.median(a[seeds])))]
            slope, offset, anchors = float(a[i]), float(b[i]), [int(i), int(i + 1)]
        else:
            slope, offset, anchors = _fit(kind, x, y, np.arange(x.size))
        global_hits = np.abs(y - (slope * x + offset)) <= tol
        if slope and np.count_nonzero(global_hits) * 10 >= 7 * x.size:
            yield 0, x.size, slope, offset, anchors
            seeds = seeds[~(global_hits[seeds] & global_hits[seeds + 1])]
            if not seeds.size:
                return
    left, right = seeds[:-1], seeds[1:]
    same = right - left <= 12
    # 仿射直线交于一点不足以合并，须同时对另一个点预测。
    for target in (right, right + 1):
        error = a[left] * x[target] + b[left] - y[target]
        same &= np.abs(error) <= 4 * tol[target]
    groups = np.split(seeds, np.flatnonzero(~same) + 1)
    for group in groups:
        # 只对该段及两边邻近观测复算，防止众多短段反复全列扫描。
        pad = 12
        lo = max(0, int(group[0]) - pad)
        hi = min(x.size, int(group[-1]) + 2 + pad)
        if hi - lo < required:
            continue
        if group.size == 1:
            i = int(group[0])
            slope, offset = a[i], b[i]
            anchors = [i, i + 1] if kind == "affine" else [i]
        else:
            slope, offset, anchors = _fit(kind, x, y, np.r_[group, group + 1])
        if not (np.isfinite(slope) and np.isfinite(offset) and slope != 0):
            continue
        # 另给支持点较多的规则一次整组检验。该分支每类至多触发十次。
        if group.size * 10 >= x.size:
            lo, hi = 0, x.size
        yield lo, hi, float(slope), float(offset), anchors


def _proposals(x, y, tol, required, rtol):
    # 原值复制与微调不需要拟合参数。整组和局部共用同一判定。
    yield "copy", 0, x.size, 1.0, 0.0, [], rtol
    if np.all(np.abs(x - y) <= tol):
        return
    for kind in ("shift", "scale", "affine"):
        for proposal in _regions(kind, x, y, tol, required):
            yield kind, *proposal, rtol
    # 仅作尾数接近的弱线索，单独记录更宽的容差。
    if rtol < 0.001:
        yield "near_copy", 0, x.size, 1.0, 0.0, [], 0.001


def _deduplicate(items):
    # 每条命中按位置排序。重合区内优先保留支持更多、参数更少的规则。
    priority = {"copy": 0, "shift": 1, "scale": 1, "affine": 2, "near_copy": 3}
    items.sort(key=lambda r: (r["start"], r["stop"], priority[r["kind"]]))
    active, kept = [], []
    for item in items:
        active = [r for r in active if r["stop"] > item["start"]]
        superseded = []
        for old in active:
            # 区间重叠时，主体复制段内仍可能嵌有另一段仅做平移的格子。
            small, large = sorted((old, item), key=lambda r: r["hits"])
            pos = np.searchsorted(large["_pos"], small["_pos"])
            overlap = np.count_nonzero(large["_pos"].take(pos, mode="clip") == small["_pos"])
            if 5 * overlap < 4 * small["hits"]:
                continue
            old_rank = (old["kind"] != "near_copy", old["hits"], -priority[old["kind"]])
            new_rank = (item["kind"] != "near_copy", item["hits"], -priority[item["kind"]])
            if old_rank >= new_rank:
                break
            superseded.append(old)
        else:
            for old in superseded:
                old["_discard"] = True
            active = [r for r in active if "_discard" not in r]
            kept.append(item)
            active.append(item)
    for item in kept:
        del item["_pos"]
    return [r for r in kept if "_discard" not in r]


def _refine(kind, x, y, tol, pos, a, b, anchors):
    """为每个区段保留本段定参格。两点直线可用更简单的规则解释时首选后者。"""
    if kind == "affine":
        for simple in ("shift", "scale"):
            u, v, chosen = _fit(simple, x, y, pos)
            if u and np.all(np.abs(y[pos] - (u * x[pos] + v)) <= tol[pos]):
                return simple, u, v, chosen
    if all(i in pos for i in anchors):
        return kind, a, b, anchors
    return kind, *_fit(kind, x, y, pos)


def detect(x, y, *, rtol=1e-7, atol=1e-10, min_hits=6, _levels=None):
    """返回半开区间 [start, stop)。至少四对有效吻合，默认六对。

    判定 |y - (a*x + b)| ≤ atol + rtol*|y|。下标是从零开始的输入位置。
    除去缺失和共同零，至少七成有效对吻合。局部搜索基于相邻支持点，
    不穷举所有参数、乱序配对或任意散点子集。
    low_diversity 为真表示超过 80 对有效值时有一列至多 25 种值，
    或某一列本段吻合值至少一半相同。near_copy 单独放宽到千分之一。
    """
    x, y = _pair(x, y)
    if not isinstance(min_hits, (int, np.integer)) or min_hits < 4:
        raise ValueError("min_hits 必须是至少 4 的整数")
    if not (0 <= rtol < 1 and np.isfinite(atol) and atol >= 0):
        raise ValueError("容差需有限且非负，rtol 须小于 1")
    length = x.size
    index = np.flatnonzero(_valid(x, y))
    if index.size < min_hits:
        return []
    # 始终保留原始序号。只在搜索时跳过不能给规则投票的格子。
    x, y = x[index], y[index]
    levels = min(np.unique(x).size, np.unique(y).size) if _levels is None else _levels
    if levels < 4:
        return []
    results = []
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        tol = atol + rtol * np.abs(y)
        for kind, lo, hi, a, b, anchors, rel in _proposals(x, y, tol, min_hits, rtol):
            xx, yy = x[lo:hi], y[lo:hi]
            error = np.abs(yy - (a * xx + b))
            matched = np.isfinite(error) & (error <= atol + rel * np.abs(yy))
            for start, stop in _spans(matched, min_hits, lo == 0 and hi == index.size):
                begin, end = lo + start, lo + stop
                pos = begin + np.flatnonzero(matched[start:stop])
                model, slope, offset, fixed = _refine(kind, x, y, tol, pos, a, b, anchors)
                if not (slope and np.isfinite(slope) and np.isfinite(offset)):
                    continue
                if fixed and (slope != a or offset != b):
                    residual = y[begin:end] - (slope * x[begin:end] + offset)
                    pos = begin + np.flatnonzero(np.abs(residual) <= tol[begin:end])
                    if pos.size < min_hits or 10 * pos.size < 7 * (end - begin):
                        continue
                    if not all(i in pos for i in fixed):
                        continue
                strict = np.abs(x[pos] - y[pos]) <= tol[pos]
                if model != "copy" and np.count_nonzero(~strict) < 2:
                    continue
                diversity = min(_diversity(v[pos], index[pos], rel, atol) for v in (x, y))
                if diversity == 0:
                    continue
                full = begin == 0 and end == index.size
                results.append({
                    "kind": model, "scope": "full" if full else "local", "_pos": pos,
                    "low_diversity": (index.size > 80 and levels <= 25) or diversity == 1,
                    "start": 0 if full else int(index[begin]),
                    "stop": length if full else int(index[end - 1]) + 1,
                    "a": slope, "b": offset, "anchors": [int(index[i]) for i in fixed],
                    "rtol": float(rel), "atol": float(atol),
                    "hits": int(pos.size), "valid": int(end - begin),
                })
    return _deduplicate(results)
