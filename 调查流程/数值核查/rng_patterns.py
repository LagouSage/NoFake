"""按统一规则拟合候选。区分原值误差、取整后误差以及图像定位误差。"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares
from scipy.special import gammaln

MINIMUM = 8


def decimal_steps(y):
    """以实际存值判断十进制网格。Excel 外观格式不能改变底层精度。"""
    decimals = np.full(len(y), 12, np.int8)
    for places in range(10):
        near = abs(y - np.round(y, places)) <= 8 * np.spacing(np.abs(y))
        decimals[(decimals == 12) & near] = places
    return decimals


def step_for(y):
    d = int(np.max(decimal_steps(y)))
    return 10.0**-d if d <= 9 else 0.0


def tolerance(y, precision):
    # 与量级相关的浮点传播误差。对微小数不使用统一的绝对下限。
    return max(float(precision), float(np.max(np.abs(y))) * 3e-14, float(np.ptp(y)) * 1e-11)


def transform(raw, step):
    if not step:
        return raw
    return np.round(raw, -int(round(math.log10(step))))


def adjusted_score(y, count, step, tol, nparams, searches, unordered=False):
    """按拟合自由度和搜索量折减的排序分，不作为统计显著性或不端概率。"""
    n = len(y)
    if count <= nparams:
        return -math.inf
    sd = float(np.std(y))
    if not sd or not np.isfinite(sd):
        return -math.inf
    p = max(1e-15, min(1.0, (step + 2 * tol) / (2.506628 * sd)))
    choices = gammaln(n + 1) - gammaln(count + 1) - gammaln(n - count + 1)
    if unordered:
        choices += gammaln(count + 1)
    return float(-(count - nparams) * math.log2(p) - choices / math.log(2) - math.log2(max(1, searches)))


def predict(rule, z, w=None, x=None):
    raw = rule["a"] + rule["b"] * z
    if rule.get("poly"):
        raw = raw + np.polynomial.polynomial.polyval(x, [0.0, *rule["poly"]])
    if "g" in rule:
        raw = raw * (1 + rule["g"] * w)
    return raw, transform(raw, rule["step"])


def _fit(y, z):
    centered = z - z.mean()
    divisor = centered @ centered
    if not divisor:
        return float(y.mean()), 0.0
    slope = (centered @ (y - y.mean())) / divisor
    return float(y.mean() - slope * z.mean()), float(slope)


def _extent(accepted, start, end):
    """固定锚窗向两侧扩展。跨少量异格，原格与完整跨度全部保留。"""

    def reach(mask):
        if not len(mask):
            return 0
        score = np.cumsum(np.where(mask, 1, -3))
        best = int(score.argmax())
        return best + 1 if score[best] > 0 else 0

    return start - reach(accepted[:start][::-1]), end + reach(accepted[end:])


def _coefficients(value, radius):
    # 先考虑短十进制参数，再比较连续解。候选只来自观测拟合和网格。
    result = {float(value): 16}
    for places in range(10):
        candidate = round(value, places)
        if abs(candidate - value) <= radius:
            result[candidate] = min(result.get(candidate, 16), places)
    return result


def _simple(y, z, step, tol, a, b):
    best = (-1, -100, -math.inf)
    winner = None
    radius = max(step, tol * 2)
    for m, pm in _coefficients(a, radius).items():
        for s, ps in _coefficients(b, radius / max(z.std(), 1e-30)).items():
            raw = m + s * z
            err = abs(transform(raw, step) - y)
            rank = (int(np.sum(err <= tol)), -pm - ps, -float(np.median(abs(raw - y))))
            if rank > best and s:
                best = rank
                winner = dict(a=m, b=s, step=step)
    return winner


def affine_fit(y, z, anchor, size, precision=0.0, whole=False):
    """在原格连续区内寻找一个统一的平移和缩放。支持局部取整、缺口两侧独立提名。"""
    end = anchor + size
    u, v = y[anchor:end], z[anchor:end]
    a, b = _fit(u, v)
    if not b or not np.isfinite(b):
        return None
    step = 0.0 if precision else step_for(u)
    tol = tolerance(u, precision)
    spread = float(u.std())
    if not spread or step > spread * 1.5:
        return None
    loose = max(1.1 * step, tol * 2.5, spread * 2e-8)
    mask = abs(y - (a + b * z)) <= loose
    # 大误差异格会影响短窗口拟合。精确指纹锚点可据此复核相邻格。
    if mask[anchor:end].sum() < size * 0.65:
        return None
    left, right = (0, len(y)) if whole else _extent(mask, anchor, end)
    if right - left < MINIMUM:
        return None
    for _ in range(2):
        ok = mask[left:right]
        if ok.sum() < 5:
            return None
        a, b = _fit(y[left:right][ok], z[left:right][ok])
        mask = abs(y - (a + b * z)) <= max(0.72 * step, tol * 2, spread * 1e-10)
        if not whole:
            left, right = _extent(mask, anchor, end)
    yy, zz = y[left:right], z[left:right]
    if len(yy) < MINIMUM:
        return None
    ok = mask[left:right]
    if ok.sum() < max(5, 0.65 * len(yy)):
        return None
    a, b = _fit(yy[ok], zz[ok])
    rule = _simple(yy, zz, step, tol, a, b)
    if not rule:
        return None
    # 对短十进制网格以外的舍入关系，求近似最小区间违反解。
    if step and np.mean(abs(predict(rule, zz)[1] - yy) <= tol) < 1.0:

        def out_of_cell(p):
            diff = (p[0] + p[1] * zz[ok] - yy[ok]) / step
            return np.sign(diff) * np.maximum(abs(diff) - 0.49999999, 0)

        fit = least_squares(out_of_cell, [a, b], max_nfev=30)
        refined = dict(a=float(fit.x[0]), b=float(fit.x[1]), step=step)
        if np.sum(abs(predict(refined, zz)[1] - yy) <= tol) > np.sum(abs(predict(rule, zz)[1] - yy) <= tol):
            rule = refined
    return left, right, rule


def _grid(value, margin, points=13):
    """按不确定范围自适应建立常见十进制网格，避免固定实验单位。"""
    if margin <= 0:
        return [(value, 16)]
    place = min(12, max(0, int(math.ceil(-math.log10(margin / (points // 2))))))
    spacing = 10.0**-place
    guesses = _coefficients(value, margin)
    # 对小数点两侧相邻网格也作复核。
    for d in (place - 1, place):
        if d < 0:
            continue
        spacing = 10.0**-d
        center = round(value / spacing)
        for j in range(-points // 2, points // 2 + 1):
            v = round((center + j) * spacing, d)
            if abs(v - value) <= margin:
                guesses[v] = min(guesses.get(v, 16), d)
    return sorted(guesses.items())


def _round_product(y, z, w, coeff, step, tol):
    """用一套三参数模型解释全段。按严格命中格数、参数简洁性和误差选优。"""
    a, b, g = map(float, coeff)
    best = (-1, -1000, -math.inf)
    winner = dict(a=a, b=b, g=g, step=step)
    margin = max(tol * 4, step * 0.36)
    grids = [
        _grid(a, margin),
        _grid(b, margin / max(z.std(), 0.2)),
        _grid(g, margin / max(abs(a), abs(b), 1e-15)),
    ]
    params = np.array(
        [
            (u, v, h, -d - e - f)
            for u, d in grids[0]
            for v, e in grids[1]
            for h, f in grids[2]
            if v != 0 and h != 0
        ]
    )
    if not len(params):
        return winner
    for pos in range(0, len(params), max(1, 250000 // len(y))):
        part = params[pos : pos + max(1, 250000 // len(y))]
        m, s, c, penalty = part.T
        raw = (m[:, None] + s[:, None] * z) * (1 + c[:, None] * w)
        matches = (abs(transform(raw, step) - y) <= tol).sum(axis=1)
        cand = np.where(matches == matches.max())[0]
        if matches[cand[0]] < best[0]:
            continue
        for k in cand[penalty[cand] == penalty[cand].max()]:
            rank = (int(matches[k]), int(penalty[k]), -float(np.mean(abs(raw[k] - y))))
            if rank > best:
                best = rank
                winner = dict(a=float(m[k]), b=float(s[k]), g=float(c[k]), step=step)
    # 对优选网格再局部细分，避免微小扰动系数落在两个粗网格之间。
    if step and best[0] < len(y):
        centers = np.array([winner[k] for k in ("a", "b", "g")])
        sizes = [margin, margin / max(z.std(), 0.2), margin / max(abs(a), abs(b), 1e-15)]
        deltas = np.power(10.0, np.floor(np.log10(sizes)) - 1)
        for _ in range(2):
            grid = np.arange(-5, 6)
            perturb = np.array(np.meshgrid(grid, grid, grid)).reshape(3, -1).T
            proposals = centers + perturb * deltas
            batch = max(1, 250000 // len(y))
            for i in range(0, len(proposals), batch):
                part = proposals[i : i + batch]
                m, s, c = part.T
                raw = (m[:, None] + s[:, None] * z) * (1 + c[:, None] * w)
                matches = (abs(transform(raw, step) - y) <= tol).sum(axis=1)
                if matches.max() <= best[0]:
                    continue
                ids = np.where(matches == matches.max())[0]
                k = ids[np.argmin(np.mean(abs(raw[ids] - y), axis=1))]
                best = (int(matches[k]), -1000, 0)
                centers = part[k]
                winner = dict(a=float(m[k]), b=float(s[k]), g=float(c[k]), step=step)
            deltas *= 0.1
    return winner


def product_fit(y, stream, start, anchor, size, precision=0.0):
    """先找第一段抽取，再在同流内寻找能解释相对残差的第二段。排除同位置和重叠。"""
    end = anchor + size
    z = stream[start : start + len(y)]
    yy, zz = y[anchor:end], z[anchor:end]
    a, b = _fit(yy, zz)
    base = a + b * zz
    if not b or np.min(abs(base)) < 0.02 * np.max(abs(base)):
        return None
    resid = yy / base - 1
    if resid.std() < 1e-9:
        return None
    rem = resid - resid.mean()
    blocks = np.lib.stride_tricks.sliding_window_view(stream, size)
    std = blocks.std(axis=1)
    corr = abs(blocks @ rem) / np.maximum(std * rem.std() * size, 1e-30)
    corr[~np.isfinite(corr)] = 0
    corr[np.abs(np.arange(len(corr)) - (start + anchor)) < size] = 0
    offset = int(corr.argmax())
    if corr[offset] < 0.78:
        return None
    gap = offset - start - anchor
    w = np.full(len(y), np.nan)
    lo = max(0, -start - gap)
    hi = min(len(y), len(stream) - start - gap)
    w[lo:hi] = stream[start + gap + lo : start + gap + hi]
    step = 0.0 if precision else step_for(yy)
    tol = tolerance(yy, precision)
    scale = max(step, tol, yy.std() * 0.000001)

    def fit(l, r, initial):
        def error(p):
            return ((p[0] + p[1] * z[l:r]) * (1 + p[2] * w[l:r]) - y[l:r]) / scale

        p = least_squares(error, initial, loss="soft_l1", f_scale=0.55, max_nfev=50).x
        keep = abs(error(p)) <= 0.85
        if keep.sum() > 8:
            p = least_squares(lambda q: error(q)[keep], p, max_nfev=30).x
        return p

    p = fit(anchor, end, [a, b, 0.0])
    error = abs((p[0] + p[1] * z) * (1 + p[2] * w) - y)
    left, right = _extent(error <= max(1.5 * scale, 0.03 * yy.std()), anchor, end)
    # 第二段与第一段不允许重叠，偶然匹配的邻格不能把两段连在一起。
    if right - left > abs(gap):
        right = min(right, left + abs(gap))
    if end > right or right - left < size or not np.all(np.isfinite(w[left:right])):
        return None
    p = fit(left, right, p)
    if abs(p[2]) < 1e-10:
        return None
    rule = _round_product(y[left:right], z[left:right], w[left:right], p, step, tol)
    rule["gap"] = gap
    return left, right, rule


def trend_fit(y, z, x, anchor, size, precision):
    """先简后繁，依次尝试一次到三次趋势。x 用原序号或原始配对轴。"""
    end = anchor + size
    step = 0.0 if precision else step_for(y[anchor:end])
    tol = tolerance(y[anchor:end], precision)
    for degree in range(1, 4):
        design = np.column_stack((np.vander(x, degree + 1, increasing=True), z))
        if not np.isfinite(design).all():
            continue
        left, right = anchor, end
        for _ in range(3):
            part = design[left:right]
            p, _, rank, _ = np.linalg.lstsq(part, y[left:right], rcond=None)
            if rank != len(p):
                break
            good = abs(design @ p - y) <= max(0.95 * step, 2 * tol)
            left, right = _extent(good, anchor, end)
        if rank != len(p) or abs(p[-1]) * z[left:right].std() < max(step, tol) * 2:
            continue
        yy = y[left:right]
        # 同时检查短十进制系数，避免把拟合丢失的末位当成例外。
        best, chosen = -1, None
        for d in (*range(10), None):
            par = np.round(p, d) if d is not None else p
            if not par[-1] or not par[-2]:
                continue
            err = abs(transform(design[left:right] @ par, step) - yy)
            count = int((err <= tol).sum())
            if count > best:
                best, chosen = count, par
        if best >= 0.85 * len(yy):
            return (
                left,
                right,
                dict(a=float(chosen[0]), b=float(chosen[-1]), step=step, poly=chosen[1:-1].tolist()),
            )
    return None
