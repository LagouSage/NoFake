"""把按存值推测的舍入网格用于乱序仿射复核，保留一一原格及未解释位置。"""

from __future__ import annotations

import numpy as np

from audit_formulas import decimal_step
from audit_patterns import _affine_after_edits, _is_grid


def feasible(u, v, step):
    """求所有开放舍入窗的共同斜率区间，再锁定一个内部截距。最多 512 项。"""
    x, y = np.asarray(u, float), np.asarray(v, float)
    # 每一对的差允许相差一个整步长，不能用单点各自挑选的系数。
    i, j = np.triu_indices(len(x), k=1)
    dx = x[j] - x[i]
    dy = y[j] - y[i]
    same = dx == 0
    if np.any(abs(dy[same]) >= step) or same.all():
        return
    p = (dy[~same] - step) / dx[~same]
    q = (dy[~same] + step) / dx[~same]
    lo = np.maximum.reduce(np.minimum(p, q))
    hi = np.minimum.reduce(np.maximum(p, q))
    if not (np.isfinite([lo, hi]).all() and lo < hi and lo * hi > 0):
        return
    a = 0.5 * (lo + hi)
    delta = y - a * x
    left = delta.max() - step * 0.5
    right = delta.min() + step * 0.5
    if not left < right:
        return
    b = (left + right) * 0.5
    residue = y - (a * x + b)
    guard = 16 * np.spacing(np.maximum(abs(y), abs(a * x) + abs(b)))
    if np.any(abs(residue) + guard >= 0.5 * step):
        return
    return dict(a=a, b=b, slope_open=[lo, hi], intercept_at_a=[left, right], max_error=max(abs(residue)))


def _refine(x, y, sx, sy, step, proposal, check):
    """用初始配对锁定一个共同开区间，再把未配对的原格逐对放回。新增匹配须通过全组复算。"""
    _, _, pairs = proposal
    i, j = np.asarray(pairs, int).T
    # 宽窗提名时偶尔纳入一个偶合。仅在原提名内剔除最大偏差，保留双方未配对位置。
    minimum = max(12, 0.8 * max(len(sx), len(sy)))
    discarded = []
    result = check(i, j, "spacing")
    for _ in range(4):
        if result or len(i) - 1 < minimum:
            break
        u, v = x[i], y[j]
        center = u - u.mean()
        if center @ center <= 0:
            break
        error = abs(v - v.mean() - (center @ (v - v.mean())) / (center @ center) * center)
        k = int(np.argmax(error))
        discarded.append([int(i[k]), int(j[k])])
        i, j = np.delete(i, k), np.delete(j, k)
        result = check(i, j, "spacing")
    if not result:
        return
    start = len(i)
    for _ in range(3):
        left = sx[~np.isin(sx, i)]
        right = sy[~np.isin(sy, j)]
        if not len(left) or not len(right):
            break
        # 先查与当前预测最近的未配对位置。支持集合只能扩大，不能重复使用一格。
        distance = abs((x[left] * result["a"] + result["b"])[:, None] - y[right])
        a, b = np.where(distance <= 1.5 * step)
        if not len(a):
            break
        old = len(i)
        for idx in np.argsort(distance[a, b], kind="stable")[:32]:
            u, v = left[a[idx]], right[b[idx]]
            if u in i or v in j:
                continue
            p, q = np.append(i, u), np.append(j, v)
            updated = check(p, q, "spacing_refit")
            if updated:
                i, j, result = p, q, updated
        if len(i) == old:
            break
    result.update(initial=len(pairs), dropped_proposal=discarded, added=len(i) - start)
    return result


def shuffled_rounding(x, y, stats):
    """先试等长排序两种方向，再以局部间距比提名乱序中混入替换的情形。"""
    ix = np.flatnonzero(np.isfinite(x) & (x != 0))
    iy = np.flatnonzero(np.isfinite(y) & (y != 0))
    n = max(len(ix), len(iy))
    if min(len(ix), len(iy)) < max(12, 0.8 * n) or n > 512:
        return
    step = decimal_step(y[iy])
    if not step or step > np.ptp(y[iy]) / max(1000, 12 * n):
        return
    sx = ix[np.argsort(x[ix], kind="stable")]
    sy = iy[np.argsort(y[iy], kind="stable")]
    u, v = x[sx], y[sy]
    if min(np.unique(u).size, np.unique(v).size) < max(10, 0.8 * n) or _is_grid(u) or _is_grid(v):
        return
    stats["rounded_permutation"] += 1

    def check(i, j, source):
        if len(i) < max(12, 0.8 * n) or len(set(j - i)) < 3 or np.count_nonzero(j - i) < max(3, n * 0.2):
            return
        uu, vv = x[i], y[j]
        if min(np.unique(uu).size, np.unique(vv).size) < max(10, 0.75 * n):
            return
        fit = feasible(uu, vv, step)
        if fit is None:
            return
        # 相同读数或等间距序号上制造的非唯一匹配已有常规分支处理。
        if np.count_nonzero(abs(vv - uu) > step * 0.5) < 3:
            return
        return dict(fit, step=step, search=source, pairs=sorted(zip(i, j)), left=ix, right=iy)

    if len(sx) == len(sy):
        for target in (sy, sy[::-1]):
            vv = y[target]
            expected = vv[0] + (u - u[0]) * (vv[-1] - vv[0]) / (u[-1] - u[0])
            if np.max(abs(vv - expected)) <= step * 1.000001:
                result = check(sx, target, "sorted")
                if result:
                    return result
    # 宽窗只作提名。最终仍要让全部报告的原格使用同一对参数，均严格落在半步内。
    proposal = _affine_after_edits(x, y, sx, sy, 5e-6, step * 3)
    if proposal:
        return _refine(x, y, sx, sy, step, proposal, check)


def scan(audit, x, y, cx, cy, sources, stats):
    if min(len(x), len(y)) < 12:
        return
    if max(len(x), len(y)) > 512:
        stats["rounded_permutation_length_excluded"] += 1
        return
    for u, v, cu, cv, src in ((x, y, cx, cy, sources), (y, x, cy, cx, sources[::-1])):
        with np.errstate(all="ignore"):
            f = shuffled_rounding(u, v, stats)
        if not f:
            continue
        pairs = f.pop("pairs")
        left, right = f.pop("left"), f.pop("right")
        a, b = f["a"], f["b"]
        ii, jj = {i for i, j in pairs}, {j for i, j in pairs}
        f.update(
            matched=len(pairs),
            initial_exclusions=[[cu[i], cv[j]] for i, j in f.pop("dropped_proposal", [])],
            valid=[len(left), len(right)],
            left_only=[[cu[i], u[i]] for i in left if i not in ii],
            right_only=[[cv[j], v[j]] for j in right if j not in jj],
            cells=[[cu[i], cv[j], u[i], v[j], a * u[i] + b, v[j] - (a * u[i] + b)] for i, j in pairs],
            note="排序或间距比提名，按存值推测网格。斜率和截距均可多解，半步边界不计。须核原始精度、舍入和对象身份。",
        )
        audit.add(
            "rounded_permutation",
            f"{cu[0]} ↔ {cv[0]} 乱序仿射按 {f['step']:g} 舍入后符合 {len(pairs)}/{len(left)}、{len(pairs)}/{len(right)}",
            src,
            f,
            state="review",
            weight=len(u) + len(v),
        )
        break
