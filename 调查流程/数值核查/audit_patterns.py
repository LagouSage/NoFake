"""成段换规则、标准化波动、乱序保留、低基数和缺失模式。候选使用原始坐标。"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from audit_common import loc
from readers import _MISSING


def _is_grid(x):
    return len(x) < 3 or np.allclose(np.diff(x), x[1] - x[0], rtol=1e-7, atol=1e-10)


def _interrupted(x, y, sequences, rtol, atol):
    """少数格被替换时，用间距 1 或 2 的重复参数提名。例外留在原位，不能并入支持数。"""
    if len(x) < 12 or len(x) > 4096:
        return
    finite = np.isfinite(x) & np.isfinite(y) & ((x != 0) | (y != 0))
    tried = set()
    for kind, z in sequences:
        for distance in (1, 2):
            same = np.isclose(z[distance:], z[:-distance], rtol=4 * rtol, atol=atol)
            for pos in np.flatnonzero(same & np.isfinite(z[:-distance])):
                if not finite[pos] or not finite[pos + distance]:
                    continue
                a = 1.0 if kind == "shift" else float(z[pos])
                b = 0.0 if kind == "scale" else float(y[pos] - a * x[pos])
                code = format(a, ".10g"), format(b, ".10g")
                if not a or code in tried or not np.isfinite([a, b]).all():
                    continue
                tried.add(code)
                if len(tried) > 64:
                    return
                delta = abs(y - (a * x + b))
                support = finite & (delta <= atol + rtol * abs(y))
                ids = np.flatnonzero(support)
                if len(ids) < 4:
                    continue
                for g in np.split(ids, np.flatnonzero(np.diff(ids) > 3) + 1):
                    if len(g) < 4:
                        continue
                    lo, hi = int(g[0]), int(g[-1]) + 1
                    if len(g) == hi - lo or len(g) < 0.7 * (hi - lo):
                        continue
                    if min(np.unique(x[g]).size, np.unique(y[g]).size) < 4 or _is_grid(x[lo:hi]):
                        continue
                    yield dict(
                        kind=kind,
                        a=a,
                        b=b,
                        start=lo,
                        stop=hi,
                        n=len(g),
                        max_error=float(delta[g].max()),
                        exceptions=(np.flatnonzero(~support[lo:hi]) + lo).tolist(),
                    )


def segments(x, y, rtol, atol):
    """从相邻差、商和局部斜率取种子，按实际 y 容差复查连续段。每段至少四种实值。"""
    if len(x) < 8:
        return []
    with np.errstate(all="ignore"):
        ratio = y / x
        slope = np.diff(y) / np.diff(x)
        sequences = [("shift", y - x), ("scale", ratio), ("affine", slope)]
        proposed = []
        for kind, coeff in sequences:
            # 平移量很小时不能以平移量的相对误差代替原量纲的容差。
            if kind == "shift":
                same = np.abs(np.diff(coeff)) <= 2 * atol + rtol * (abs(y[:-1]) + abs(y[1:]))
            else:
                same = np.isclose(coeff[1:], coeff[:-1], rtol=rtol * 4, atol=atol)
            same &= np.isfinite(coeff[1:]) & np.isfinite(coeff[:-1])
            edges = np.flatnonzero(np.diff(np.r_[False, same, False]))
            for l, r in zip(edges[::2], edges[1::2]):
                k = int(l)
                end = int(r) + (2 if kind == "affine" else 1)
                if end - k < 4:
                    continue
                xs, ys = x[k:end], y[k:end]
                if min(np.unique(xs).size, np.unique(ys).size) < 4 or _is_grid(xs):
                    continue
                a = 1.0 if kind == "shift" else float(np.median(coeff[k : r + 1]))
                b = 0.0 if kind == "scale" else float(np.median(ys - a * xs))
                if not a or not np.isfinite([a, b]).all():
                    continue
                err = abs(ys - (xs * a + b))
                if np.all(err <= atol + rtol * abs(ys)):
                    zero = (xs == 0) & (ys == 0)
                    used = int((~zero).sum())
                    if used < 4 or min(np.unique(xs[~zero]).size, np.unique(ys[~zero]).size) < 4:
                        continue
                    proposed.append(
                        dict(
                            kind=kind,
                            a=a,
                            b=b,
                            start=k,
                            stop=end,
                            n=used,
                            max_error=float(err.max()),
                            exceptions=(np.flatnonzero(zero) + k).tolist(),
                        )
                    )
        proposed.extend(_interrupted(x, y, sequences, rtol, atol))
    # 相邻的两个仿射段可能共用一个边界点。仅取不交叠、参数确实不同的区段。
    out = []
    for p in sorted(
        proposed, key=lambda t: (-t["n"], ("shift", "scale", "affine").index(t["kind"]), t["start"])
    ):
        if any(p["stop"] > q["start"] and p["start"] < q["stop"] for q in out):
            continue
        out.append(p)
    out.sort(key=lambda t: t["start"])
    if len(out) < 2 or sum(p["n"] for p in out) < max(8, 0.6 * len(x)):
        return []
    if all(np.allclose([p["a"], p["b"]], [out[0]["a"], out[0]["b"]], rtol=rtol, atol=atol) for p in out):
        return []
    return out


def _affine_after_edits(x, y, sx, sy, rtol, atol, support=0.8):
    """排序后相邻三个不同值的间距比不随仿射改变。只用它提名，最后回原格一对一消耗。"""
    n = max(len(sx), len(sy))
    if n < 10 or n > 30000 or min(len(sx), len(sy)) < support * n:
        return

    def features(data):
        unique = np.unique(data)
        with np.errstate(all="ignore"):
            ratio = np.diff(unique)[:-1] / (unique[2:] - unique[:-2])
        return unique, ratio

    u, rx = features(x[sx])
    v, ry = features(y[sy])
    if not (np.isfinite(rx).all() and np.isfinite(ry).all()):
        return
    order = np.argsort(ry, kind="stable")
    sorted_ry = ry[order]
    tried = set()
    best = None
    for sign in (1, -1):
        wanted = rx if sign == 1 else 1 - rx
        pos = np.searchsorted(sorted_ry, wanted)
        high = np.minimum(len(ry) - 1, pos)
        low = np.maximum(0, pos - 1)
        j = order[np.where(abs(sorted_ry[low] - wanted) < abs(sorted_ry[high] - wanted), low, high)]
        diff = abs(ry[j] - wanted)
        ids = np.flatnonzero(diff <= max(1e-10, min(1e-4, rtol * 20)))
        if not len(ids):
            continue
        # 小误差且锚点跨度大的先复核，限制高频比值造成的试算量。
        span = u[ids + 2] - u[ids]
        ranking = np.lexsort((-span, np.round(diff[ids], 10)))
        target = sy if sign == 1 else sy[::-1]
        for i in ids[ranking[:16]]:
            k = j[i]
            a = sign * float((v[k + 2] - v[k]) / (u[i + 2] - u[i]))
            b = float(v[k if sign == 1 else k + 2] - a * u[i])
            key = (format(a, ".10g"), format(b, ".10g"))
            if key in tried or not a or not np.isfinite([a, b]).all():
                continue
            tried.add(key)
            pred = a * x[sx] + b
            # 先比较所有预测落入的值域，避免对不相交的大表逐条展开。
            if n > 256:
                t = np.searchsorted(y[sy], pred)
                right = y[sy[np.minimum(len(sy) - 1, t)]]
                left = y[sy[np.maximum(0, t - 1)]]
                ok = (abs(left - pred) <= atol + rtol * abs(left)) | (
                    abs(right - pred) <= atol + rtol * abs(right)
                )
                if ok.sum() < support * n:
                    continue
            p = q = 0
            mapping = []
            while p < len(sx) and q < len(target):
                if len(mapping) + min(len(sx) - p, len(target) - q) < support * n:
                    break
                actual = y[target[q]]
                if abs(actual - pred[p]) <= atol + rtol * abs(actual):
                    mapping.append((int(sx[p]), int(target[q])))
                    p += 1
                    q += 1
                elif sign * (actual - pred[p]) > 0:
                    p += 1
                else:
                    q += 1
            if len(mapping) >= support * n and (best is None or len(mapping) > len(best[2])):
                best = a, b, sorted(mapping)
                if len(mapping) == min(len(sx), len(sy)):
                    return best
    return best


def permuted(x, y, rtol, atol):
    """先求非零存值多重集的交，再查全序完全打乱的正负仿射。不得跨样本认定来源。"""
    ix = np.flatnonzero(np.isfinite(x) & (x != 0))
    iy = np.flatnonzero(np.isfinite(y) & (y != 0))
    n = max(len(ix), len(iy))
    if min(len(ix), len(iy)) < 8 or min(len(ix), len(iy)) < n * 0.7:
        return
    sx, sy = ix[np.argsort(x[ix], kind="stable")], iy[np.argsort(y[iy], kind="stable")]
    if min(np.unique(x[sx]).size, np.unique(y[sy]).size) < max(7, 0.6 * n):
        return
    if _is_grid(x[sx]) or _is_grid(y[sy]):
        return
    # 重复值按原序消耗次数。不能重复使用一个目标格。
    positions = defaultdict(list)
    for j in iy[::-1]:
        positions[y[j]].append(int(j))
    pairs = [(int(i), positions[x[i]].pop()) for i in ix if positions[x[i]]]
    a, b = 1.0, 0.0
    if len(pairs) < max(7, n * 0.75):
        for target in (sy, sy[::-1]) if len(sx) == len(sy) else ():
            u, v = x[sx], y[target]
            if u[-1] == u[0]:
                return
            a = float((v[-1] - v[0]) / (u[-1] - u[0]))
            b = float(v[0] - a * u[0])
            ok = abs(v - (u * a + b)) <= atol + rtol * abs(v)
            if a and np.isfinite([a, b]).all() and ok.sum() >= max(7, 0.9 * n):
                pairs = sorted((int(i), int(j)) for i, j in zip(sx[ok], target[ok]))
                break
        else:
            # 长且精度足够的连续数列，允许更多例外，按较低等级交回。
            rich = n >= 20 and all(
                np.unique(z).size >= 0.8 * n
                and np.count_nonzero(np.diff(z) > 8 * (atol + rtol * abs(z[1:]))) >= 0.75 * n
                for z in (x[sx], y[sy])
            )
            robust = _affine_after_edits(x, y, sx, sy, rtol, atol, 0.7 if rich else 0.8)
            if robust is None:
                return
            a, b, pairs = robust
    delta = np.array([j - i for i, j in pairs])
    if (
        len(set(x[i] for i, j in pairs)) < 7
        or len(set(delta)) < 3
        or np.count_nonzero(delta) < max(3, n * 0.2)
    ):
        return
    return a, b, pairs, ix, iy


def residual(x, y, width=None):
    """逐块去均值和尺度。附线性去趋势比较，防止相同大趋势掩盖波动差异。"""
    if len(x) < 12 or len(x) != len(y):
        return
    width = width or len(x)
    if width < 4 or len(x) % width:
        return
    u = x.reshape(-1, width)
    v = y.reshape(-1, width)
    valid = np.isfinite(u) & np.isfinite(v)
    full = valid.all(axis=1)
    if not full.any() or full.sum() * width < 12:
        return
    u, v = u[full], v[full]
    if min(np.unique(u).size, np.unique(v).size) < 7:
        return
    # 顺序坐标固定。线性去趋势仅在长段使用，避免短段拟合自由度过多。
    z = np.arange(width, dtype=float) - (width - 1) / 2
    secondary = None
    for detrend in [False, True] if width >= 12 else [False]:
        aa = u - u.mean(axis=1, keepdims=True)
        bb = v - v.mean(axis=1, keepdims=True)
        if detrend:
            aa -= ((aa @ z) / (z @ z))[:, None] * z
            bb -= ((bb @ z) / (z @ z))[:, None] * z
        p = np.sqrt(np.mean(aa * aa, axis=1))
        q = np.sqrt(np.mean(bb * bb, axis=1))
        if np.any(p <= 1e-11 * np.maximum(abs(u).max(axis=1), 1e-15)) or np.any(
            q <= 1e-11 * np.maximum(abs(v).max(axis=1), 1e-15)
        ):
            continue
        a, b = aa / p[:, None], bb / q[:, None]
        r = float(np.mean(a * b))
        rms = float(np.sqrt(np.mean((b - np.sign(r) * a) ** 2)))
        if rms <= 0.1 and not _is_grid(u.ravel()):
            weak = rms > 0.025
            # 对幅度更小的共同波动，要求较多独立对比及明显的块内变化，防止缓慢趋势造成误判。
            contrast = len(a) * (width - 2 - int(detrend))
            roughness = min(float(np.mean(np.diff(t, axis=1) ** 2)) for t in (a, b))
            if weak and (a.size < 24 or contrast < 16 or roughness < 0.6):
                continue
            # 大幅爬升的两条曲线即使噪声完全独立，整体相关也会接近 1。
            # 二阶差分只在块内求，另看多数局部变化，不让少数大幅变化压住其余读数。
            du = np.diff(a, n=2, axis=1)
            dv = np.sign(r) * np.diff(b, n=2, axis=1)
            size = np.maximum(abs(du), abs(dv))
            use = size > 1e-9
            if np.count_nonzero(use) < max(4, size.size // 2):
                continue
            local = abs(du[use] - dv[use]) / size[use]
            similar = int(np.count_nonzero(local <= 0.25))
            if similar < 0.75 * len(local):
                continue
            fit = dict(
                width=width,
                detrend=detrend,
                correlation=r,
                rms=rms,
                grade="weak" if weak else "close",
                contrast=contrast,
                roughness=roughness,
                curvature_similar=similar,
                curvature_valid=len(local),
                curvature_median=float(np.median(local)),
                note="去均值、按块标准化并核块内二阶差分。先排除共同曲线、归一化及衍生变量。",
                complete_blocks=np.flatnonzero(full),
                scales=(q / p),
                zx=a.ravel(),
                zy=b.ravel(),
            )
            if not weak:
                return fit
            if secondary is None or rms < secondary["rms"]:
                secondary = fit
    return secondary


def _tokens(area, j, indices):
    def token(i):
        v = area.values[i, j]
        if np.isfinite(v):
            return float(v)
        raw = area.value(int(i), j)
        if raw is None and area.formula(int(i), j):
            return ("uncached",)
        t = "" if raw is None else str(raw).strip().casefold()
        if not t or t in _MISSING:
            return None
        return t

    return [token(i) for i in indices]


def keyed(audit, a, b, j, k, ix, iy):
    """仅在同一编码体系的唯一键上比较；不把缺失码当作实测类别。"""
    if len(ix) < 20:
        return
    u, v = _tokens(a, j, ix), _tokens(b, k, iy)
    src = [loc(a), loc(b)]
    common = [
        i for i, (s, t) in enumerate(zip(u, v)) if not isinstance(s, tuple) and not isinstance(t, tuple)
    ]
    if len(common) < 20:
        return
    n = len(common)
    missing_x = {i for i in common if u[i] is None}
    missing_y = {i for i in common if v[i] is None}
    m = len(missing_x & missing_y)
    expected = len(missing_x) * len(missing_y) / n

    def records(ids):
        return [[a.cell(int(ix[i]), j), b.cell(int(iy[i]), k), u[i], v[i]] for i in ids]

    name = a.cell(int(ix[0]), j) + " ↔ " + b.cell(int(iy[0]), k)
    if m >= 4 and m >= 3 * expected and m >= 0.75 * len(missing_x | missing_y):
        paired = [i for i in common if i not in missing_x and i not in missing_y]
        shared = [i for i in paired if u[i] == v[i] and u[i] != 0]
        audit.add(
            "missing_pattern",
            f"{name} 按唯一键共同缺失 {m}/{n}",
            src,
            dict(
                n=n,
                left_missing=len(missing_x),
                right_missing=len(missing_y),
                shared=m,
                expected_independent=expected,
                key_space=a.key_space,
                matched_keys=len(ix),
                mask=records(sorted(missing_x | missing_y)),
                comparable=len(paired),
                cooccurring_equal=len(shared),
                cooccurring_values=records(shared),
                note="按边际频数的独立参照，须排除同批检测、跳题和共同填补。",
            ),
            state="review",
            weight=n,
        )
    valid = [i for i in common if i not in missing_x and i not in missing_y]
    if len(valid) < 20:
        return
    cx, cy = Counter(u[i] for i in valid), Counter(v[i] for i in valid)
    if not (
        2 <= len(cx) <= 4
        and 2 <= len(cy) <= 4
        and min(len(valid) - max(cx.values()), len(valid) - max(cy.values())) >= 4
    ):
        return
    labels1, labels2 = list(cx), list(cy)
    table = np.zeros((len(cx), len(cy)), int)
    for i in valid:
        table[labels1.index(u[i]), labels2.index(v[i])] += 1
    ii, jj = linear_sum_assignment(-table)
    hits = int(table[ii, jj].sum())
    chance = float(sum(cx[labels1[i]] * cy[labels2[j]] for i, j in zip(ii, jj)) / len(valid))
    if hits >= 0.9 * len(valid) and hits - chance >= 4:
        mapping = [[labels1[i], labels2[j]] for i, j in zip(ii, jj)]
        audit.add(
            "categorical",
            f"{name} 类别一一映射 {hits}/{len(valid)}",
            src,
            dict(
                matches=hits,
                valid=len(valid),
                expected_fixed_mapping=chance,
                table=table,
                mapping=mapping,
                labels=[labels1, labels2],
                matched_keys=len(ix),
                key_space=a.key_space,
                unmatched=[len(a.values) - len(ix), len(b.values) - len(iy)],
                cells=records(common),
                note="类别映射经过择优，边际参照不是 P 值。核相同标签、互补编码及共同来源。",
            ),
            weight=n,
            state="review",
        )


def joint(audit, a, b, limit):
    """跨原序及乱序找多变量一致记录。以多个字段联合提名，排除共同零及多解行。"""
    if a.fields and b.fields:
        names = sorted(a.fields.keys() & b.fields.keys())
        cols = [(a.fields[k], b.fields[k]) for k in names]
    else:
        names = []
        cols = [(j, j) for j in range(min(len(a.columns), len(b.columns)))]
    if len(cols) < 3 or min(len(a.values), len(b.values)) < 4:
        return
    if (len(a.values) + len(b.values)) * len(cols) > limit:
        audit.problem(
            "joint",
            "联合记录超过本轮格数，请缩小对应字段范围 " + a.source["range"] + " / " + b.source["range"],
        )
        return
    x = a.values[:, [i for i, j in cols]]
    y = b.values[:, [j for i, j in cols]]
    # 罕见与常见值都可投票，对重复率过高的单字段仅在整行复算时使用。
    votes = Counter()
    postings = 0
    skipped = 0
    for c in range(len(cols)):
        left, right = defaultdict(list), defaultdict(list)
        for arr, idx in ((x, left), (y, right)):
            for i in np.flatnonzero(np.isfinite(arr[:, c]) & (arr[:, c] != 0)):
                idx[arr[i, c]].append(int(i))
        for value in sorted(left.keys() & right.keys()):
            n = len(left[value]) * len(right[value])
            if n > 256 or postings + n > limit:
                skipped += n
                continue
            postings += n
            for i in left[value]:
                for j in right[value]:
                    if a is not b or i < j:
                        votes[i, j] += 1
    matches = []
    for (i, j), v in votes.items():
        if v < 2:
            continue
        ok = np.isfinite(x[i]) & np.isfinite(y[j]) & ((x[i] != 0) | (y[j] != 0))
        eq = ok & (x[i] == y[j])
        if eq.sum() >= 3 and eq.sum() >= 0.75 * ok.sum() and len(np.unique(x[i][eq])) >= 2:
            matches.append((i, j, int(eq.sum()), int(ok.sum())))
    if skipped:
        audit.log(
            "joint_bucket",
            "值对",
            postings + skipped,
            postings,
            reason="高频值或联合投票触限",
            scope=[loc(a), loc(b)],
        )
    lcount = Counter(i for i, j, _, _ in matches)
    rcount = Counter(j for i, j, _, _ in matches)
    if a is b:
        lcount = rcount = lcount + rcount
    chosen = sorted(t for t in matches if lcount[t[0]] == 1 and rcount[t[1]] == 1)
    if len(chosen) < 3 or sum(n for i, j, n, m in chosen) < 12:
        return
    if len(chosen) * len(cols) > audit.cells:
        audit.problem("joint", "联合复核明细过多，缩小字段范围")
        return
    records = []
    for i, j, n, m in chosen:
        records.append(
            dict(
                x_row=a.first + i,
                y_row=b.first + j,
                hits=n,
                valid=m,
                cells=[
                    [
                        a.cell(i, s),
                        b.cell(j, t),
                        a.value(i, s),
                        b.value(j, t),
                        "missing"
                        if not np.isfinite(x[i, k]) or not np.isfinite(y[j, k])
                        else "both_zero"
                        if x[i, k] == y[j, k] == 0
                        else "match"
                        if x[i, k] == y[j, k]
                        else "exception",
                    ]
                    for k, (s, t) in enumerate(cols)
                ],
            )
        )
    audit.add(
        "joint",
        f"联合记录有 {len(chosen)} 对单一对应，按{'字段' if names else '相对列位'}复核",
        [loc(a), loc(b)],
        dict(
            matches=records,
            ambiguous=len(matches) - len(chosen),
            fields=names,
            hits=sum(v for _, _, v, _ in chosen),
            valid=sum(v for _, _, _, v in chosen),
            thresholds="至少三字段原值相同，非共同零，占可比字段至少 75%",
        ),
        weight=len(chosen) * len(cols),
    )
