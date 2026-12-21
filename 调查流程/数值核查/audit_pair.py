"""同表、跨表与跨篇的增强扫描。区分原序、唯一键、乱序和假设舍入。"""

from collections import Counter
from fractions import Fraction as F

import numpy as np

import chains
import rounded
from audit_common import limited_pairs, loc, number, separate, vector
from audit_formulas import decimal_step
from audit_patterns import joint, keyed, permuted, residual, segments
from audit_reordered import scan as scan_reordered


def rounding(x, y, step, kind, minimum, manual=False):
    """先用浮点端点提名，再用十进制最短表示的有理数复算。半步边界另列。"""
    good = np.isfinite(x) & np.isfinite(y) & ((x != 0) | (y != 0))
    if kind == "scale":
        good &= x != 0
    idx = np.flatnonzero(good)
    if len(idx) < minimum:
        return
    u, v = x[idx], y[idx]
    if not manual:
        if min(np.unique(u).size, np.unique(v).size) < 6 or np.ptp(v) < 8 * step:
            return
        if np.max(abs(v / step - np.rint(v / step))) > 1e-6:
            return
        center, half = (
            (v - u, np.full(len(u), 0.5 * step)) if kind == "shift" else (v / u, step * 0.5 / abs(u))
        )
        lower, upper = np.sort(center - half), np.sort(center + half)
        votes = np.arange(1, len(idx) + 1) - np.searchsorted(upper, lower, side="left")
        if votes.max() < max(minimum, 0.7 * len(idx)):
            return
        if np.ptp(center) < 1e-12 or np.allclose(u, v, rtol=1e-10, atol=1e-12):
            return
    q = F(str(step))
    numbers = [(F(str(float(p))), F(str(float(r)))) for p, r in zip(u, v)]
    bounds = [rounded.interval(kind, p, r, q) for p, r in numbers]
    fit = rounded.solve(bounds)
    key = fit["coefficient"]
    if kind == "scale" and not key:
        return
    states = []
    for (p, r), (lo, hi) in zip(numbers, bounds):
        pred = p + key if kind == "shift" else p * key
        state = (
            "off_grid"
            if (r / q).denominator != 1
            else "boundary"
            if key in (lo, hi)
            else "match"
            if lo < key < hi
            else "exception"
        )
        states.append((float(pred), float(r - pred), state))
    k = sum(s == "match" for p, e, s in states)
    if not manual and (
        k < max(minimum, 0.7 * len(idx))
        or sum(s == "match" and abs(e) > 1e-8 * step for p, e, s in states) < 3
    ):
        return
    return dict(
        kind=kind,
        step=step,
        coefficient=float(key),
        fraction=str(key),
        interval=[str(t) for t in fit["selected"]],
        ties=len(fit["open_intervals"]),
        closed_upper=fit["closed_upper"],
        support=k,
        valid=len(idx),
        skipped=len(x) - len(idx),
        max_error=max((abs(e) for p, e, s in states if s == "match"), default=None),
        index=idx,
        rows=states,
    )


def rounded_pair(audit, x, y, cx, cy, sources, step, manual=False, mode="order"):
    if len(x) != len(y):
        raise ValueError("舍入专项的两组长度不一致")
    step = number(step, "舍入步长", minimum=1e-15)
    found = 0
    for kind in ("shift", "scale"):
        fit = rounding(x, y, step, kind, 4 if manual else 8, manual)
        if fit is None:
            continue
        hits, n = fit["support"], fit["valid"]
        fit["mode"] = mode
        fit["assumed"] = not manual
        bypos = dict(zip(fit.pop("index"), fit.pop("rows")))
        fit["cells"] = [
            [cx[i], cy[i], x[i], y[i], *bypos.get(i, (None, None, "unavailable"))] for i in range(len(x))
        ]
        symbol = "+" if kind == "shift" else "×"
        fit["note"] = (
            "探索性共同参数区间，非唯一；半步边界不计。按读入数值初核，重要命中用 rounded.py 回 XML 复算。"
        )
        title = f"{cx[0]}…{cx[-1]} {symbol} {fit['coefficient']:.9g} 按 {step:g} 舍入 → {cy[0]}…{cy[-1]}，{hits}/{n}"
        audit.add(
            "rounded",
            title,
            sources,
            fit,
            state="candidate" if hits >= max(4, 0.7 * n) else "review",
            weight=len(x),
            manual=manual,
        )
        found += 1
    return found


def gap_path(audit, x, y, cx, cy, sources, a, b, manual=False):
    """在预定规则下允许少量行号变化。自动提名先用有限位十进制，回报每对原值残差。"""
    if not a:
        raise ValueError("跳行核查需要非零斜率")
    # 行号不压缩。用近似键找路径，任何超过原容差的格均另记。
    pred = x * a + b

    def code(v):
        return format(float(v), ".10g") if np.isfinite(v) else None

    p = [code(v) if not (x[i] == 0 and b == 0) else None for i, v in enumerate(pred)]
    t = [code(v) for v in y]
    cnt = Counter(k for k in t if k is not None)
    if sum(cnt[j] for j in p) > min(450000, audit.cells):
        audit.problem("chains", f"高频值候选过多，按组分段或用 chains.py 复查 {cx[0]} / {cy[0]}")
        return
    score, path = chains.best_path(p, t)
    if not path:
        return
    errors = [(i, j, y[j] - pred[i]) for i, j in path]
    ok = [abs(e) <= audit.opt["atol"] + audit.opt["rtol"] * abs(y[j]) for i, j, e in errors]
    if not manual and (
        sum(ok) < 8
        or len(set(j - i for i, j in path)) < 2
        or len(set(x[i] for i, j in path)) < 6
        or not all(ok)
    ):
        return

    def span(z, coords, side):
        locs = {p[side] for p in path}
        return dict(
            total=len(z),
            width=max(locs) - min(locs) + 1,
            skipped=[[coords[i], z[i]] for i in range(min(locs), max(locs) + 1) if i not in locs],
        )

    result = dict(
        a=a,
        b=b,
        score=score,
        hits=int(sum(ok)),
        valid=len(path),
        left=span(x, cx, 0),
        right=span(y, cy, 1),
        cells=[
            [cx[i], cy[j], x[i], y[j], pred[i], e, "match" if good else "exception"]
            for (i, j, e), good in zip(errors, ok)
        ],
        note="按 10 位有效数字提名同序路径，保留全跨度及跳过项。须核原格及分层重排。",
    )
    audit.add(
        "chains",
        f"{cx[path[0][0]]} ↔ {cy[path[0][1]]} 跳行路径有 {sum(ok)}/{len(path)} 对符合",
        sources,
        result,
        weight=len(path),
        manual=manual,
    )


def _series(audit, x, y, cx, cy, src, mode, stats):
    """舍入按两个方向单独检测。分段及波动比较需要相同位置的有效配对。"""
    n = min(len(x), len(y))
    if n < 8:
        return
    if mode == "order":
        stats["permutation"] += 1
        if max(len(x), len(y)) > 30000:
            stats["permutation_edit_length_excluded"] += 1
        p = permuted(x, y, audit.opt["rtol"], audit.opt["atol"])
        if p:
            a, b, pairs, ix, iy = p
            u, v = {i for i, j in pairs}, {j for i, j in pairs}
            result = dict(
                a=a,
                b=b,
                matched=len(pairs),
                valid=[len(ix), len(iy)],
                left_only=[[cx[i], x[i]] for i in ix if i not in u],
                right_only=[[cy[j], y[j]] for j in iy if j not in v],
                cells=[[cx[i], cy[j], x[i], y[j], a * x[i] + b, y[j] - (a * x[i] + b)] for i, j in pairs],
                note="同值按出现次数消耗，不用零和缺失定参。择优比较同值、排序端点和三点间距比提名。集合对应不能确定患者身份。",
            )
            audit.add(
                "permutation",
                f"{cx[0]} ↔ {cy[0]} 乱序对应 {len(pairs)}/{len(ix)}、{len(pairs)}/{len(iy)}",
                src,
                result,
                weight=len(x) + len(y),
                state="review" if len(pairs) < 0.8 * max(len(ix), len(iy)) else "candidate",
            )
        else:
            scan_reordered(audit, x, y, cx, cy, src, stats)
    x, y, cx, cy = x[:n], y[:n], cx[:n], cy[:n]
    good = np.isfinite(x) & np.isfinite(y)
    if good.sum() < 8:
        return
    xx, yy = x[good], y[good]
    if min(np.unique(xx).size, np.unique(yy).size) < 5:
        return
    stats["segments"] += 1
    regions = segments(x, y, audit.opt["rtol"], audit.opt["atol"])
    if regions:
        cells = [[cx[i], cy[i], x[i], y[i], None, None, "outside"] for i in range(n)]
        for j, s in enumerate(regions, 1):
            for i in range(s["start"], s["stop"]):
                value = x[i] * s["a"] + s["b"]
                status = f"exception {j}" if i in s.get("exceptions", []) else j
                if x[i] == y[i] == 0:
                    status = "both_zero"
                elif not good[i]:
                    status = "unavailable"
                cells[i][4:] = [value, y[i] - value, status]
        support = sum(r["n"] for r in regions)
        audit.add(
            "segments",
            f"{cx[0]} ↔ {cy[0]} 有 {len(regions)} 段不同固定规则，符合 {support}/{n} 位",
            src,
            dict(mode=mode, regions=regions, cells=cells, valid=int(good.sum()), matched=support),
            weight=n,
        )
    if n >= 12 and good.all():
        spans = [n] + [w for w in (4, 5, 6, 8, 10, 12, 16, 20) if w * 2 <= n and n % w == 0]
        desc = None
        used = []
        for width in spans:
            stats["residual"] += 1
            used.append(width)
            fit = residual(x, y, width)
            if fit and (desc is None or fit["rms"] < desc["rms"]):
                desc = fit
                if fit["grade"] == "close":
                    break
        if desc:
            zx, zy = desc.pop("zx"), desc.pop("zy")
            desc.update(
                mode=mode, attempted=used, cells=[[cx[i], cy[i], x[i], y[i], zx[i], zy[i]] for i in range(n)]
            )
            audit.add(
                "residual",
                f"{cx[0]} ↔ {cy[0]} 标准化波动 RMS {desc['rms']:.4g}，块宽 {desc['width']}，n={n}",
                src,
                desc,
                state="weak" if desc["grade"] == "weak" else "review",
                weight=n,
            )
    # 先从存值估精度，再求共同区间，不要求常规检测预先给出命中。
    for u, v, cu, cv, ss in [(x, y, cx, cy, src), (y, x, cy, cx, src[::-1])]:
        step = decimal_step(v)
        if step is None:
            continue
        grid = u[good] / step
        if np.count_nonzero(abs(grid - np.rint(grid)) > 1e-6) < 3:
            continue
        stats["rounded"] += 1
        rounded_pair(audit, u, v, cu, cv, ss, step, mode=mode)


def compare_pair(audit, a, b, index, quota, cells):
    if a is not b and not separate(a, b):
        audit.problem("pair", f"区域对 {index} 同源或重叠，先核共享或重新划区")
        return
    if min(len(a.columns), len(b.columns)) >= 3 and min(len(a.values), len(b.values)) >= 4:
        need = a.values.size + b.values.size
        fields = (
            len(a.fields.keys() & b.fields.keys())
            if a.fields and b.fields
            else min(len(a.columns), len(b.columns))
        )
        grid = (len(a.values) + len(b.values)) * fields
        if fields < 3:
            audit.log("joint", "表对", 1, 0, scope=index, reason="同名对应字段不足三列", fields=fields)
        elif grid > min(500000, audit.cells):
            audit.log("joint", "表对", 1, 0, scope=index, reason="联合索引过大，请按字段分区", fields=fields)
        elif audit.used["joint"] + need <= audit.cells:
            audit.used["joint"] += need
            joint(audit, a, b, min(500000, audit.cells))
            audit.log("joint", "表对", 1, 1, scope=index, fields=fields)
        else:
            audit.log("joint", "表对", 1, 0, scope=index, reason="联合记录格数触限")
    src = [loc(a), loc(b)]
    # 样本键只对唯一同库编码开放。按键路径保留原始行号。
    shared = a.key_space and a.key_space == b.key_space
    keys = [k for k in a.keys if k in b.keys] if shared else []
    ix = np.asarray([a.keys[k] for k in keys], int)
    iy = np.asarray([b.keys[k] for k in keys], int)
    for axis in audit.opt["axes"]:
        u = a.values.T if axis == "col" else a.values
        v = b.values.T if axis == "col" else b.values
        if min(u.shape[1], v.shape[1]) < 8:
            continue
        cap = min(quota, cells // max(u.shape[1], v.shape[1]))
        combinations, total = limited_pairs(len(u), len(v), a is b, cap)
        if not total:
            continue
        stats = Counter()
        for i, j in combinations:
            x, cx = vector(a, axis, i)
            y, cy = vector(b, axis, j)
            _series(audit, x, y, cx, cy, src, "order", stats)
            if axis == "col" and len(keys) >= 8:
                if len(keys) >= 20:
                    stats["keyed"] += 1
                    keyed(audit, a, b, i, j, ix, iy)
                if a is not b and (len(keys) != len(x) or len(keys) != len(y) or not np.array_equal(ix, iy)):
                    _series(audit, x[ix], y[iy], [cx[k] for k in ix], [cy[k] for k in iy], src, "key", stats)
        audit.log(
            "patterns",
            "向量对",
            total,
            len(combinations),
            scope=index,
            axis=axis,
            reason="，".join(
                label
                for key, label in (
                    ("permutation_edit_length_excluded", "超长向量未查仿射加替换"),
                    ("rounded_permutation_length_excluded", "超过512位未查乱序加舍入"),
                )
                if stats[key]
            ),
            trials=dict(stats),
            common_keys=len(keys) if axis == "col" else 0,
            details="乱序查非零实值集合。分段与残差查同位置、唯一键。舍入仅查有步长提示的方向。",
        )
