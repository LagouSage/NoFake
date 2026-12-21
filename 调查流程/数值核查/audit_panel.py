"""登记原格、方法、读图误差和结论后，比较原假设与有限个可核查替代。"""

from __future__ import annotations

import math
from collections import OrderedDict
from itertools import combinations

import numpy as np

from audit_common import fields, integer, line, loc, number, piece, resolve, vector
from audit_curve import curve
from audit_match import assign, at_offset, compare, directions
from audit_plot import read_plot


def _array(v, name, n=None, missing=False):
    a = np.asarray(v, float)
    if a.ndim != 1 or not len(a) or (n is not None and len(a) != n):
        raise ValueError(name + " 长度或维度不符")
    if np.isinf(a).any() or (not missing and not np.isfinite(a).all()) or not np.isfinite(a).any():
        raise ValueError(name + " 有无效值")
    return a


def _get(areas, ref, refs):
    a = resolve(areas, ref)
    refs.append(loc(a))
    return a


def _observed(o, areas, figures, refs):
    fields(o, "source plot values where x error")
    if len({"source", "plot", "values"} & o.keys()) != 1:
        raise ValueError("每条观测须唯一指定 source / plot / values")
    if "plot" in o:
        if len(o) != 1:
            raise ValueError("图形误差及坐标写在 plot 内")
        read = read_plot(figures, o["plot"])
        refs.append(read["source"])
        return read
    if "source" in o:
        y, positions = line(_get(areas, o["source"], refs))
        source = refs[-1]
    else:
        if not str(o.get("where", "")).strip() or "error" not in o:
            raise ValueError("人工转录须注明 where 和 error")
        source = dict(transcribed=o["where"])
        refs.append(source)
        y = _array(o["values"], "转录值", missing=True)
        positions = list(range(1, len(y) + 1))
    err = np.broadcast_to(np.asarray(o.get("error", 0), float), y.shape).copy()
    if (err < 0).any() or not np.isfinite(err).all():
        raise ValueError("误差须为非负有限数")
    grid = _array(o["x"], "图上横轴", len(y)) if "x" in o else None
    return dict(values=y, positions=positions, source=source, uncertainty=err, x=grid)


def _auc(a, time, k):
    t, _ = line(time)
    z = a.values
    if (
        len(t) != len(z)
        or len(t) < 2
        or not np.isfinite(t).all()
        or (np.diff(t) <= 0).any()
        or not np.isfinite(z).all()
        or z.shape[1] % k
    ):
        raise ValueError("AUC 要求完整读数、递增时间和完整的重复分组")
    dt = np.diff(t)
    w = (np.r_[0, dt] + np.r_[dt, 0]) * 0.5
    auc = (w @ z).reshape(-1, k)
    duration = t[-1] - t[0]
    bounds = []
    for j in range(len(auc)):
        block = piece(a, 0, len(z), j * k, (j + 1) * k)
        m = block.values
        i, c = np.unravel_index(np.argmax(m), m.shape)
        heading = block.raw[block.first - 2][block.columns[0] - 1] if block.first >= 2 else None
        bounds.append(
            dict(
                range=block.source["range"],
                group_label=heading if isinstance(heading, str) else "",
                maximum=m[i, c],
                maximum_cell=block.cell(i, c),
                upper=max(0, m[i, c]) * duration,
                lower=min(0, m.min()) * duration,
                group_upper=max(0, m.mean(axis=1).max()) * duration,
                well_areas=auc[j],
                mean=auc[j].mean(),
                max_well=auc[j].max(),
            )
        )
    return auc.mean(axis=1), dict(
        points=bounds,
        weights=w,
        times=t,
        duration=duration,
        columns=k,
        assumption="同单位、无基线扣减，时间权重非负且总和不超过时间跨度；单孔或孔间凸组合。"
        "观测误差窗完全落在界外时才记越界。",
    )


def _denominator(v, n, areas, refs):
    if isinstance(v, dict):
        a, _ = line(_get(areas, v, refs))
        d = _array(a, "分母", n)
    else:
        d = np.repeat(number(v, "分母"), n)
    if not (d > 0).all():
        raise ValueError("分母须为正值")
    return d


def _subsets(s, z, calculate, models, info):
    """每一假设固定一组重复序号，整条序列用同一组，不逐点挑三列。"""
    rows, k = z.shape
    if "declared_indices" in s:
        idx = [integer(v, "声明位置", 1, k) - 1 for v in s["declared_indices"]]
        if not idx or len(set(idx)) != len(idx) or ("n" in s and len(idx) != s["n"]):
            raise ValueError("声明位置应唯一且与 n 相符")
        models["declared"] = calculate(z[:, idx])
        if len(idx) != k:
            models["all_columns"] = calculate(z)
    else:
        models["declared"] = calculate(z)
    w = s.get("n", k)
    if w >= k or (s["stat"] in ("sd", "sem") and w < 2):
        return
    total = math.comb(k, w)
    # 对六取三等小组穷举。更大的组合空间只取连续窗口，单列结果仍带分母。
    exhaustive = total <= 256 and total * rows <= 500000
    if k > 128 or (k - w + 1) * rows > 500000:
        info["subsets"] = dict(total=str(total), tested=0, exhaustive=False, members={})
        return
    choices = combinations(range(k), w) if exhaustive else (tuple(range(i, i + w)) for i in range(k - w + 1))
    names = {}
    for c in choices:
        indices = [i + 1 for i in c]
        name = (
            f"window {c[0] + 1}-{c[-1] + 1}"
            if c[-1] - c[0] == w - 1
            else "subset " + ",".join(map(str, indices))
        )
        if indices == sorted(s.get("declared_indices", [])):
            name = "declared"
        else:
            models[name] = calculate(z[:, c])
        names[name] = indices
    info["subsets"] = dict(total=total, tested=len(names), exhaustive=exhaustive, members=names)


def _integer_denominator(x, y, eps):
    """对非负计数和共同整数分母，直接求所有观察窗的交，不逐点推断不同分母。"""
    valid = np.isfinite(y)
    x, y, eps = x[valid], y[valid], eps[valid]
    if len(y) < 3 or min(x) < 0 or min(y) < 0 or np.count_nonzero(x) < 3:
        return
    if ((y + eps == 0) & (x > 0)).any() or ((x == 0) & (y > eps)).any():
        return
    positive = y > eps
    if not positive.any():
        return
    with np.errstate(over="ignore", divide="ignore"):
        lo = np.max(x[y + eps > 0] / (y + eps)[y + eps > 0])
        hi = np.min(x[positive] / (y - eps)[positive])
    if not np.isfinite([lo, hi]).all() or max(lo, hi) > 1e12:
        return
    first = max(1, math.ceil(np.nextafter(lo, -np.inf)))
    last = math.floor(np.nextafter(hi, np.inf))
    if first <= last:
        return first, last


def _adjacent(a, areas, obs):
    """仅在相同选区中查前后四列，排除用来比较的已发表列本身。"""
    from audit_common import separate

    if min(a.values.shape) != 1 or max(a.values.shape) < 4:
        return
    published = resolve(areas, obs["source"]) if "source" in obs else None
    for full in areas:
        if any(full.source[k] != a.source[k] for k in ("path", "sheet", "paper")):
            continue
        if a.columns[0] not in full.columns or a.columns[-1] not in full.columns:
            continue
        l = full.columns.index(a.columns[0])
        t = a.first - full.first
        h, w = a.values.shape
        if not 0 <= t <= len(full.values) - h:
            continue
        for delta in (-1, 1, -2, 2, -3, 3, -4, 4):
            r = t + (delta if h == 1 else 0)
            c = l + (delta if w == 1 else 0)
            if not (0 <= r <= len(full.values) - h and 0 <= c <= len(full.columns) - w):
                continue
            candidate = piece(full, r, r + h, c, c + w)
            if published and not separate(published, candidate):
                continue
            if np.isfinite(candidate.values).all():
                yield candidate
        return


def _reconstruct(s, areas, observed, eps, refs):
    """返回按声明的计算、备选及每个位置的来源。"""
    stat = s["stat"]
    a = _get(areas, s["source"], refs)
    z = a.values
    if z.size > 2000000 or not np.isfinite(z).all():
        raise ValueError("原始区过大或存在空值，须按声明明确处理后再算")
    models = OrderedDict()
    info = dict(source=loc(a))
    if stat in ("linear", "four_pl"):
        if "x" not in s:
            raise ValueError("回归需要原始横坐标 x")
        x, _ = line(_get(areas, s["x"], refs))
        if len(x) == z.size and min(z.shape) == 1:
            y, where = line(a)
        else:
            y = z.mean(axis=1)
            where = [a.cell(i, 0) + ":" + a.cell(i, len(a.columns) - 1) for i in range(len(y))]
        full, best, fit = curve(
            x, y, observed["x"], observed["values"], eps, stat, where, s.get("omit", True)
        )
        models["declared"] = full
        if fit["best"]["omitted"] != "all":
            models["omit " + fit["best"]["omitted"]] = best
        info["curve"] = fit
        return models, info
    if stat == "auc":
        time = _get(areas, s.get("time"), refs)
        k = integer(s["width"], "每组列数", 1, 10000)
        models["declared"], info["integral"] = _auc(a, time, k)
        wells = np.asarray([r["well_areas"] for r in info["integral"]["points"]])
        _subsets(s, wells, lambda x: x.mean(axis=1), models, info)
        info["coordinates"] = [o["range"] for o in info["integral"]["points"]]
        info["columns"] = k
    elif stat == "raw":
        models["declared"], info["coordinates"] = line(a)
    elif stat in ("mean", "sum", "sd", "sem", "median"):
        axis = s.get("axis", "columns")
        if axis not in ("columns", "rows"):
            raise ValueError("重复单位方向须为 columns / rows")
        if axis == "rows":
            z = z.T
        n, k = z.shape
        if k > 5000:
            raise ValueError("重复组过宽")
        info["columns"] = k

        def calc(x, kind):
            width = x.shape[1]
            if kind == "mean":
                return x.mean(axis=1)
            if kind == "sum":
                return x.sum(axis=1)
            if kind == "median":
                return np.median(x, axis=1)
            if width < 2:
                raise ValueError("SD/SEM 至少需要两个重复")
            return x.std(axis=1, ddof=1) / (np.sqrt(width) if kind == "sem" else 1.0)

        _subsets(s, z, lambda x: calc(x, stat), models, info)
        info["coordinates"] = [vector(a, "row" if axis == "columns" else "col", i)[1] for i in range(n)]
        if stat in ("sd", "sem"):
            other = "sem" if stat == "sd" else "sd"
            models[other] = calc(z, other)
    else:
        raise ValueError("不支持的统计方法 " + str(stat))
    if "n" in s:
        k = info.get("columns")
        if not k:
            raise ValueError("n 须对应实际的重复分组")
        info["sample_size"] = dict(
            declared=s["n"],
            units=k,
            unit=s["unit"],
            note="独立样本数和技术重复须查实验设计。未指定 declared_indices 时首项表示全列，"
            "固定列组合仅作敏感性核查。",
        )
    x = models["declared"]
    if "alternates" in s:
        if not isinstance(s["alternates"], list) or len(s["alternates"]) > 100:
            raise ValueError("备选原列上限 100")
        for k, ref in enumerate(s["alternates"]):
            alt = _get(areas, ref, refs)
            v, where = line(alt)
            if len(v) != len(x) or not np.isfinite(v).all():
                raise ValueError("备选原列须与声明结果等长且完整")
            key = f"alternate {k + 1}"
            models[key] = v
            info.setdefault("alternates", {})[key] = dict(source=loc(alt), coordinates=where)
    elif stat == "raw" and s.get("nearby", True):
        for alt in _adjacent(a, areas, s["observed"]):
            v, where = line(alt)
            key = "neighbor " + alt.source["range"]
            models[key] = v
            info.setdefault("alternates", {})[key] = dict(source=loc(alt), coordinates=where)
    scale = number(s.get("scale", 1), "比例", minimum=1e-16)
    if stat == "auc" and set(s) & {"scale", "denominator", "denominators"}:
        raise ValueError("AUC 上界只在原始单位下核查")
    d = _denominator(s.get("denominator", 1), len(x), areas, refs)
    if "denominator" in s:
        info["denominator"] = d
    for key in models:
        models[key] = models[key] * scale / d
    if "denominators" in s:
        if "denominator" not in s or not isinstance(s["denominators"], list) or len(s["denominators"]) > 100:
            raise ValueError("须指定声明分母，并限制备选分母不超过 100")
        for j, num in enumerate(s["denominators"]):
            alt = _denominator(num, len(x), areas, refs)
            key = f"denominator {j + 1}"
            models[key] = x * scale / alt
            info.setdefault("alternative_denominators", {})[key] = alt
    elif type(s.get("denominator")) is int and len(x) == len(observed["values"]):
        rng = _integer_denominator(x * scale, observed["values"], eps)
        info["integer_denominator"] = rng
        if rng and rng[0] == rng[1] and rng[0] != s["denominator"]:
            models[f"integer denominator {rng[0]}"] = x * scale / rng[0]
    span = integer(s.get("offset", 2 if stat in ("sd", "sem") else 0), "行差范围", 0, 50)
    for shift in range(1, span + 1):
        for diff in (shift, -shift):
            models[f"offset {diff:+d}"] = at_offset(models["declared"], diff)
    return models, info


def _one(s, areas, figures, tol, refs):
    fields(
        s,
        "label source observed stat axis n unit declared_indices time width x omit offset alternates denominator denominators scale nearby positions x_error",
        "label source observed stat",
    )
    if not isinstance(s["label"], str) or not s["label"].strip():
        raise ValueError("需要非空组名")
    if "n" in s:
        integer(s["n"], "声明 n")
        if not str(s.get("unit", "")).strip():
            raise ValueError("声明 n 时须注明独立单位或技术重复的原文口径")
    if type(s.get("nearby", True)) is not bool:
        raise ValueError("nearby 须为布尔值")
    special = {
        "axis": "mean sd sem median sum",
        "time": "auc",
        "width": "auc",
        "declared_indices": "mean sd sem median sum auc",
        "nearby": "raw",
        "x": "linear four_pl",
        "omit": "linear four_pl",
    }
    if any(k in s and s["stat"] not in allowed.split() for k, allowed in special.items()):
        raise ValueError("统计方法与参数不符")
    if s["stat"] in ("linear", "four_pl") and set(s) & {
        "n",
        "scale",
        "offset",
        "alternates",
        "denominator",
        "denominators",
    }:
        raise ValueError("曲线仅接受预先指定的原始坐标和模型")
    obs = _observed(s["observed"], areas, figures, refs)
    y = obs["values"]
    if len(y) > 200000:
        raise ValueError("单条观测过长")
    eps = obs["uncertainty"] + tol
    if "x_error" in s and "positions" not in s:
        raise ValueError("横坐标容差需要原表横轴")
    if "positions" in s:
        if obs["x"] is None or s["stat"] in ("linear", "four_pl"):
            raise ValueError("逐点对位需要图上 x。回归使用曲线自身的横轴。")
        px, _ = line(_get(areas, s["positions"], refs))
        e = number(s.get("x_error", 0), "横轴读数误差", minimum=0)
        if len(px) != len(y) or not np.isfinite(px).all() or (abs(px - obs["x"]) > e).any():
            raise ValueError("原表横坐标与图上位置不符，先核异常剂量、次序或单位")
    if "source" in s["observed"]:
        from audit_common import separate

        published = resolve(areas, s["observed"]["source"])
        references = [s["source"], *s.get("alternates", []), s.get("denominator"), *s.get("denominators", [])]
        for ref in references:
            if isinstance(ref, dict) and not separate(resolve(areas, ref), published):
                raise ValueError("原表值、备选或分母与观测来自相交范围，不能作独立验证")
    models, info = _reconstruct(s, areas, obs, eps, refs)
    scores = {k: compare(v, y, eps) for k, v in models.items()}
    if "subsets" in info and info["subsets"]["members"]:
        sub = info["subsets"]
        names = list(sub["members"])
        sub["complete"] = sum(scores[k]["all"] for k in names)
        sub["minimum_error"] = np.min([abs(models[k] - y) for k in names], axis=0)
        sub["outside_all"] = np.flatnonzero(sub["minimum_error"] > eps)
    best = min(scores, key=lambda k: (-scores[k]["hits"], -scores[k]["valid"], scores[k]["cost"]))
    ok = [k for k, r in scores.items() if r["all"]]
    if "curve" in info:
        ok = info["curve"]["successful"]
    first = models["declared"]
    bounds = []
    if "integral" in info:
        for i, v in enumerate(info["integral"]["points"]):
            v.update(observed=y[i], error=eps[i])
            if y[i] - eps[i] > v["upper"] or y[i] + eps[i] < v["lower"]:
                bounds.append(i)
    return dict(
        label=s["label"],
        stat=s["stat"],
        registration=s,
        **info,
        observed=obs,
        declared=first,
        declared_residual=y - first,
        allowed=eps,
        scores=scores,
        successful=ok,
        best=best,
        best_values=models[best],
        best_residual=y - models[best],
        bound_violations=bounds,
    )


def panel(audit, areas, figures, task):
    fields(task, "id claim unit series atol", "id claim unit series")
    if any(not isinstance(task[k], str) or not task[k].strip() for k in ("id", "claim", "unit")):
        raise ValueError("面板须有 id、正文或图注主张和数值单位")
    name = task["id"]
    series = task["series"]
    if not isinstance(series, list) or not 1 <= len(series) <= 60:
        raise ValueError("每面板 1 至 60 条序列")
    tol = number(task.get("atol", 0), "额外舍入误差", minimum=0)
    refs = []
    results = []
    for i, s in enumerate(series):
        result = audit.run(f"panel {name} / {i + 1}", _one, s, areas, figures, tol, refs)
        if result:
            results.append(result)
    audit.log("panels", "登记序列", len(series), len(results), scope=name)
    if not results:
        return
    xs = [o["declared"] for o in results]
    ys = [o["observed"]["values"] for o in results]
    es = [o["allowed"] for o in results]
    stats = {}
    # 只有在同一横轴上才能整组互换。异网格的曲线单独复算。
    grids = [o["observed"]["x"] for o in results]
    comparable = all(v is None for v in grids) or (
        all(v is not None for v in grids) and all(np.array_equal(grids[0], v) for v in grids)
    )
    if (
        1 < len(results) == len(series)
        and len(set(map(len, xs))) == 1
        and comparable
        and len({s["stat"] for s in series}) == 1
        and len({s["label"] for s in series}) == len(series)
    ):
        stats = assign(xs, ys, es)
        stats["directions"] = directions(xs, ys, es)
    swap = stats and not stats["stated"] and stats["complete"]
    details = []
    state = "compatible"
    if swap:
        details.append("整组重配在误差内符合" if not stats["ambiguous"] else "存在多种整组配对")
        state = "review" if stats["ambiguous"] or any(np.isfinite(y).sum() < 3 for y in ys) else "candidate"
    for r in results:
        base = r["scores"]["declared"]
        fit = r["scores"][r["best"]]
        obs = base["observed"]
        full = (
            "sample_size" in r
            and "declared_indices" not in r["registration"]
            and r["sample_size"]["declared"] != r["sample_size"]["units"]
        )
        item = f"{r['label']} {'全组' if full else '原法'} {base['hits']}/{obs}"
        if "subsets" in r:
            sub = r["subsets"]
            item += f"，固定组合全符合 {sub.get('complete', 0)}/{sub['tested']}"
            if not sub["exhaustive"]:
                audit.problem("subsets", f"{name} 仅核固定组合 {sub['tested']}/{sub['total']}")
        if r["best"] != "declared":
            item += f"，{r['best']} {fit['hits']}/{obs}"
        if r["bound_violations"]:
            item += f"，越界 {len(r['bound_violations'])} 项"
            state = "candidate"
        if not base["all"] and not swap:
            if fit["all"] and len(r["successful"]) == 1 and obs >= 3:
                state = "candidate"
            elif state != "candidate":
                state = "review" if fit["all"] else "unresolved"
        if "sample_size" in r and r["sample_size"]["declared"] != r["sample_size"]["units"]:
            item += f"，n={r['sample_size']['declared']} / 原组宽度 {r['sample_size']['units']}"
            if state == "compatible":
                state = "review"
        if not base["all"] and r.get("curve", {}).get("failed") and not r["bound_violations"]:
            state = "review"
        if obs < base["points"] or r.get("curve", {}).get("failed"):
            audit.log(
                "panel_points",
                "观测位置",
                base["points"],
                obs,
                scope=name,
                reason="有模型拟合失败" if r.get("curve", {}).get("failed") else "",
            )
            if state == "compatible":
                state = "review"
        details.append(item)
    if len(results) != len(series):
        state = "unresolved"
    audit.add(
        "panel",
        name + " " + "；".join(details),
        refs,
        dict(
            id=name,
            claim=task["claim"],
            unit=task["unit"],
            atol=tol,
            series=results,
            mapping=stats,
            note="同一观测分母。替代均为探索性重建，实际计算步骤须查作者说明。",
        ),
        state=state,
        manual=True,
    )
