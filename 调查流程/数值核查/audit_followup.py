"""由实际表结构、初筛命中、缺口或清单显式登记触发的独立复算。"""

from __future__ import annotations

import json
from decimal import localcontext
from pathlib import Path

import numpy as np
from openpyxl.utils.cell import coordinate_to_tuple

import controls
import mosaic
import sensitivity
import verify
from audit_common import fields, integer, line, loc, number, resolve, separate, vector
from audit_impact import influence
from audit_pair import gap_path, rounded_pair
from audit_patterns import residual
from audit_rectangles import block_pair, matrix_scan, regions, short, time_grid
from review import _fragments, _priority


def mosaic_pair(audit, a, b, index, manual=False):
    if not separate(a, b):
        raise ValueError("拼块两端须为互不相交的区域")
    src = [loc(a), loc(b)]

    def time_cells(area):
        return {r.cell(i, 0) for r in regions(area) if time_grid(r) for i in range(len(r.values))}

    axes = []

    def emit(item, cells):
        if not axes:
            axes.extend((time_cells(a), time_cells(b)))
        reads = [r for r in cells if r[0] not in axes[0] and r[1] not in axes[1]]
        hits = sum(r[8] == "match" for r in reads)
        valid = hits + sum(r[8] == "exception" for r in reads)
        title = f"{item['left'][0]} ↔ {item['right'][0]} {item['geometry']} {item['kind']} {item['hits']}/{item['valid']}"
        if len(reads) != len(cells):
            title += f"，去时间坐标 {hits}/{valid}"
        item = dict(item, non_time_hits=hits, non_time_valid=valid, time_positions=len(cells) - len(reads))
        audit.add(
            "mosaic",
            title,
            src,
            dict(item, cells=cells, registered=manual),
            weight=len(cells),
            manual=manual,
            state="candidate"
            if hits >= audit.opt["min_hits"] and not item.get("low_diversity")
            else "review",
        )

    cap = min(audit.cells, 100000 * audit.scale)
    result = mosaic.compare(a, b, audit.opt, emit, max_area=cap)
    d = result["directions"]
    audit.log(
        "mosaic",
        "提名区段",
        sum(t["candidates"] for t in d),
        sum(t["checked"] for t in d),
        scope=index,
        reason="、".join(result["gaps"]),
        registered=manual,
        directions=d,
        areas=src if manual or not isinstance(index, int) else None,
        note="按特征索引提名，已核数不含跳过的签名桶。",
    )


def _endpoint(a, pair):
    # 跳过因键列剔除形成的表观连续段。原格反向使用倒序首尾。
    src = {k: a.source[k] for k in ("path", "sheet", "sha256")}
    i, j = coordinate_to_tuple(pair[0])
    m, n = coordinate_to_tuple(pair[1])
    if (
        max(i, m) >= a.first + len(a.values)
        or min(i, m) < a.first
        or not set(range(min(j, n), max(j, n) + 1)) <= set(a.columns)
    ):
        raise ValueError("原格不连续或超出本轮选区")
    return dict(src, range=":".join(pair))


def locked(audit, a, b, left, right, scale, shift, *, uid="", expected=None, manual=False):
    x = _endpoint(a, left)
    y = _endpoint(b, right)
    rule = dict(a=str(scale), b=str(shift), rtol=str(audit.opt["rtol"]), atol=str(audit.opt["atol"]))
    rows = []

    def collect(r):
        if r["position"] == "target":
            rows.append(r)

    with localcontext() as ctx:
        ctx.prec = 120
        item = verify._verify(rule, dict(role="discovery", x=x, y=y), Path.cwd(), {}, collect)
    scope = [x, y]
    item.update(
        cells=rows,
        discovery=uid,
        expected=expected,
        registered=manual,
        note="原文件按固定规则复读。原位发现集复算，未作盲法或独立留出验证。",
    )
    mismatch = expected is not None and item["hits"] != expected
    audit.add(
        "verify",
        f"原件复读 {x['range']} ↔ {y['range']} {item['hits']}/{item['valid']}"
        + (" 与初筛不符" if mismatch else ""),
        scope,
        item,
        manual=manual,
        state="review" if mismatch or manual else "recheck",
        weight=len(rows),
    )
    if mismatch or not item["valid"]:
        audit.problem("verify", f"{uid} 初筛和定参复读差异，需核原格格式、缺失、精度及公式")


def _full_line(a, axis, k):
    return vector(a, axis, a.columns.index(k) if axis == "col" else k - a.first)


def _advanced(audit, checks, folder):
    # 首次筛选只读取小的摘要。选择原值检验时每一对保留独立编号。
    total = 0
    pool = []
    lim = max(5000, 20 * audit.pairs)
    with (folder / "hits.jsonl").open(encoding="utf-8") as f:
        for text in f:
            h = json.loads(text)
            if h["axis"] == "record" or h["mode"] in ("key", "sorted") or _priority(h)[0]:
                continue
            total += 1
            if len(pool) < lim:
                pool.append(h)
    audit.log("followup", "连续高辨识候选", total, len(pool))
    indexed = {h["id"]: h for h in pool}
    parts = [f for f in _fragments(pool) if f[3] != f[4]]
    checked = 0
    for key, uid, _, _, _ in parts[: audit.pairs]:
        index, axis, (u, v), _, _, _ = key
        a, b = checks[index]
        if a is b and u == v:
            continue
        x, cx = _full_line(a, axis, u)
        y, cy = _full_line(b, axis, v)
        if audit.used["chains"] + len(x) + len(y) > audit.cells:
            continue
        audit.used["chains"] += len(x) + len(y)
        h = indexed[uid]
        errors = len(audit.errors)
        audit.run("chains", gap_path, audit, x, y, cx, cy, [loc(a), loc(b)], h["a"], h["b"])
        checked += int(errors == len(audit.errors))
    audit.log("chains", "原序异位片段组", len(parts), checked)
    # 优先含例外且支持多的候选，跨表分散。每项回原件读存值，防止一列占满。
    eligible = []
    seen = set()
    for h in sorted(pool, key=_priority):
        i = h["check"]
        a, b = checks[i]
        j, k = [coordinate_to_tuple(c) for c in h["left"]]
        if h["axis"] == "row" and abs(j[1] - k[1]) + 1 != h["stop"] - h["start"]:
            continue
        if h["axis"] == "row" and any(t - s != 1 for s, t in zip(b.columns, b.columns[1:])):
            continue
        eligible.append(h)
    chosen = []
    other = []
    for h in eligible:
        key = h["check"], h["kind"]
        (other if key in seen else chosen).append(h)
        seen.add(key)
    done = 0
    for h in (chosen + other)[: min(4 * audit.scale, audit.pairs)]:
        a, b = checks[h["check"]]
        if h["stop"] - h["start"] > audit.cells:
            continue
        errors = len(audit.errors)
        audit.run(
            "verify",
            locked,
            audit,
            a,
            b,
            h["left"],
            h["right"],
            h["a"],
            h["b"],
            uid=h["id"],
            expected=h["hits"],
        )
        done += int(len(audit.errors) == errors)
    audit.log(
        "verify",
        "可连续复读候选",
        len(eligible),
        done,
        details="原位置定参复读。其余候选按编号回原件，不涉及未查看的留出集。",
    )


def _sim(audit, a, b, axis, kind, value, length, changes, reverse, rounds, seed, skip, manual):
    if type(reverse) is not bool:
        raise ValueError("reverse 要求布尔值")
    result = sensitivity.test_pair(
        a,
        b,
        audit.opt,
        axis=axis,
        kind=kind,
        value=number(value, "变换系数"),
        length=integer(length, "段长"),
        changes=integer(changes, "变化数", 0),
        reverse=reverse,
        rounds=integer(rounds, "轮数", 1, 1000),
        seed=integer(seed, "种子", 0, 2**32 - 1),
        skip=integer(skip, "缺口", 0),
    )
    n = result["recovered"]
    control = result["control_matched"]
    result["registered"] = manual
    audit.add(
        "sensitivity",
        f"模拟 {axis} {kind} 找回 {n}/{rounds}，未植入同位置命中 {control}/{rounds}",
        [loc(a), loc(b)],
        result,
        state="simulation",
        manual=True,
    )
    issue = "模拟未全部找回或空白同位置命中" if n < rounds or control else ""
    if result["gap_trials"]:
        issue += " 模拟触限"
    audit.log(
        "sensitivity",
        "模拟对照轮",
        rounds,
        rounds,
        scope=[loc(a), loc(b)],
        reason=issue,
        registered=manual,
        recovered=n,
        control=control,
    )


def _sample(a, axis):
    """取本区中可构造对照的最小结构，不以小窗试验替代整批召回率。"""
    from audit_common import piece

    x = a.values if axis == "col" else a.values.T
    if len(x) < 6 or x.shape[1] < 1:
        return
    for j in range(min(x.shape[1], 24)):
        good = np.flatnonzero(np.isfinite(x[:, j]) & (x[:, j] != 0))
        for i in good[:16]:
            stop = min(int(i) + 16, len(x))
            u = x[i:stop, j]
            if (
                len(u) >= 6
                and np.isfinite(u).all()
                and (u != 0).all()
                and len(np.unique(u[:6])) >= 4
                and len(np.unique(u)) >= 6
            ):
                return piece(a, int(i), stop, j, j + 1) if axis == "col" else piece(a, j, j + 1, int(i), stop)


def _auto_sensitivity(audit, checks):
    done = 0
    skipped = 0
    for axis in audit.opt["axes"]:
        for a, b in checks:
            if a is not b and not separate(a, b):
                continue
            x = _sample(a, axis)
            if x is None:
                continue
            if a is b:
                from audit_common import piece

                idx = 1 + (a.columns.index(x.columns[0]) if axis == "col" else x.first - a.first)
                if idx >= (len(a.columns) if axis == "col" else len(a.values)):
                    continue
                tail = (
                    piece(a, 0, len(a.values), idx, len(a.columns))
                    if axis == "col"
                    else piece(a, idx, len(a.values), 0, len(a.columns))
                )
                y = _sample(tail, axis)
            else:
                y = _sample(b, axis)
            if y is None:
                continue
            n = min(len(line(x)[0]), len(line(y)[0]))
            if n < audit.opt["min_hits"]:
                continue
            # 保留共同完整长度。先检查平移是否吞掉极小量级的差异，再考虑比例规则。
            from audit_common import piece

            x, y = [piece(t, 0, n, 0, 1) if axis == "col" else piece(t, 0, 1, 0, n) for t in (x, y)]
            z = line(x)[0]
            kind, value = "shift", 0.17329
            candidate = z + value
            if (
                len(np.unique(candidate)) != len(np.unique(z))
                or (candidate == z).any()
                or (candidate == 0).any()
                or not np.allclose(candidate - value, z, rtol=1e-9, atol=0)
            ):
                kind, value = "scale", 1.23971
                with np.errstate(all="ignore"):
                    candidate = z * value
            if len(np.unique(candidate)) < 4 or not np.isfinite(candidate).all() or (candidate == 0).any():
                skipped += 1
                continue
            before = len(audit.errors)
            audit.run(
                "sensitivity",
                _sim,
                audit,
                x,
                y,
                axis,
                kind,
                value,
                n,
                0,
                False,
                2 if not audit.deep else 8,
                20261221,
                0,
                False,
            )
            if len(audit.errors) != before:
                continue
            done += 1
            break
    if skipped:
        audit.notes.append(f"有 {skipped} 个备选窗口变换后有效种类不足，改查其余窗口。")
    audit.notes.append(f"常规零候选，在可用方向做了 {done} 组局部模拟。模拟只检验检出路径。")
    if not done and audit.opt["axes"]:
        audit.notes.append("缺少两列或两行可用非零实值，未自动植入，需按结构指定对照。")


def _controls(audit, areas, s):
    fields(s, "type id sources width unit rounds seed fixed_zero reason", "sources width unit rounds reason")
    src = [resolve(areas, ref) for ref in s["sources"]]
    unit = s["unit"]
    width = integer(s["width"], "分层宽度", 2)
    rounds = integer(s["rounds"], "轮数", 1, 1000)
    fixed = s.get("fixed_zero", True)
    if (
        not src
        or unit not in ("row", "column")
        or not str(s["reason"]).strip()
        or type(fixed) is not bool
        or len(set((r.source["sha256"], r.source["sheet"]) for r in src)) != len(src)
        or any(r.key_space for r in src)
    ):
        raise ValueError("请确认交换性、单位、无键且每张表只登记一个区域")
    bins = [controls.groups(r.values, width, unit == "column", fixed) for r in src]
    if any(not g for g in bins):
        raise ValueError("没有可交换分组")
    seed = integer(s.get("seed", 20261221), "种子", 0, 2**32 - 1)
    rng = np.random.default_rng(seed)
    base = controls.scan(src, audit.opt)
    results = []
    for _ in range(rounds):
        samples = [controls.permute(a, g, rng) for a, g in zip(src, bins)]
        results.append(controls.scan(samples, audit.opt))
    freq = {
        name: sum(r["max_hits"].get(name, 0) >= n for r in results) for name, n in base["max_hits"].items()
    }
    gaps = sum(r["gaps"] > 0 for r in results + [base])
    audit.add(
        "controls",
        f"按 {unit} 分层重排 {rounds} 轮",
        [loc(a) for a in src],
        dict(
            registered=s,
            base=base,
            seed=seed,
            exceed=freq,
            results=results,
            note="登记范围内同类规则的全扫描最大值参照，未自动推广到整批。",
        ),
        state="simulation",
        manual=True,
    )
    audit.log(
        "controls", "重排轮", rounds, rounds, scope=s.get("id", ""), reason=f"{gaps} 轮含缺口" if gaps else ""
    )


def requested(audit, areas, s):
    kind = s.get("type")
    if kind == "influence":
        return influence(audit, areas, s)
    if kind == "controls":
        return _controls(audit, areas, s)
    if kind in ("repeats", "matrix"):
        fields(s, "id type source" + (" axis rtol" if kind == "repeats" else ""), "source")
        a = resolve(areas, s["source"])
        if kind == "matrix":
            return matrix_scan(audit, a, manual=True)
        return short(audit, a, s.get("axis", "columns"), s.get("rtol", 0.001), True)
    extra = {
        "rounded": "step",
        "chains": "a b",
        "blocks": "",
        "mosaic": "",
        "verify": "a b",
        "residual": "width",
        "sensitivity": "axis kind value length changes reverse rounds seed skip",
    }
    if kind not in extra:
        raise ValueError(f"未定义专项 {kind}")
    fields(s, "type id left right " + extra[kind], "left right")
    a, b = [resolve(areas, s[k]) for k in ("left", "right")]
    if not separate(a, b):
        raise ValueError("登记两端区域重叠或同源")
    if kind == "sensitivity":
        return _sim(
            audit,
            a,
            b,
            s["axis"],
            s["kind"],
            s.get("value", 0),
            s["length"],
            s.get("changes", 0),
            s.get("reverse", False),
            s.get("rounds", 10),
            s.get("seed", 20261221),
            s.get("skip", 0),
            True,
        )
    if kind == "blocks":
        block_pair(audit, a, b, True)
    elif kind == "mosaic":
        return mosaic_pair(audit, a, b, s.get("id", "登记"), True)
    else:
        x, cx = line(a)
        y, cy = line(b)
        src = [loc(a), loc(b)]
        if kind == "verify":
            locked(audit, a, b, [cx[0], cx[-1]], [cy[0], cy[-1]], s["a"], s["b"], manual=True)
        elif kind == "rounded":
            if not rounded_pair(audit, x, y, cx, cy, src, s["step"], True):
                raise ValueError("舍入区间缺足量配对")
        elif kind == "chains":
            gap_path(audit, x, y, cx, cy, src, number(s["a"], "a"), number(s["b"], "b"), True)
        elif kind == "residual":
            width = integer(s.get("width", len(x)), "块宽", 4)
            if (
                len(x) != len(y)
                or len(x) % width
                or len(x) < 12
                or not np.isfinite(x).all()
                or not np.isfinite(y).all()
            ):
                raise ValueError("波动核查须完整等长、至少 12 点、整块")
            desc = residual(x, y, width)
            if desc:
                zx, zy = desc.pop("zx"), desc.pop("zy")
                desc.update(cells=[[cx[i], cy[i], x[i], y[i], zx[i], zy[i]] for i in range(len(x))])
                audit.add(
                    "residual",
                    f"{cx[0]} ↔ {cy[0]} 分块标准化波动 RMS {desc['rms']:.4g}",
                    src,
                    desc,
                    manual=True,
                    state="weak" if desc["grade"] == "weak" else "review",
                )
    audit.log(kind, "登记项", 1, 1, scope=s.get("id", ""), registered=True)
