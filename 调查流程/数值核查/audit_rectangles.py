"""按空行、列边界和分组表头定位矩形，自动触发同形块、短组及矩阵复查。"""

import math
import re
from collections import Counter, defaultdict
from itertools import combinations, product
from types import SimpleNamespace

import numpy as np

import blocks
import matrix
import repeats
from audit_common import loc, number, piece, separate
from rng_sources import runs


def regions(area):
    """按可读实值分割。这里只定位连续小块，排除整行标题与空白。"""
    a = area.values
    good = np.isfinite(a)
    if min(a.shape) < 2 or a.size > 2000000:
        return
    for t, b in runs(good.sum(axis=1) >= 2):
        if b - t < 2:
            continue
        for l, r in runs(good[t:b].sum(axis=0) >= max(2, (b - t) // 3)):
            if r - l >= 2 and np.all(np.diff(area.columns[l:r]) == 1):
                yield piece(area, t, b, l, r)


def bands(a):
    """从连续有值的表头起点切出横向重复组。例如时间列后每三孔一组。"""
    h, w = a.values.shape
    if a.first <= 1 or w < 4:
        return
    headers = a.raw[a.first - 2]
    start = [j for j, c in enumerate(a.columns) if headers[c - 1] is not None and str(headers[c - 1]).strip()]
    for i, j in zip(start, start[1:] + [w]):
        if j - i >= 2:
            yield piece(a, 0, h, i, j)


def time_grid(a):
    """只把有明确时间表头且严格递增的首列当作坐标。保留原列供复核。"""
    if a.first < 2 or len(a.columns) < 2:
        return False
    h = str(a.raw[a.first - 2][a.columns[0] - 1] or "").strip().casefold()
    if not re.fullmatch(
        r"(?:time|day|hour|hours|时间|时刻|天数)(?:\s*[\(\[（/].{1,16}|\s+(?:h|hr|hours?|s|min|d))?", h
    ):
        return False
    t = a.values[:, 0]
    return bool(len(t) >= 4 and np.isfinite(t).all() and (np.diff(t) > 0).all())


def _data_rectangle(r):
    return piece(r, 0, len(r.values), 1, len(r.columns)) if time_grid(r) else r


def _common_grid(audit, grids):
    """已知同一时间轴、分组宽度一致，补查组数不同的表的共同前段。"""
    left, right = grids[0], grids[-1]
    for key in sorted(left.keys() & right.keys()):
        x, y = left[key], right[key]
        total = len(x) * (len(x) - 1) // 2 if left is right else len(x) * len(y)
        # 同形块已由另一条路径负责。这里只统计真正需要比较共同前段的不同宽度矩形。
        w = Counter(len(r.columns) for r in x)
        other = Counter(len(r.columns) for r in y)
        same = (
            sum(k * (k - 1) // 2 for k in w.values())
            if left is right
            else sum(v * other[k] for k, v in w.items())
        )
        total -= same
        if total == 0:
            continue
        pairs = combinations(x, 2) if left is right else product(x, y)
        done = 0
        excluded = 0
        for a, b in pairs:
            if len(a.columns) == len(b.columns):
                continue
            if audit.used["grid_pairs"] >= audit.pairs:
                break
            audit.used["grid_pairs"] += 1
            if not separate(a, b):
                excluded += 1
                continue
            n = min(len(a.columns), len(b.columns))
            if audit.used["grid_compare"] + len(a.values) * n > audit.cells:
                break
            audit.used["grid_compare"] += len(a.values) * n
            u, v = (piece(t, 0, len(t.values), 1, n) for t in (a, b))
            info = dict(
                full=[loc(a), loc(b)],
                group_width=key[0],
                time=a.values[:, 0],
                excluded=[len(t.columns) - n for t in (a, b)],
                note="按共同的原始列位比较。时间列及超出共同宽度的列另列，须核各组表头。",
            )
            errors = len(audit.errors)
            audit.run("blocks", block_pair, audit, u, v, context=info)
            done += int(len(audit.errors) == errors)
        if total:
            audit.log(
                "common_grid",
                "时间及组宽相同、组数不同的矩形对",
                total,
                done,
                group_width=key[0],
                same_shape_elsewhere=same,
                overlap_excluded=excluded,
                reason="存在同源或相交区域" if excluded else "",
                note="同形、相交已另分流。对不同组数的非重叠表另查原始顺序共同前段。",
            )


def short(audit, a, axis, rtol=0.001, manual=False):
    x = a.values if axis == "columns" else a.values.T
    n, k = x.shape
    if axis not in ("columns", "rows") or not (3 <= k <= 6 and n >= 3):
        raise ValueError("短组要求至少三组，每组 3–6 列或行")
    required = n * math.comb(k, 2) * (2 ** (k - 2) - 1) * 2
    src = loc(a)
    if not manual and (
        audit.used["short"] + required > audit.cells or audit.used["short_arrays"] >= audit.pairs
    ):
        audit.log("repeats", "规则×组", required, 0, scope=src, reason="请分批指定重复矩形")
        return
    if required > max(5000000, audit.cells):
        raise ValueError("短组规则量过大，请划分同类区域")
    if not manual:
        audit.used["short"] += required
        audit.used["short_arrays"] += 1
    meta = []
    for i in range(n):
        idx = [(i, j) if axis == "columns" else (j, i) for j in range(k)]
        meta.append(dict(group=i + 1, cells=[a.cell(*ij) for ij in idx], raw=[a.value(*ij) for ij in idx]))
    args = SimpleNamespace(atol=audit.opt["atol"], rtol=number(rtol, "短组相对容差", minimum=0))
    if args.rtol >= 1:
        raise ValueError("短组相对容差应小于 1")
    counts, spread = repeats.spreads(x, meta)
    if spread:
        audit.add(
            "spread",
            f"{src['range']} 中 {len(spread)} 组相同 SD 或 CV²",
            [src],
            dict(axis=axis, records=spread, meta=meta, counts=counts, registered=manual),
            weight=n * k,
            state="review",
            manual=manual,
        )
    stats = Counter()
    for item, rows in repeats.scan(x, args):
        stats[item["status"]] += 1
        if item["status"] == "candidate":
            audit.add(
                "repeats",
                f"{src['range']} 短组 {item['model']} 定参 {item['fit_hits']}/{item['fit_valid']}，"
                f"核对 {item['check_hits']}/{item['check_valid']}",
                [src],
                dict(
                    axis=axis,
                    rule=item,
                    rows=rows,
                    meta=meta,
                    registered=manual,
                    rtol=args.rtol,
                    atol=args.atol,
                    note="奇偶拆分仅作内部检查，须核真实重复层级。",
                ),
                weight=n * k,
                manual=manual,
            )
    audit.log(
        "repeats",
        "规则×组",
        required,
        required,
        scope=src,
        statistics=stats,
        axis=axis,
        registered=manual,
        counts=counts,
    )


def block_pair(audit, a, b, manual=False, context=None):
    if not separate(a, b) or a.values.shape != b.values.shape:
        raise ValueError("同形块要求不相交且形状一致")
    if any(not np.all(np.diff(t.columns) == 1) for t in (a, b)):
        raise ValueError("同形块中间存在样本键，请拆开")
    src = [loc(a), loc(b)]
    x, y = a.values, b.values
    both = np.isfinite(x) & np.isfinite(y)
    same = both & (x != 0) & (x == y)
    size = int(x.size)
    count = int(same.sum())
    # 不对大量无关表生成逐格明细。原表非零支持和局部矩形分开筛查。
    if not manual and count < 6:
        return
    area, _ = blocks.largest(same)
    if not manual and (len(np.unique(x[same])) < 4 or (area < 6 and count < 0.25 * both.sum())):
        return
    if size > audit.cells and not manual:
        audit.problem("blocks", "等形块明细超过 audit_cells，需按同一边界分块")
        return
    if (a.source["path"], a.source["sheet"]) == (b.source["path"], b.source["sheet"]):

        def block(t):
            return blocks.Block(t.first - 1, t.columns[0] - 1, t.values, np.ones(t.values.shape, bool))

        note, rows = blocks.compare(a, block(a), block(b), False)
        count = note["nonzero_hits"]
        note["representation"] = "stored"
    else:
        # 不同原件分开索引。数值关系按双精度初筛，锁定后再核 Excel XML。
        note = dict(
            nonzero_hits=count,
            both_zero=int((both & (x == 0) & (y == 0)).sum()),
            valid=int(both.sum()),
            different=int((both & (x != y)).sum()),
            local_cells=area,
            representation="float",
        )
        rows = []
        for i, j in np.ndindex(x.shape):
            state = (
                "unavailable"
                if not both[i, j]
                else "equal"
                if same[i, j]
                else "both_zero"
                if x[i, j] == y[i, j]
                else "different"
            )
            rows.append(
                [
                    a.cell(i, j),
                    b.cell(i, j),
                    a.value(i, j),
                    b.value(i, j),
                    state,
                    None,
                    float(y[i, j] - x[i, j]) if both[i, j] else None,
                    a.formula(i, j),
                    b.formula(i, j),
                ]
            )
    note.update(cells=rows, registered=manual)
    if context:
        note["context"] = context
    audit.add(
        "blocks",
        f"{src[0]['range']} ↔ {src[1]['range']} 非零同值 {count}/{note['valid']}，"
        f"最大矩形 {note['local_cells']} 格",
        src,
        note,
        weight=size,
        manual=manual,
        state="candidate" if count >= 6 and len(np.unique(x[same])) >= 4 else "review",
    )


def automatic(audit, groups):
    # 不把独立论文的每一块重复做篇内分析。
    blocks_by_paper = []
    grids = []
    for group in groups:
        rectangles = defaultdict(list)
        timed = defaultdict(list)
        for a in group:
            if min(a.values.shape) < 2:
                continue
            if a.values.size > 2000000:
                audit.log("rectangles", "区域", 1, 0, scope=loc(a), reason="超大矩阵请单独登记矩形")
                continue
            for idx, r in enumerate(regions(a)):
                if idx >= audit.pairs:
                    audit.problem("rectangles", "单区候选块数量触限 " + str(loc(a)))
                    break
                parts = list(bands(r))
                if time_grid(r):
                    audit.log(
                        "time_grid",
                        "时间坐标",
                        len(r.values),
                        len(r.values),
                        scope=loc(r),
                        note="同形块实值比较不含此时间列，其余检索保留原区。",
                    )
                    widths = {len(t.columns) for t in parts}
                    if len(widths) == 1 and len(parts) * len(parts[0].columns) + 1 == len(r.columns):
                        timed[len(parts[0].columns), tuple(r.values[:, 0])].append(r)
                r = _data_rectangle(r)
                rectangles[r.values.shape].append(r)
                if len(groups) != 1:
                    continue
                options = [r, *parts]
                seen = set()
                for t in options:
                    h, w = t.values.shape
                    for axis, k, n in (("columns", w, h), ("rows", h, w)):
                        if (
                            axis[:3] in audit.opt["axes"]
                            and 3 <= k <= 6
                            and n >= 3
                            and (t.source["range"], axis) not in seen
                        ):
                            seen.add((t.source["range"], axis))
                            audit.run("repeats", short, audit, t, axis)
        blocks_by_paper.append(rectangles)
        grids.append(timed)
    _common_grid(audit, grids)
    left, right = blocks_by_paper[0], blocks_by_paper[-1]
    for shape in sorted(left.keys() & right.keys()):
        if shape[0] * shape[1] < 6:
            continue
        x, y = left[shape], right[shape]
        pairs = combinations(x, 2) if left is right else product(x, y)
        total = len(x) * (len(x) - 1) // 2 if left is right else len(x) * len(y)
        done = excluded = 0
        for a, b in pairs:
            if audit.used["blocks"] + a.values.size > audit.cells or audit.used["block_pairs"] >= audit.pairs:
                break
            if not separate(a, b):
                excluded += 1
                continue
            audit.used["blocks"] += a.values.size
            audit.used["block_pairs"] += 1
            errors = len(audit.errors)
            audit.run("blocks", block_pair, audit, a, b)
            done += int(len(audit.errors) == errors)
        if total:
            audit.log(
                "blocks",
                "同形块对",
                total,
                done,
                shape=shape,
                overlap_excluded=excluded,
                reason="同源或相交" if excluded else "",
            )


def matrix_scan(audit, a, manual=False):
    args = SimpleNamespace(
        min_hits=audit.opt["min_hits"],
        atol=audit.opt["atol"],
        rtol=audit.opt["rtol"],
        max_bucket=64,
        max_pairs=min(20000 * audit.scale, max(audit.pairs * 4, 256)),
        max_seeds=min(1000000 * audit.scale, max(10000, audit.cells // 2)),
        max_output_cells=min(audit.cells, 200000 * audit.scale),
    )
    src = loc(a)
    for axis in ("rows", "columns"):
        if axis[:3] not in audit.opt["axes"]:
            continue
        stats = Counter()
        for item in matrix.scan(a.values, axis, a.first, a.columns, args, stats):
            audit.add(
                "matrix",
                f"{item['x_range']} ↔ {item['y_range']} {item['kind']} {item['hits']}/{item['valid']}",
                [src],
                item,
                weight=item["width"],
            )
        issues = [
            k
            for k, n in stats.items()
            if (n and k.endswith(("_reached", "_skipped", "_too_short")))
            or (not n and k.endswith("_eligible"))
        ]
        # 索引提名与理论全对数分列。没有触限也不是穷举。
        audit.log(
            "matrix",
            "索引提名对",
            stats["candidate_pairs"],
            stats["pairs_checked"],
            scope=src,
            axis=axis,
            statistics=stats,
            registered=manual,
            reason="、".join(issues),
        )


def oversized(audit, paper, notes):
    """超限但有明确选区时走原有流式读取，绝不自行扩大到未登记或保留的区域。"""
    from pathlib import Path

    from openpyxl.utils import range_boundaries

    from inputs import Area

    for t in notes["tables"]:
        if not t["error"] or "超出" not in t["error"]:
            continue
        f = next(item for item in paper["files"] if item["path"] == t["path"])
        matches = [s for s in f.get("sheets", []) if s["name"] == t["sheet"] and s.get("range")]
        if not matches:
            audit.problem("matrix", f"{t['sheet']} 缺有效矩阵范围。指定 sheets.range 后自动流式补查")
        for s in matches:
            if s.get("key"):
                from openpyxl.utils import column_index_from_string

                l, _, r, _ = range_boundaries(s["range"])
                if l <= column_index_from_string(s["key"]) <= r:
                    audit.problem("matrix", "超限表的范围内含键列，请用不含键的连续实值区")
                    continue
            path = Path(f["path"])
            args = SimpleNamespace(
                path=path,
                sheet=t["sheet"] if path.suffix.lower() in (".xlsx", ".xlsm") else None,
                range=s["range"],
                columns_regex=None,
                max_cells=30000000,
            )
            data, first, cols, counts = matrix.load_matrix(args)
            src = dict(
                paper=paper["id"], path=str(path), sha256=f["sha256"], sheet=t["sheet"], range=s["range"]
            )
            a = Area(src, data, [], {}, first, cols, {}, {}, "")
            audit.log(
                "matrix_read", "矩形格", data.size, counts["valid_numbers"], scope=src, statistics=counts
            )
            matrix_scan(audit, a)
