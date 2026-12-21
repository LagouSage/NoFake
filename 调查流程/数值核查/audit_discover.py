"""无页码、表名提示的线性分组柱图及相邻均值/误差列配对。"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

from audit_common import loc, piece, separate
from audit_formulas import decimal_step
from audit_match import assign, at_offset, compare, directions
from audit_plot import pdf_bars
from audit_rectangles import bands, regions


def normal(label):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", str(label or "")).casefold())


def header(a):
    if a.first <= 1:
        return [""] * len(a.columns)
    return [str(a.raw[a.first - 2][c - 1] or "").strip() for c in a.columns]


def _matrix(r):
    """只用矩形内实值。相邻表头、行名用作文本标识，绝不作拟合读数。"""
    h = len(r.values)
    if r.columns[0] <= 1 or r.first <= 1 or not np.isfinite(r.values).all():
        return
    heads = header(r)
    labels = [str(r.raw[i][r.columns[0] - 2] or "").strip() for i in range(r.first - 1, r.first - 1 + h)]
    for reverse in (False, True):
        x = r.values.T if reverse else r.values
        if not (2 <= len(x) <= 8 and 3 <= x.shape[1] <= 100):
            continue
        groups, metrics = (heads, labels) if reverse else (labels, heads)
        if any(
            "" in set(map(normal, seq)) or len(set(map(normal, seq))) != len(seq) for seq in (groups, metrics)
        ):
            continue
        yield dict(area=r, labels=groups, headers=metrics, values=x, transpose=reverse)


def _labels(labels, legends):
    left, right = list(map(normal, labels)), list(map(normal, legends))
    if not all(right) or len(set(right)) != len(right):
        return
    order = [left.index(t) if t in left else -1 for t in right]
    if order.count(-1) > 1:
        return
    residual = None
    if -1 in order:
        residual = order.index(-1)
        order[residual] = next(i for i in range(len(order)) if i not in order)
    return order, residual


def _bar_match(bar, item):
    # 指标先按名称定位，完整组别用相同置换，不允许逐根选择最有利的数。
    labels = _labels(item["labels"], bar["labels"])
    if not labels:
        return
    order, residual = labels
    columns = list(map(normal, item["headers"]))
    dest = list(map(normal, bar["headers"]))
    if sorted(columns) != sorted(dest):
        return
    idx = [columns.index(t) for t in dest]
    x = item["values"][order][:, idx]
    y = bar["values"]
    eps = [bar["uncertainty"]] * len(y)
    match = assign(x, y, eps)
    a = item["area"]
    cells = [[a.cell(j, i) if item["transpose"] else a.cell(i, j) for j in idx] for i in order]
    return dict(
        table=loc(a),
        labels=[item["labels"][i] for i in order],
        inferred_label=residual,
        coordinates=cells,
        source=x,
        stats=match,
        stated_difference=y - x,
        reassigned_difference=y - x[match["order"]],
        direction=directions(x, y, eps),
    )


def _bars(audit, figures, matrices):
    pdfs = [s for s in figures if s["path"].lower().endswith(".pdf") and "error" not in s]
    if not pdfs:
        return
    import pymupdf

    for f in pdfs:
        src = {k: f[k] for k in ("path", "sha256", "paper")}
        found = linked = checked = 0
        with pymupdf.open(f["path"]) as doc:
            pages = len(doc)
            count = min(pages, 250 * audit.scale)
            for p in range(count):
                extracted = audit.run("pdf_paths", lambda idx=p: list(pdf_bars(doc[idx])))
                if extracted is None:
                    continue
                checked += 1
                for bar in extracted:
                    found += 1
                    options = matrices.get(bar["values"].shape, [])
                    data = []
                    for m in options:
                        if audit.used["pdf_tables"] >= audit.pairs:
                            audit.problem(
                                "pdf_tables", f"{Path(f['path']).name} p.{p + 1} 配对触限，请登记图框"
                            )
                            break
                        audit.used["pdf_tables"] += 1
                        matched = _bar_match(bar, m)
                        if matched:
                            data.append(matched)
                    if not data:
                        audit.log(
                            "bar_link",
                            "面板",
                            1,
                            0,
                            scope=dict(src, page=p + 1, bbox=bar["bbox"]),
                            reason="未找到同形、指标及图例相符的表",
                            headers=bar["headers"],
                            labels=bar["labels"],
                        )
                        continue
                    linked += 1
                    for m in data:
                        stats = m["stats"]
                        swap = stats["complete"] and not stats["stated"]
                        if len(data) > 1 or stats["ambiguous"]:
                            state = "review"
                            text = "多种配对可比，核表名与图例"
                        elif swap:
                            state = "candidate"
                            text = "图例与源表组别对调可还原"
                        elif stats["stated"]:
                            state = "compatible"
                            text = "按图例在读图误差内符合"
                        else:
                            state = "unresolved"
                            text = "现有整组配对未还原"
                        old = sum(row[i]["hits"] for i, row in enumerate(stats["scores"]))
                        best = [row[j] for j, row in zip(stats["order"], stats["scores"])]
                        new = sum(row["hits"] for row in best)
                        m.update(
                            plot=bar,
                            page=p + 1,
                            possible_tables=len(data),
                            stated_hits=old,
                            best_hits=new,
                            max_error=max(t["max_error"] for t in best),
                            note="图例按规范化文本定位，至多一个组别以剩余项推定。须核图注和正文对组名的定义。"
                            "路径序号、子路径号及组别下标从 0 开始。",
                        )
                        audit.add(
                            "bar_mapping",
                            f"p.{p + 1} / {m['table']['sheet']} {text}，原序 {old}，重配 {new}/{bar['values'].size}",
                            [dict(src, page=p + 1), m["table"]],
                            m,
                            state=state,
                            weight=bar["values"].size,
                        )
            audit.log(
                "pdf_paths",
                "读取路径的页",
                pages,
                checked,
                scope=src,
                detected=found,
                linked=linked,
                details="页数仅指解析路径。自动配对限线性多色分组矩形，其他图形需登记。",
            )
            audit.log("bar_mapping", "已识别面板", found, linked, scope=src)


def _summary(a):
    headings = list(map(normal, header(a)))
    for i, v in enumerate(headings[:-1]):
        if v not in ("mean", "average", "均值", "平均值", "均数"):
            continue
        kind = {
            "standarddeviation": "sd",
            "sd": "sd",
            "标准差": "sd",
            "sem": "sem",
            "se": "sem",
            "标准误": "sem",
            "standarderror": "sem",
            "standarderrorofthemean": "sem",
        }.get(headings[i + 1])
        if kind and len(a.values) >= 6:
            yield piece(a, 0, len(a.values), i, i + 2), kind


def _summary_areas(a):
    """以均值连续段为分母。误差首尾缺失或中间断行仍保留其原始位置。"""
    from rng_sources import runs

    h, w = a.values.shape
    if h < 6 or w < 2:
        return
    for i in range(w - 1):
        if a.columns[i + 1] != a.columns[i] + 1:
            continue
        for start, end in runs(np.isfinite(a.values[:, i])):
            if end - start < 6 or a.first + start <= 1:
                continue
            block = piece(a, start, end, i, i + 2)
            yield from _summary(block)


def _error_pair(audit, s, kind, options):
    y, e = s.values.T
    valid = np.isfinite(e)
    n = len(e)
    if valid.sum() < max(6, 0.7 * n) or not np.isfinite(y).all():
        audit.log("summary_link", "均值列", 1, 0, scope=loc(s), reason="连续均值不足或误差列缺失过多")
        return
    matched = []
    tested = total = 0
    for raw in options:
        if not separate(raw, s):
            continue
        total += 1
        if (
            audit.used["summary_pairs"] >= audit.pairs
            or audit.used["summary_cells"] + raw.values.size > audit.cells
        ):
            continue
        audit.used["summary_pairs"] += 1
        audit.used["summary_cells"] += raw.values.size
        x = raw.values
        k = x.shape[1]
        if not np.isfinite(x).all():
            continue
        tested += 1
        # 末位半步仅作为数值搜索窗。整数计数不自动放宽半个单位。
        q = decimal_step(x.ravel())
        tol = (q / 2 if q and q < 1 else 0) + audit.opt["atol"]
        scale = np.maximum(abs(y), np.max(abs(x), axis=1))
        mean = x.mean(axis=1)
        anchor = compare(mean, y, tol + audit.opt["rtol"] * scale)
        if not anchor["all"] or len(np.unique(mean)) < 5:
            continue
        base = x.std(axis=1, ddof=1)
        fits = []
        for method, z in (
            (kind, base if kind == "sd" else base / np.sqrt(k)),
            ("sem" if kind == "sd" else "sd", base / np.sqrt(k) if kind == "sd" else base),
        ):
            for offset in (0, -1, 1, -2, 2, -3, 3):
                expected = at_offset(z, offset)
                eps = tol * np.sqrt(k / (k - 1)) + np.nan_to_num(abs(e)) * audit.opt["rtol"]
                result = compare(expected, e, eps)
                fits.append(dict(method=method, offset=offset, **result))
        best = min(fits, key=lambda f: (-f["hits"], -f["valid"], f["cost"]))
        successes = [r for r in fits if r["all"]]
        shift = best["offset"]
        err = base if best["method"] == "sd" else base / np.sqrt(k)
        actual = base if kind == "sd" else base / np.sqrt(k)
        cells = []
        for i in range(n):
            j = i + shift
            exists = 0 <= j < n
            cells.append(
                dict(
                    raw=[raw.cell(i, c) for c in range(k)],
                    values=x[i],
                    mean_cell=s.cell(i, 0),
                    mean=y[i],
                    mean_diff=y[i] - mean[i],
                    error_cell=s.cell(i, 1),
                    reported=e[i],
                    same_row=actual[i],
                    same_diff=e[i] - actual[i],
                    mapped=[raw.cell(j, c) for c in range(k)] if exists else [],
                    alternate=err[j] if exists else None,
                    difference=e[i] - err[j] if exists else None,
                )
            )
        matched.append(
            dict(
                raw=loc(raw),
                summary=loc(s),
                method=kind,
                columns=k,
                mean=anchor,
                source_half_step=tol,
                baseline=fits[0],
                fits=fits,
                best=best,
                complete_models=len(successes),
                missing=[s.cell(i, 1) for i in np.flatnonzero(~valid)],
                cells=cells,
                note="均值逐行锁定原始列，再核误差列。offset 为原始量相对汇总的行差。"
                "仅比较源表，图上误差线与重复层级需另核。",
            )
        )
    audit.log(
        "summary_link",
        "原组与汇总对",
        total,
        tested,
        scope=loc(s),
        anchors=len(matched),
        reason="" if matched else "未找到逐行还原均值的完整原组",
    )
    for result in matched:
        best = result["best"]
        original = result["baseline"]
        result["anchors"] = len(matched)
        state = (
            "review"
            if len(matched) > 1 or result["complete_models"] > 1
            else "compatible"
            if original["all"]
            else "candidate"
            if best["all"]
            else "unresolved"
        )
        title = (
            f"{s.source['sheet']} {s.source['range']} 均值 {n}/{n}，{kind.upper()} 原位 "
            f"{original['hits']}/{original['observed']}，{best['method'].upper()} 原组行差 {best['offset']:+d} "
            f"符合 {best['hits']}/{best['observed']}"
        )
        audit.add(
            "error_mapping", title, [result["raw"], loc(s)], result, state=state, weight=n * result["columns"]
        )


def discover(audit, paper, areas):
    matrices = defaultdict(list)
    groups = defaultdict(list)
    summaries = []
    for a in areas:
        if a.values.size <= 2000000:
            summaries.extend(_summary_areas(a))
        else:
            audit.problem("discovery", f"超大矩形需登记目标表及范围 {loc(a)}")
        for j, r in enumerate(regions(a)):
            if j >= audit.pairs:
                audit.problem("discovery", f"识别矩形数触限 {loc(a)}")
                break
            h, w = r.values.shape
            if min(h, w) <= 8 and max(h, w) <= 100:
                for item in _matrix(r):
                    matrices[item["values"].shape].append(item)
            if h < 6:
                continue
            for part in [r, *bands(r)]:
                if 2 <= len(part.columns) <= 12 and not list(_summary(part)):
                    groups[h].append(part)
    done = 0
    for s, kind in summaries:
        before = len(audit.errors)
        audit.run("error_mapping", _error_pair, audit, s, kind, groups[len(s.values)])
        done += int(len(audit.errors) == before)
    audit.log(
        "summary_discovery",
        "已分流的均值与误差表头组",
        len(summaries),
        done,
        possible_sources=sum(map(len, groups.values())),
    )
    figures = paper.get("figures", [])
    if figures:
        audit.run("bar_mapping", _bars, audit, figures, matrices)
