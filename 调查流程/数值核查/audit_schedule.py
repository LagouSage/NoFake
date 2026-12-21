"""主批次的专项调度。每篇、每对单独分配预算，单项异常不掩盖其余结果。"""

from __future__ import annotations

from itertools import combinations, combinations_with_replacement, product
from pathlib import Path

import numpy as np

from audit_common import Audit, separate
from audit_discover import discover
from audit_followup import _advanced, _auto_sensitivity, mosaic_pair, requested
from audit_formulas import formulas, measurement
from audit_pair import compare_pair
from audit_panel import panel
from audit_rectangles import automatic, matrix_scan, oversized, regions


def _refs(s):
    refs = [s[k] for k in ("source", "left", "right", "alternate_left", "alternate_right") if k in s]
    if isinstance(s.get("sources"), list):
        refs.extend(s["sources"])
    return [v for v in refs if isinstance(v, dict)]


def _jobs(audit, inputs, groups):
    """只在所属单篇或对应论文对运行一次。显式跨篇引用按 ID 分流。"""
    from copy import deepcopy

    ids = {p["id"] for p in inputs}
    areas = [r for group in groups for r in group]
    for paper in inputs:
        pid = paper["id"]
        for i, item in enumerate(paper.get("audit", {}).get("checks", []), 1):
            task = deepcopy(item)
            refs = _refs(task)
            for ref in refs:
                ref.setdefault("paper", pid)
            target = {ref["paper"] for ref in refs} or {pid}
            if len(ids) == 1 and len(target) == 2:
                audit.notes.append(
                    f"登记 {i} {item.get('id', '')} 由论文对 {' × '.join(sorted(target))} 处理。"
                )
            if target == ids:
                name = f"登记 {pid} {i} {task.get('id', '')} {task.get('type', '')}"
                audit.run(name, requested, audit, areas, task)


def _paper(audit, paper, areas, notes):
    registry = paper.get("audit", {})
    figures = paper.get("figures", [])
    for f in figures:
        if f.get("error"):
            audit.problem("figure", Path(f["path"]).name + " " + f["error"])
    for a in areas:
        audit.run("formula", formulas, audit, a)
        audit.run("measurement", measurement, audit, a)
    audit.run("oversized", oversized, audit, paper, notes)
    seen = set()
    for task in registry.get("checks", []) + registry.get("panels", []):
        if "id" in task:
            name = str(task["id"])
            if not name.strip() or name in seen:
                audit.problem("registry", "登记编号重复或为空 " + name)
            seen.add(name)
    # 显式指定原格与模型的检查不参与探索性排序，也不改变其他检查的阈值。
    for i, task in enumerate(registry.get("panels", []), 1):
        audit.run(f"图表 {i} {task.get('id', '')}", panel, audit, areas, figures, task)
    if registry.get("figure_note"):
        audit.notes.append("图表登记说明　" + registry["figure_note"])
    if not figures and not registry.get("panels"):
        audit.notes.append("未登记发表图或观测面板，仅在已选原表内搜索汇总关系。")
    for f in figures:
        if "error" in f or f["path"].lower().endswith(".pdf"):
            continue
        linked = any(
            isinstance(s, dict)
            and isinstance(s.get("observed"), dict)
            and isinstance(s["observed"].get("plot"), dict)
            and s["observed"]["plot"].get("file") in (f["path"], Path(f["path"]).name)
            for p in registry.get("panels", [])
            if isinstance(p.get("series"), list)
            for s in p["series"]
        )
        if not linked:
            audit.notes.append(Path(f["path"]).name + " 未登记图框，未作图表配对。")
        audit.log(
            "figure_registry",
            "非 PDF 文件",
            1,
            int(linked),
            scope={"path": f["path"]},
            reason="" if linked else "未登记数值面板，核图种并按需补图框",
        )
    audit.run("discovery", discover, audit, paper, areas)


def _matrix(audit, checks, report):
    if not audit.opt["axes"]:
        return
    for (a, b), c in zip(checks, report["checks"]):
        if a is not b:
            continue
        limited = any(
            c.get(axis, {}).get("pairs", 0) < c.get(axis, {}).get("possible", 0) for axis in audit.opt["axes"]
        )
        if limited or a.values.size >= 100000:
            audit.run("matrix", matrix_scan, audit, a)


def _spread(n, limit):
    if n <= limit:
        return range(n)
    return np.linspace(0, n - 1, limit, dtype=int).tolist()


def _pairs(audit, checks):
    if not audit.opt["axes"]:
        audit.notes.append("axes 为空，跳过方向依赖的自动专项。")
        return
    # 按每个区域对的长度和方向分摊。权重只影响先后，所有跳过项可追到区域索引。
    eligible = [
        (i, a, b)
        for i, (a, b) in enumerate(checks)
        if (
            min(max(a.values.shape), max(b.values.shape)) >= 8
            or (min(len(a.values), len(b.values)) >= 4 and min(len(a.columns), len(b.columns)) >= 3)
        )
    ]
    n = len(eligible)
    indices = _spread(n, audit.pairs)
    audit.log(
        "pair",
        "待查区域对",
        n,
        len(indices),
        included=[eligible[k][0] for k in indices] if len(indices) < n else "全部",
    )
    remaining = audit.pairs
    cells = audit.cells
    for order, k in enumerate(indices):
        i, a, b = eligible[k]
        m = len(indices) - order
        q = remaining // m
        c = cells // m
        before = len(audit.tasks)
        audit.run("patterns", compare_pair, audit, a, b, i, q, c)
        current = [r for r in audit.tasks[before:] if r["kind"] == "patterns" and "axis" in r]
        remaining -= max([r["done"] for r in current] + [0])
        cells -= max(
            [
                r["done"]
                * max(
                    a.values.shape[0 if r["axis"] == "col" else 1],
                    b.values.shape[0 if r["axis"] == "col" else 1],
                )
                for r in current
            ]
            + [0]
        )


def _mosaics(audit, checks):
    if not audit.opt["axes"]:
        return
    # 单张表以空行、列分开的矩形也进入换轴与位移检查。限制矩形对生成量。
    work = []
    minimum = audit.opt["min_hits"]
    for i, (a, b) in enumerate(checks):
        if a is not b:
            if min(a.values.size, b.values.size) >= minimum and separate(a, b):
                work.append((i, a, b))
            continue
        if len(audit.opt["axes"]) < 2:
            continue
        parts = []
        for r in regions(a):
            if r.values.size < minimum:
                continue
            if len(parts) >= 32 * audit.scale:
                audit.problem("mosaic", f"区域 {i} 分块数量超限，指定要比对的矩形")
                break
            parts.append(r)
        for u, v in combinations(parts, 2):
            work.append((f"{i} / {u.source['range']} × {v.source['range']}", u, v))
    limit = min(audit.pairs, 48 * audit.scale)
    visited = []
    done = 0
    for k in _spread(len(work), limit):
        i, a, b = work[k]
        size = a.values.size + b.values.size
        if (
            audit.used["mosaic"] + size > audit.cells
            or max(a.values.size, b.values.size) > 100000 * audit.scale
        ):
            continue
        audit.used["mosaic"] += size
        before = len(audit.errors)
        audit.run("mosaic", mosaic_pair, audit, a, b, i)
        if len(audit.errors) == before:
            done += 1
            visited.append(i)
    if work:
        audit.log(
            "mosaic_dispatch",
            "非重叠区域对",
            len(work),
            done,
            visited=visited,
            reason="按表对分批指定 mosaic 或放宽预算" if done < len(work) else "",
        )


def run(folder, inputs, groups, notes, opt, report, tracker):
    with (folder / "audit.jsonl").open("x", encoding="utf-8") as f:
        audit = Audit(opt, f)
        if opt["audit_mode"] == "off":
            audit.problem("disabled", "专项已关闭，含手工登记项在内均未执行")
            return audit.finish()
        audit.run("checks", _jobs, audit, inputs, groups)
        if len(inputs) == 1:
            audit.run("paper", _paper, audit, inputs[0], groups[0], notes[0])
            checks = list(combinations_with_replacement(groups[0], 2))
        else:
            checks = list(product(*groups))
        if not checks:
            audit.notes.append("没有两端可比较的常规原表区域。")
            return audit.finish()
        from audit_recovery import recover

        audit.run("recovery", recover, audit, tracker, checks, report)
        if opt["axes"]:
            audit.run("rectangles", automatic, audit, groups)
        audit.run("matrix", _matrix, audit, checks, report)
        audit.run("patterns", _pairs, audit, checks)
        audit.run("mosaic", _mosaics, audit, checks)
        audit.run("followup", _advanced, audit, checks, folder)
        if not report["kinds"] and opt["axes"]:
            audit.run("sensitivity", _auto_sensitivity, audit, checks)
        return audit.finish()
