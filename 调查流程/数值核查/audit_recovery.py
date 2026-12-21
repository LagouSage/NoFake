"""接收常规限量后未尝试的向量对，按同一规则追加。分母与首次筛查分列。"""

from collections import Counter

import numpy as np

from audit_common import loc
from relations import detect
from screen import _aligned, _explain


def _execute(audit, tracker, a, b, index, axis, candidates, budget, cells):
    x = a.values.T if axis == "col" else a.values
    y = b.values.T if axis == "col" else b.values
    opt = audit.opt
    min_hits = opt["min_hits"]
    stats = Counter()
    keys = None
    if a is not b and axis == "col" and a.key_space and a.key_space == b.key_space:
        shared = [k for k in a.keys if k in b.keys]
        keys = (np.array([a.keys[k] for k in shared], int), np.array([b.keys[k] for k in shared], int))
    used = 0
    completed = []
    for u, v in candidates[:budget]:
        if used + max(len(x[u]), len(y[v])) > cells:
            break
        same = a is b and u == v
        # 一次只追加完整的一对，沿用原搜索方向、长度和取值种类要求。
        for mode, d, i, j in _aligned(x[u], y[v], opt, same, keys, stats):
            stats["alignments"] += 1
            xx, yy = x[u, i], y[v, j]
            valid = np.isfinite(xx) & np.isfinite(yy) & ((xx != 0) | (yy != 0))
            if valid.sum() < min_hits:
                continue
            stats["effective"] += 1
            levels = min(np.unique(xx[valid]).size, np.unique(yy[valid]).size)
            if levels < 4:
                continue
            results = detect(xx, yy, rtol=opt["rtol"], atol=opt["atol"], min_hits=min_hits, _levels=levels)
            tracker.touch(a, axis, u, i, valid)
            tracker.touch(b, axis, v, j, valid)
            stats["searched"] += 1
            for r in results:
                item, rows = _explain(a, b, axis, u, v, mode, d, i, j, xx, yy, r)
                audit.add(
                    "recovery",
                    f"常规触限补查 {item['left'][0]} ↔ {item['right'][0]} "
                    f"{item['kind']} {item['hits']}/{item['valid']}",
                    [loc(a), loc(b)],
                    dict(item, cells=rows, area_pair=index),
                    weight=len(rows),
                    state="review"
                    if item.get("overlap_cells")
                    or item.get("low_diversity")
                    or item["kind"] == "near_copy"
                    or mode == "sorted"
                    else "candidate",
                )
                stats["rules"] += 1
        used += max(len(x[u]), len(y[v]))
        completed.append([u, v])
    stats["units_used"] = used
    return stats, completed


def recover(audit, tracker, checks, report):
    queue = []
    for (a, b), entry in zip(checks, report["checks"]):
        for axis in audit.opt["axes"]:
            info = entry.get(axis, {})
            for k in ("_pending", "_pending_self"):
                pending = info.pop(k, [])
                if not pending:
                    continue
                same = k == "_pending_self"
                left = (
                    info["eligible"][0] - info["self_vectors"] if same else info["possible"] - info["pairs"]
                )
                queue.append((a, b, entry["check"], axis, same, pending, left))
    # 限制自比的高位移开销。按剩余任务均摊，再把用不到的部分留给后面的表对。
    total = audit.pairs
    cells = audit.cells
    completed = searched = 0
    for j, (a, b, index, axis, same, candidates, full) in enumerate(queue):
        remaining = len(queue) - j
        quota = (total + remaining - 1) // remaining
        limit = (cells + remaining - 1) // remaining
        results = audit.run("recovery", _execute, audit, tracker, a, b, index, axis, candidates, quota, limit)
        stats, ids = results or (Counter(), [])
        total -= len(ids)
        cells -= stats["units_used"]
        completed += len(ids)
        searched += stats["searched"]
        hits = report["checks"][index][axis]
        hits["recovered_self" if same else "recovered"] = len(ids)
        hits["recovered_searches"] = hits.get("recovered_searches", 0) + stats["searched"]
        if not same:
            hits["recovered_positions"] = stats["positions_tested"]
        gaps = []
        if stats["short_unchecked"] or stats["lag_skipped"]:
            gaps.append("补查仍有位移未核")
        if len(ids) < full:
            gaps.append("剩余向量须分区或提高常规或专项配额")
        audit.log(
            "recovery",
            "自比向量" if same else "不同向量对",
            full,
            len(ids),
            scope=index,
            axis=axis,
            statistics=stats,
            completed_indices=ids,
            reason="，".join(gaps),
        )
    if queue:
        report["after_recovery"] = list(tracker.results())
        report["recovered_searches"] = searched
        audit.notes.append(
            f"常规限量后追加 {completed} 个向量或向量对，{searched} 次对齐进入连续规则。"
            "原始缺口保留，未查范围另见追加结果。"
        )
