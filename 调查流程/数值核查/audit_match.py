"""同一组观测位置比较全部假设，保留原模型、例外和不唯一的配对。"""

from __future__ import annotations

import numpy as np


def compare(expected, observed, error):
    x, y = np.asarray(expected, float), np.asarray(observed, float)
    if x.shape != y.shape or not len(y):
        raise ValueError("比较两端形状不同或为空")
    eps = np.broadcast_to(np.asarray(error, float), y.shape)
    if (eps < 0).any() or not np.isfinite(eps).all():
        raise ValueError("需要非负、有限的误差上限")
    usable = np.isfinite(y)
    if not usable.any():
        raise ValueError("观测位置无实值")
    valid = usable & np.isfinite(x)
    d = np.abs(y - x)
    hit = valid & (d <= eps)
    score = np.where(valid, d / np.maximum(eps, 1e-15), 1e8)
    return dict(
        points=int(y.size),
        observed=int(usable.sum()),
        valid=int(valid.sum()),
        hits=int(hit.sum()),
        all=bool(hit.sum() == usable.sum()),
        max_error=float(d[valid].max()) if valid.any() else None,
        rms=float(np.sqrt(np.mean(d[valid] ** 2))) if valid.any() else None,
        cost=float(np.minimum(score[usable], 1e8).mean()),
    )


def at_offset(x, delta, n=None):
    """第 i 个公开位置与第 i+delta 行原始量比较。禁止卷绕、压缩或截掉例外。"""
    y = np.full(len(x) if n is None else n, np.nan)
    i = np.arange(len(y))
    use = (i + delta >= 0) & (i + delta < len(x))
    y[use] = np.asarray(x)[i[use] + delta]
    return y


def assign(candidates, observed, errors):
    """按整条序列而非单指标分配，先最大化全符合条数，再按误差排序。"""
    from scipy.optimize import linear_sum_assignment

    k = len(observed)
    if k > 60 or not k or len(candidates) < k or len(candidates) > 128:
        raise ValueError("组数或备选列数超限，请按面板分组")
    scores = [[compare(x, y, e) for x in candidates] for y, e in zip(observed, errors)]
    cost = np.array([[min(s["cost"], 1) + (0 if s["all"] else k + 1) for s in group] for group in scores])
    _, best = linear_sum_assignment(cost)
    complete = all(row[j]["all"] for row, j in zip(scores, best))
    # 移除每条最优边再求一次，任何完整的一对一替代均记为歧义。
    ambiguous = False
    if complete:
        for i, j in enumerate(best):
            other = cost.copy()
            other[i, j] = 1e9
            _, p = linear_sum_assignment(other)
            if p[i] != j and all(row[t]["all"] for row, t in zip(scores, p)):
                ambiguous = True
                break
    return dict(
        order=best.tolist(),
        scores=scores,
        complete=complete,
        ambiguous=ambiguous,
        stated=all(row[i]["all"] for i, row in enumerate(scores)),
    )


def directions(x, y, errors):
    """按登记的组别给出两组差值，仅在超过读图不确定度时列出反向位置。"""
    if len(x) != 2:
        return {}
    dx = np.asarray(x[1]) - np.asarray(x[0])
    dy = np.asarray(y[1]) - np.asarray(y[0])
    err = np.asarray(errors[0]) + np.asarray(errors[1])
    return dict(
        source_second_minus_first=dx,
        figure_second_minus_first=dy,
        reversed=np.flatnonzero((dx * dy < 0) & (np.abs(dy) > err) & (np.abs(dx) > err)).tolist(),
    )
