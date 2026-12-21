"""已对齐字段的多列记录比对。精确比较输入浮点值，不重排字段或猜测样本身份。

返回坐标均从 0 开始。共同非数值只描述空位分布，须回到原表核对缺失码。
单行候选至少三个不同的低频非零值。矩形候选以多列同一行距为线索，
可含例外并保留中间的空行。两者都只用于定位复核范围。
"""

import numpy as np


# 限制极端重复矩阵的内存和候选复算量。触限在覆盖记录里明确返回。
_MAX_POSTINGS = 1_000_000
_MAX_HITS = 10_000
_MAX_CELLS = 2_000_000
_MAX_SCAN = 20_000_000
_GAP = 16


def _skip(info, reason):
    info["partial"] = True
    if reason not in info["gaps"]:
        info["gaps"].append(reason)


def _levels(col):
    """单列排除零、低基数字段和等差序号。高频值仍参与复核，不作检索依据。"""
    rows = np.flatnonzero(np.isfinite(col) & (col != 0))
    values = col[rows]
    if len(values) >= 6:
        # 用原行号检查等差，避免把跳过缺失行的序号当作测量。
        steps = np.diff(values) / np.diff(rows)
        if np.all(steps == steps[0]):
            return None
    unique, counts = np.unique(values, return_counts=True)
    if not len(unique) or (len(values) >= 3 and len(unique) < 3):
        return None
    # 小样本保留出现两次的值，较大表只让每列最多出现 8 次且低频的值触发候选。
    rare = counts <= min(8, max(2, len(values) // 20))
    starts = np.cumsum(counts) - counts
    return unique[rare], counts[rare], starts[rare], rows, values


def _join(left, right, same):
    """按低频原值匹配行号。只展开同值的笛卡尔积，不生成整张两两距离表。"""
    _, il, ir = np.intersect1d(left[0], right[0], assume_unique=True, return_indices=True)
    if not len(il):
        return None
    nleft = left[1][il]
    nright = right[1][ir]
    sizes = nleft * nright
    offsets = np.cumsum(sizes) - sizes
    groups = np.repeat(np.arange(len(sizes)), sizes)
    rank = np.arange(len(groups)) - offsets[groups]
    # 还原同一取值下的左、右原始行号。
    lr = left[3][np.argsort(left[4], kind="stable")]
    rr = lr if same else right[3][np.argsort(right[4], kind="stable")]
    i = lr[left[2][il[groups]] + rank // nright[groups]]
    j = rr[right[2][ir[groups]] + rank % nright[groups]]
    if same:
        upper = i < j
        i, j = i[upper], j[upper]
    return i, j


def _index(x, y, same, info):
    """合并同一行对不同字段的投票，并保留每个字段能否用于定位。"""
    eligible_x = np.zeros(x.shape, dtype=bool)
    eligible_y = eligible_x if same else np.zeros(y.shape, dtype=bool)
    postings = []
    for c in range(x.shape[1]):
        left = _levels(x[:, c])
        right = left if same else _levels(y[:, c])
        if left is None or right is None:
            info["filtered_cols"].append(c)
            continue
        pair = _join(left, right, same)
        if pair is None:
            continue
        i, j = pair
        if info["postings"] + len(i) > _MAX_POSTINGS:
            _skip(info, f"同值配对量触限，从字段下标 {c} 起未继续索引。请按字段分组复查。")
            break
        eligible_x[i, c] = True
        eligible_y[j, c] = True
        postings.append(i * len(y) + j)
        info["postings"] += len(i)
    packed = np.concatenate(postings) if postings else np.empty(0, dtype=np.int64)
    keys, votes = np.unique(packed, return_counts=True)
    return keys // max(1, len(y)), keys % max(1, len(y)), votes, eligible_x, eligible_y


def _summarize(x, y, ex, ey, i, j, cols, direction):
    """复算命中字段内每格的状态，单边非数值作为例外，不加入有效数值分母。"""
    left = np.ix_(i, cols)
    right = np.ix_(j, cols)
    a, b = x[left], y[right]
    va, vb = np.isfinite(a), np.isfinite(b)
    valid = va & vb
    match = valid & (a == b)
    both = ~va & ~vb
    informative = match & ex[left] & ey[right]
    row, col = np.nonzero(~match & ~both)
    zeros = int((match & (a == 0)).sum())
    return {
        "kind": "block" if direction else "record",
        "direction": direction,
        "rows": np.column_stack((i, j)).tolist(),
        "cols": cols.tolist(),
        "hits": int(match.sum()),
        "valid": int(valid.sum()),
        "zero_pairs": zeros,
        "nonzero_hits": int(match.sum()) - zeros,
        "nonzero_valid": int(valid.sum()) - zeros,
        "numeric_rows": int(valid.any(axis=1).sum()),
        "complete_rows": int(valid.all(axis=1).sum()),
        "informative_hits": int(informative.sum()),
        "informative_rows": int(informative.any(axis=1).sum()),
        "both_missing": int(both.sum()),
        "one_missing": int((va ^ vb).sum()),
        "exceptions": np.column_stack((i[row], j[row], cols[col])).tolist(),
    }


def _diagonals(i, j, votes, direction):
    """相同错行数或倒序下，至少两条多字段记录可以提出一段候选区。"""
    strong = np.flatnonzero(votes >= 2)
    if not len(strong):
        return
    offsets = j - direction * i
    order = strong[np.lexsort((i[strong], offsets[strong]))]
    split = (np.diff(offsets[order]) != 0) | (np.diff(i[order]) > _GAP + 1)
    edges = np.r_[0, np.flatnonzero(split) + 1, len(order)]
    for group in np.flatnonzero(np.diff(edges) >= 2):
        part = order[edges[group]:edges[group + 1]]
        yield int(i[part[0]]), int(i[part[-1]]), int(offsets[part[0]])


def _block(x, y, ex, ey, i, j, first, last, direction):
    """按共同参与的字段找局部矩形。只沿整行无例外位置外扩，包括共同空行。"""
    a, b = x[i], y[j]
    va, vb = np.isfinite(a), np.isfinite(b)
    match = va & vb & (a == b)
    meaningful = match & ex[i] & ey[j]
    bad = ~match & (va | vb)
    core = slice(first, last + 1)
    # 宽表中同一行距常混有相隔几行、各自只撞中不同字段的记录。
    # 先看相邻或隔一行时有无至少两列共同命中，避免用外围巧合稀释真正的局部块。
    anchors = meaningful[core]
    consistent = np.zeros(len(anchors), dtype=bool)
    for step in (1, 2):
        joint = (anchors[:-step] & anchors[step:]).sum(axis=1) >= 2
        consistent[:-step] |= joint
        consistent[step:] |= joint
    bounds = np.flatnonzero(consistent)
    if len(bounds) >= 3:
        last = first + bounds[-1]
        first += bounds[0]
        core = slice(first, last + 1)
    # 每列至少两处低频实值，至少 2/3 的非零可比位置吻合。单侧缺失算失配。
    good = match & (a != 0)
    regular = good[core].sum(axis=0) >= 2 * bad[core].sum(axis=0)
    cols = np.flatnonzero(regular & (meaningful[core].sum(axis=0) >= 2))
    if len(cols) < 2:
        return None
    supported = meaningful[:, cols]
    if supported[core].sum() < 6 or supported[core].any(axis=1).sum() < 3:
        return None
    # 各字段都不能仅靠同一个值反复出现。
    varying = []
    for k in cols:
        values = a[core, k][meaningful[core, k]]
        if np.any(values != values[0]):
            varying.append(k)
    cols = np.asarray(varying, dtype=int)
    if len(cols) < 2:
        return None
    # 定位后纳入低频不足但有两个不同实值完全吻合的字段，保留原始矩形范围。
    extra = []
    exact = ~bad[core].any(axis=0) & (good[core].sum(axis=0) >= 2)
    exact[cols] = False
    for k in np.flatnonzero(exact):
        values = a[core, k][good[core, k]]
        if np.any(values != values[0]):
            extra.append(k)
    cols = np.union1d(cols, np.asarray(extra, dtype=int))
    changed = bad[:, cols].any(axis=1)
    lower = max(0, first - _GAP)
    upper = min(len(i), last + _GAP + 1)
    while first > lower and not changed[first - 1]:
        first -= 1
    while last + 1 < upper and not changed[last + 1]:
        last += 1
    span = slice(first, last + 1)
    result = _summarize(x, y, ex, ey, i[span], j[span], cols, direction)
    if result["informative_hits"] >= 6 and result["informative_rows"] >= 3:
        return result
    return None


def _store(hits, hit, info):
    """保留整组证据及全部异格。超出容量时不把截断的证据当成完整结果。"""
    cells = len(hit["rows"]) * len(hit["cols"])
    if len(hits) >= _MAX_HITS or info["output_cells"] + cells > _MAX_CELLS:
        _skip(info, "记录候选超出输出容量，余下区段或行对未列出。请缩小字段范围复查。")
        return False
    hits.append(hit)
    info["output_cells"] += cells
    return True


def compare_records(x, y, *, same=False):
    """比较两张按字段对齐的数值表。same=True 时仅取同表上三角。

    返回 (候选列表, 覆盖字典)。行对、字段和例外三元组均为传入矩阵的 0 基下标。
    partial 仅指容量触限，未触限也只覆盖下列检索规则。精确匹配基于输入的浮点
    表示，长整数、文本编码与不同缺失码须核原件。
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError("记录比对要求按同一顺序对齐字段的两个二维数组")
    if same and not np.array_equal(x, y, equal_nan=True):
        raise ValueError("same=True 时两侧必须是同一份记录")
    info = {
        "partial": False, "gaps": [], "filtered_cols": [],
        "rows_x": len(x), "rows_y": len(y), "fields": x.shape[1],
        "same": bool(same), "postings": 0, "seed_pairs": 0, "output_cells": 0, "scan_cells": 0,
        "scope": "按字段原值精确检索。单行≥3个不同低频非零数，覆盖至少一半可比字段或达到 sparse_min。正倒序矩形≥2列、≥3行有依据、≥6个低频非零命中，锚点间隔最多16行。共同非数值未区分原始编码。",
    }
    hits = []
    if not len(x) or not len(y) or x.shape[1] < 2:
        return hits, info
    i, j, votes, ex, ey = _index(x, y, same, info)
    info["seed_pairs"] = len(i)
    # 表越宽，任取三列撞值的机会越多。按每行对平均投票数提高稀疏候选阈值。
    # 这是搜索策略，字段可能相互依赖，不据此计算概率或认定显著性。
    pair_count = len(x) * (len(x) - 1) // 2 if same else len(x) * len(y)
    avg = info["postings"] / max(1, pair_count)
    info["sparse_min"] = max(3, int(np.ceil(avg + 7 * np.sqrt(avg) + 2)))
    covered = set()
    # 先看成块的对应，避免逐人重复报告同一块。
    for direction in (1, -1):
        for lo, hi, offset in _diagonals(i, j, votes, direction):
            ii = np.arange(max(0, lo - _GAP), min(len(x), hi + _GAP + 1))
            jj = direction * ii + offset
            inside = (jj >= 0) & (jj < len(y))
            if same:
                inside &= ii < jj
            ii, jj = ii[inside], jj[inside]
            info["scan_cells"] += len(ii) * x.shape[1]
            if info["scan_cells"] > _MAX_SCAN:
                _skip(info, "矩形复算量触限，余下矩形未比较。请分字段复查。")
                break
            hit = _block(x, y, ex, ey, ii, jj, lo - ii[0], hi - ii[0], direction)
            if hit is None:
                continue
            if not _store(hits, hit, info):
                return hits, info
            covered.update(map(tuple, hit["rows"]))

    # 跨组重排、非连续抽取的记录按原行号单列，保留列内的每个异格。
    fields = np.arange(x.shape[1])
    comparable = np.ones(x.shape[1], dtype=bool)
    comparable[info["filtered_cols"]] = False
    for k in np.flatnonzero(votes >= 3):
        if (i[k], j[k]) in covered:
            continue
        a, b = x[i[k]], y[j[k]]
        usable = comparable & np.isfinite(a) & np.isfinite(b) & ((a != 0) | (b != 0))
        if votes[k] < info["sparse_min"] and 2 * votes[k] < usable.sum():
            continue
        shared = ex[i[k]] & ey[j[k]] & (a == b)
        if len(np.unique(a[shared])) < 3:
            continue
        hit = _summarize(x, y, ex, ey, i[[k]], j[[k]], fields, 0)
        if not _store(hits, hit, info):
            break
    return hits, info
