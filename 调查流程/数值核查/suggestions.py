"""向量对无法穷举时，按相同位置的短段特征提名远距离候选。

返回的是要交给 relations.detect 复算的向量下标。签名碰撞、票数和排序
均不构成发现，未入选的向量对也无法据此排除。所有下标从 0 开始。
"""

import numpy as np

from matrix import signature


# 一次排序只容纳一小组起点，避免分配“向量数的平方”大小的数组。
_CHUNK = 100_000
_BUCKET = 10
_MAX_VOTES = 1_000_000
_BAD = np.iinfo(np.uint64).max
_END, _BEGIN = np.tril_indices(_BUCKET, -1)


def _key(data, start, stop, middle, end, mode):
    """生成一组起点的签名，按行存起点、列存向量。取整只用于初筛。"""
    a = data[:, start:stop].T
    b = data[:, start+middle:stop+middle].T
    c = data[:, start+end:stop+end].T
    good = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
    if mode in ("shift", "scale"):
        key, _ = signature(a, b, c, mode)
    elif mode == "affine":
        # 三点的差值比在同时平移和缩放后不变，跳过只有一两个取值的三元组。
        with np.errstate(all="ignore"):
            ratio = (b - a) / (c - a)
        good &= np.isfinite(ratio) & (b != a) & (b != c)
        key = (ratio.view(np.uint64) + (1 << 32)) >> 33
    else:
        # 对尾数扰动用较粗的原值索引。每个数只取符号、指数与前八位尾数。
        def coarse(values):
            return (values.view(np.uint64) + (1 << 43)) >> 44

        good &= (a != 0) & (b != 0) & (c != 0)
        key = (coarse(a) << 40) | (coarse(b) << 20) | coarse(c)
    # 等步长编号和全常量没有定位能力。
    with np.errstate(all="ignore"):
        good &= (b - a) * end != (c - a) * middle
    key[~good] = _BAD
    return key


def _collisions(keys, nx, ny, same, joined, info):
    """只展开同起点、同签名的小组。跨表时左表排在前，跳过同侧配对。"""
    order = np.argsort(keys, axis=1, kind="stable")
    values = np.take_along_axis(keys, order, axis=1)
    tied = (values[:, 1:] == values[:, :-1]) & (values[:, :-1] != _BAD)
    if not tied.any():
        return None
    edges = np.diff(np.pad(tied.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    rows, starts = np.nonzero(edges == 1)
    stops = np.nonzero(edges == -1)[1] + 1
    if joined:
        # 稳定排序使同一组里左表在前、右表在后。
        cross = (order[rows, starts] < nx) & (order[rows, stops - 1] >= nx)
        rows, starts, stops = rows[cross], starts[cross], stops[cross]
    sizes = stops - starts
    small = sizes <= _BUCKET
    info["skipped_buckets"] += int((~small).sum())
    if not small.any():
        return None
    # 预先列出短组的全部上三角配对，按组长截取，保留原始向量下标。
    rows, starts, sizes = rows[small], starts[small], sizes[small]
    counts = sizes * (sizes - 1) // 2
    group = np.repeat(np.arange(len(counts)), counts)
    rank = np.arange(len(group)) - (np.cumsum(counts) - counts)[group]
    i = order[rows[group], starts[group] + _BEGIN[rank]]
    j = order[rows[group], starts[group] + _END[rank]]
    if joined:
        j -= nx
        use = (i < nx) & (j >= 0)
        if same:
            use &= i < j
        i, j = i[use], j[use]
    return i * ny + j


def _chunks(x, y, same, reverse, info):
    """按起点分块，不切断三元组。反向时先翻转右侧全长，再对齐前缀。"""
    width = min(x.shape[1], y.shape[1])
    modes = ["shift", "scale", "affine", "near_copy"]
    # 隔一列和跳过第三列可以绕过交替缺失或每隔三格的改动。
    # 长向量对跨步三元组优先查差值与比例，连续三元组仍查全部四类。
    jumps = modes if width <= 128 else modes[:2]
    patterns = [(1, 2, modes), (1, 3, jumps), (2, 4, jumps)]
    if width <= 128:
        patterns.append((2, 3, jumps))
    info["patterns"] = [dict(triplet=[0, m, e], modes=k) for m, e, k in patterns if e < width]
    for spec in info["patterns"]:
        _, mid, end = spec["triplet"]
        for mode in spec["modes"]:
            for rev in range(1 + int(reverse)):
                right = y[:, ::-1] if rev else y
                joined = bool(rev or not same)
                step = max(1, _CHUNK // (len(x) + (len(y) if joined else 0)))
                for start in range(0, width - end, step):
                    stop = min(start + step, width - end)
                    key = _key(x, start, stop, mid, end, mode)
                    if joined:
                        right_key = _key(right, start, stop, mid, end, mode)
                        key = np.concatenate((key, right_key), axis=1)
                    info["signatures"] += key.size
                    info["eligible"] += int((key != _BAD).sum())
                    pairs = _collisions(key, len(x), len(y), same, joined, info)
                    if pairs is None or not len(pairs):
                        continue
                    # 整块保留或整块暂停，不因为向量行号较大而丢掉同一组的后半段。
                    if info["votes"] + len(pairs) > _MAX_VOTES:
                        info["stopped_before"] = dict(reverse=bool(rev), mode=mode,
                                                      triplet=[0, mid, end], start=start)
                        info["gaps"].append("短段签名配对量触限，未继续收集候选")
                        return
                    info["votes"] += len(pairs)
                    yield pairs


def suggest(x, y, *, same, limit, reverse):
    """返回按短段命中数排序的 (x 行号, y 行号) 和覆盖字典。同表只取 i < j。

    只对齐原序起点及可选的右侧倒序起点，不覆盖任意错位、按键或重排。
    限制同签名组大小和总票数，时间主要取决于输入总格数和向量数的对数。
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("候选检索需要两个二维数值数组")
    if same and not np.array_equal(x, y, equal_nan=True):
        raise ValueError("same=True 时两侧必须是同一份记录")
    if not isinstance(limit, (int, np.integer)) or limit < 0:
        raise ValueError("limit 必须是非负整数")
    possible = len(x) * (len(x) - 1) // 2 if same else len(x) * len(y)
    info = dict(exhaustive=False, partial=False, gaps=[], limit=int(limit),
                possible_pairs=possible, candidate_pairs=0, selected=0, reverse=bool(reverse),
                max_bucket=_BUCKET, max_votes=_MAX_VOTES, skipped_buckets=0,
                signatures=0, eligible=0, votes=0,
                scope="同起点三元组按签名命中数提名，倒序时先翻转右侧全长。非穷举，未入选不作阴性。")
    if not possible or min(x.shape[1], y.shape[1]) < 3:
        return [], info
    votes = list(_chunks(x, y, same, reverse, info))
    if info["skipped_buckets"]:
        info["gaps"].append(f"有 {info['skipped_buckets']} 组同位置签名超过 {_BUCKET} 条，未展开")
    selected = []
    if votes:
        # 明确用行号打破同票，重复运行不受哈希顺序影响。
        pairs, counts = np.unique(np.concatenate(votes), return_counts=True)
        rank = np.argsort(-counts, kind="stable")[:limit]
        selected = [divmod(int(pair), len(y)) for pair in pairs[rank]]
        info["candidate_pairs"] = len(pairs)
        info["selected"] = len(selected)
        if len(pairs) > limit:
            info["gaps"].append(f"{len(pairs)} 对短段候选中仅提名 {len(selected)} 对供复算")
    info["partial"] = bool(info["gaps"])
    return selected, info
