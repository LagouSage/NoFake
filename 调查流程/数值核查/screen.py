"""逐个工作表对执行，检查量按表对与方向分配，避免批次前几篇吃完后续预算。"""
from itertools import chain, islice

import numpy as np
from openpyxl.utils import get_column_letter

from records import compare_records
from relations import detect, masks
from suggestions import suggest


def _pairs(left, right, same):
    # 从同位置向两侧扩展。数量过多时每张表仍能查到邻列和同位置。
    for d in range(1 if same else 0, max(len(left), len(right))):
        for i in range(min(len(left), len(right) - d)):
            yield left[i], right[i + d]
        if d and not same:
            for j in range(min(len(right), len(left) - d)):
                yield left[j + d], right[j]


def _lag_votes(x, y, same_vector, base, extra, stats, minimum=6, affine=False):
    """用低频实值、差、比和三点的相对位置提名有符号偏移量。"""
    if not extra or min(len(x), len(y)) < minimum or max(len(x), len(y)) <= base + minimum:
        return []
    votes = []
    with np.errstate(all="ignore"):
        dx, dy = np.diff(x), np.diff(y)
        features = [(x, y), (dx, dy), (x[1:] / x[:-1], y[1:] / y[:-1])]
        if min(len(x), len(y)) >= 16 or affine:
            # 仿射变换保留两个差的比。另设两种跨一格的三点模式，允许有散落的替换值。
            for m, n in ((1, 2), (1, 3), (2, 3)):
                features.append(tuple((v[m:len(v)-n+m]-v[:-n]) / (v[n:]-v[:-n]) for v in (x,y)))
    for mode, (a, b) in enumerate(features):
        # 指纹只负责提名。分箱边界、长串缺失和高频值会漏检，交回的规则仍逐格复算。
        data = np.concatenate((a, b))
        keep = np.isfinite(data) & (data != 0)
        if mode >= 2:
            keep &= data != 1
        indices = np.flatnonzero(keep)
        key = (data[indices].view(np.uint64) + (1 << 33)) >> 34
        order = np.argsort(key, kind="stable")
        key = key[order]
        idx = indices[order]
        if len(key) < 2:
            continue
        starts = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
        lens = np.diff(np.r_[starts, len(key)])
        ok = np.repeat(lens <= 8, lens)
        for step in range(1, min(8, int(lens.max()))):
            valid = ((key[:-step] == key[step:]) & (idx[:-step] < len(a)) &
                     (idx[step:] >= len(a)) & ok[:-step])
            shifts = idx[step:][valid] - len(a) - idx[:-step][valid]
            use = shifts > base if same_vector else np.abs(shifts) > base
            votes.extend(shifts[use].tolist())
    if not votes:
        return []
    values, counts = np.unique(votes, return_counts=True)
    candidates = sorted((-n, abs(d), int(d)) for d, n in zip(values, counts)
                        if n >= 3 and minimum-len(x)<=d<=len(y)-minimum)
    stats["lag_candidates"] += len(candidates)
    stats["lag_skipped"] += max(0, len(candidates) - extra)
    return [d for _, _, d in candidates[:extra]]


def _aligned(x, y, opt, same_vector, keys, stats):
    # 同一数列只查非零位移。倒序自比只取一半，以免一个格与自己或双方互换后重复计入。
    minimum = opt["min_hits"]
    for reverse in range(1 + opt["reverse"]):
        m = opt["lag"] if same_vector else opt["offset"]
        # 短向量直接穷举。长短混排时也查近端并明确登记没有覆盖的远处位置。
        short = not same_vector and min(len(x), len(y)) <= opt.get("short_span", 15)
        if short:
            m = max(m, opt.get("short_span", 15))
        start = 1 if same_vector and not reverse else -min(m, len(x) - minimum)
        end = min(m, len(y) - minimum)
        extra = []
        if (same_vector and not reverse) or min(len(x), len(y)) >= 16 or short:
            # 翻转后的自比可在中心两侧错位。原序自比只查正向一次。
            extra = _lag_votes(x, y[::-1] if reverse else y, same_vector and not reverse,
                               m, opt["extra_lags"], stats,
                               minimum * (2 if same_vector and reverse else 1), short)
        if not same_vector:
            total = len(x) + len(y) - 2 * minimum + 1
            stats["positions_possible"] = stats.get("positions_possible", 0) + total
            stats["positions_tested"] = stats.get("positions_tested", 0) + end - start + 1 + len(extra)
            if short:
                missing = total - (end - start + 1) - len(extra)
                stats["short_unchecked"] = stats.get("short_unchecked", 0) + missing
        for d in chain(range(start, end + 1), extra):
            n = min(len(x) + min(d, 0), len(y) - max(d, 0))
            if same_vector and reverse:
                n //= 2
            if n < minimum:
                continue
            i = np.arange(n) - min(d, 0)
            j = np.arange(n) + max(d, 0)
            if reverse:
                j = len(y) - 1 - j
            mode = "reverse" if reverse else ("voted" if d in extra else "order")
            yield mode, d, i, j
    if not same_vector and keys is not None and len(keys[0]) >= minimum:
        yield "key", 0, *keys
    if not same_vector and opt["sorted_values"]:
        # 排序只检验数值多重集，不能用来主张两组对象按原顺序对应。
        i = np.flatnonzero(np.isfinite(x))
        j = np.flatnonzero(np.isfinite(y))
        if len(i) == len(j) and len(i) >= minimum:
            yield "sorted", 0, i[np.argsort(x[i], kind="stable")], j[np.argsort(y[j], kind="stable")]


def _pair_cell(area, axis, vector, pos):
    row, col = (pos, vector) if axis == "col" else (vector, pos)
    return area.cell(row, col), area.value(row, col), area.formula(row, col)


def _number(val):
    return float(val) if np.isfinite(val) else None


def _explain(a, b, axis, u, v, mode, d, i, j, x, y, rule):
    valid, match = masks(x, y, rule)
    with np.errstate(over="ignore", invalid="ignore"):
        pred = x * rule["a"] + rule["b"]
        error = y - pred
    lo, hi = rule["start"], rule["stop"]
    rows = []
    longest = streak = 0
    anchors = []
    for k in range(max(lo - 1, 0), min(hi + 1, len(i))):
        ca, va, fa = _pair_cell(a, axis, u, i[k])
        cb, vb, fb = _pair_cell(b, axis, v, j[k])
        state = "match" if match[k] else "exception"
        if not valid[k]:
            if x[k] == y[k] == 0:
                state = "both_zero"
            elif not np.isfinite(x[k]) and not np.isfinite(y[k]):
                state = "both_non_numeric"
            else:
                state = "unpaired"
        role = "inside"
        if k in rule["anchors"]:
            anchors.append([ca, cb])
            role = "anchor"
        if not lo <= k < hi:
            role = "neighbor"
        streak = streak + 1 if role != "neighbor" and match[k] else 0
        longest = max(longest, streak)
        rows.append([ca, cb, va, vb, _number(pred[k]), _number(error[k]), state, role, fa, fb])
    rng = slice(lo, hi)
    both = ~np.isfinite(x[rng]) & ~np.isfinite(y[rng])
    first, last = rows[int(lo > 0)], rows[hi - lo - 1 + int(lo > 0)]
    common = 0
    if a is b and u == v:
        common = len(set(i[rng]).intersection(j[rng]))
    stats = dict(rule, axis=axis, mode=mode, offset=d, longest=longest, overlap_cells=common,
                 left=[first[0], last[0]], right=[first[1], last[1]],
                 anchor_cells=anchors, hits_outside_anchors=int(match[rng].sum()) - len(anchors),
                 original_equal=int((valid[rng] & (x[rng] == y[rng])).sum()),
                 both_missing=int(both.sum()), zero_pairs=int(((x[rng] == 0) & (y[rng] == 0)).sum()),
                 one_missing=int((np.isfinite(x[rng]) ^ np.isfinite(y[rng])).sum()),
                 aligned_hits=int(match.sum()), aligned_valid=int(valid.sum()),
                 max_abs_hit_error=_number(np.abs(error[rng][match[rng]]).max()),
                 max_abs_error=_number(np.abs(error[rng][valid[rng]]).max()))
    return stats, rows


def _scan_axis(a, b, axis, opt, emit, coverage, tracker=None):
    same = a is b
    x = a.values.T if axis == "col" else a.values
    y = b.values.T if axis == "col" else b.values
    minimum = opt["min_hits"]
    left = np.flatnonzero(np.isfinite(x).sum(axis=1) >= minimum)
    right = left if same else np.flatnonzero(np.isfinite(y).sum(axis=1) >= minimum)
    possible = len(left) * (len(left) - 1) // 2 if same else len(left) * len(right)
    # 上限只限各表对本轴。过长向量再以配对长度计，触限明确转分块。
    size = min(x.shape[1], y.shape[1])
    limit = min(opt["max_pairs"], max(1, opt["max_cells"] // max(1, size)))
    stats = dict(vectors=[len(x), len(y)], eligible=[len(left), len(right)], possible=possible,
                 pairs=0, self_vectors=0, alignments=0, effective=0, rules=0,
                 lag_candidates=0, lag_skipped=0, low_levels=0, searched=0,
                 positions_possible=0, positions_tested=0, short_unchecked=0)
    # 两侧原始长度在同一个方向固定。未获配额的向量对也进入全体位移分母。
    stats["positions_all"] = int(possible * max(0,x.shape[1]+y.shape[1]-2*minimum+1)
                                 * (1+opt["reverse"]))
    coverage[axis] = stats
    keys = None
    if axis == "col" and not same and a.key_space and a.key_space == b.key_space:
        common = [k for k in a.keys if k in b.keys]
        keys = (np.array([a.keys[k] for k in common], dtype=int),
                np.array([b.keys[k] for k in common], dtype=int))
        stats["keys"] = dict(space=a.key_space, common=len(common),
                             unmatched=[len(a.keys) - len(common), len(b.keys) - len(common)])
        if len(common) < minimum:
            coverage["gaps"].append("可唯一对齐的键数小于 min_hits，未按键检测数列")
    pairs = list(islice(_pairs(left, right, same), limit))
    if possible > limit:
        # 额外从全轴签名提名，位置很远的向量也有机会进入逐格核验。
        def extra(xx, yy, name, rev):
            try:
                suggestions, stats[name] = suggest(xx, yy, same=same, limit=limit, reverse=rev)
                pairs.extend((left[i], right[j]) for i, j in suggestions)
            except Exception as err:
                coverage["gaps"].append(f"{axis} {name} 提名失败 {err}，邻近对继续")
                coverage["retry"] = True
        extra(x[left], y[right], "suggestions", opt["reverse"])
        if keys is not None and len(keys[0]) >= minimum:
            extra(x[np.ix_(left, keys[0])], y[np.ix_(right, keys[1])], "key_suggestions", False)
        pairs = list(dict.fromkeys(pairs))
    self_check = same and (opt["lag"] or opt["reverse"])
    if tracker is not None and opt.get("audit_mode","auto")!="off":
        # 只把未分配的向量交给补查，不改常规结果和它的覆盖分母。
        cap=min(4096,opt.get("audit_pairs",512)*(8 if opt.get("audit_mode")=="deep" else 1))
        if possible>len(pairs):
            assigned=set(pairs)
            more=((int(i),int(j)) for i,j in _pairs(left,right,same) if (i,j) not in assigned)
            stats["_pending"]=list(islice(more,cap))
        if self_check and limit<len(left):
            stats["_pending_self"]=[(int(k),int(k)) for k in left[limit:limit+cap]]
    own = ((i, i) for i in left[:limit]) if self_check else ()
    for u, v in chain(pairs, own):
        self_vector = same and u == v
        stats["self_vectors" if self_vector else "pairs"] += 1
        for mode, d, i, j in _aligned(x[u], y[v], opt, self_vector, keys, stats):
            stats["alignments"] += 1
            xx, yy = x[u, i], y[v, j]
            valid = np.isfinite(xx) & np.isfinite(yy) & ((xx != 0) | (yy != 0))
            if valid.sum() < minimum:
                continue
            stats["effective"] += 1
            levels = min(np.unique(xx[valid]).size, np.unique(yy[valid]).size)
            if levels < 4:
                stats["low_levels"] += 1
                continue
            results = detect(xx, yy, rtol=opt["rtol"], atol=opt["atol"], min_hits=minimum,
                             _levels=levels)
            stats["searched"] += 1
            if tracker is not None:
                tracker.touch(a, axis, u, i, valid)
                tracker.touch(b, axis, v, j, valid)
            for rule in results:
                stats["rules"] += 1
                emit(*_explain(a, b, axis, u, v, mode, d, i, j, xx, yy, rule))
    if stats["short_unchecked"]:
        coverage["gaps"].append(f"{axis} 长短向量混排还有 {stats['short_unchecked']} 个位移未查，分区或扩大 offset")
    if stats["lag_skipped"]:
        coverage["gaps"].append(f"{axis} 远距候选 {stats['lag_skipped']} 个未核，提高 extra_lags 或指定 offset")
    if stats["pairs"] < possible or (self_check and stats["self_vectors"] < len(left)):
        coverage["gaps"].append(f"{axis} 向量对 {stats['pairs']}/{possible}，自比 {stats['self_vectors']}"
                                f"。触限，请分区或用 matrix.py 补查")


def _record_cells(a, b, left, right, hit):
    cells = []
    different = 0
    for i, j in hit["rows"]:
        for k in hit["cols"]:
            u, v = left[k], right[k]
            x, y = a.values[i, u], b.values[j, v]
            va, vb = a.value(i, u), b.value(j, v)
            state = "match" if x == y else "exception"
            if x == y == 0:
                state = "both_zero"
            elif not np.isfinite(x) and not np.isfinite(y):
                state = "both_non_numeric"
                different += int(va != vb)
            elif not np.isfinite(x) or not np.isfinite(y):
                state = "unpaired"
            cells.append([a.cell(i, u), b.cell(j, v), va, vb, _number(x), _number(y - x),
                          state, "inside", a.formula(i, u), b.formula(j, v)])
    # 非连续或换列时，首尾只是定位点，逐格映射以明细为准。
    summary = {k: v for k, v in hit.items() if k not in ("rows", "cols", "exceptions")}
    summary.update(left=[cells[0][0], cells[-1][0]], right=[cells[0][1], cells[-1][1]],
                   nrows=len(hit["rows"]), ncols=len(hit["cols"]), non_numeric_differ=different,
                   mode="fields", axis="record")
    summary["column_pairs"] = [[get_column_letter(a.columns[left[k]]), get_column_letter(b.columns[right[k]])]
                               for k in hit["cols"]]
    summary["low_diversity"] = hit["informative_hits"] < 4
    summary["mapping"] = "named" if a.fields and b.fields else "positional"
    return summary, cells


def _records(a, b, emit, coverage):
    if a.fields and b.fields:
        names = sorted(a.fields.keys() & b.fields.keys(), key=a.fields.get)
        left = [a.fields[name] for name in names]
        right = [b.fields[name] for name in names]
        mapping = "named"
    else:
        # 未绑定字段的两表，按相对位置推候选，明确保留列顺序未经核定的状态。
        n = min(a.values.shape[1], b.values.shape[1])
        left = right = list(range(n))
        mapping = "positional"
    if len(left) < 2:
        coverage["records"] = dict(fields=len(left), mapping=mapping, scope="不足两个共同字段")
        if a.fields and b.fields:
            coverage["gaps"].append("不足两个共同命名字段，未查多字段记录")
        return
    results, info = compare_records(a.values[:, left], b.values[:, right], same=a is b)
    info["mapping"] = mapping
    info["columns"] = [[get_column_letter(a.columns[i]), get_column_letter(b.columns[j])]
                       for i, j in zip(left, right)]
    coverage["records"] = info
    coverage["gaps"].extend(info["gaps"])
    for hit in results:
        emit(*_record_cells(a, b, left, right, hit))


def compare(a, b, opt, emit, *, tracker=None):
    coverage = dict(left=a.source, right=b.source, gaps=[])
    if a is not b and a.source["sha256"] == b.source["sha256"]:
        if a.source["paper"] != b.source["paper"] or a.source["path"] != b.source["path"]:
            coverage["gaps"].append("两端附件 SHA-256 相同，登记共享来源，核查披露。各自表内另查")
            return coverage
        if a.source["sheet"] == b.source["sheet"]:
            rows = max(a.first, b.first) < min(a.first + len(a.values), b.first + len(b.values))
            if rows and set(a.columns).intersection(b.columns):
                coverage["gaps"].append("同表范围相交，需划为不相交区域再互比")
                return coverage
    # 一项失败仍继续其余项目，保留具体缺口，失败不作阴性。
    for method in ["records", *opt["axes"]]:
        try:
            if method == "records":
                _records(a, b, emit, coverage)
            else:
                _scan_axis(a, b, method, opt, emit, coverage, tracker)
        except OSError:
            raise
        except Exception as exc:
            coverage["retry"] = True
            coverage["gaps"].append(f"{method} 失败 {type(exc).__name__} {exc}")
    if opt["axes"] and not any(coverage.get(axis, {}).get("effective") for axis in opt["axes"]):
        coverage["gaps"].append("本区域对无达标实值数列，短组须另核")
    elif opt["axes"] and not any(coverage.get(axis, {}).get("searched") for axis in opt["axes"]):
        coverage["gaps"].append("达标对齐均未进入连续值规则检索，核对低基数、分类及缺失结构")
    return coverage
