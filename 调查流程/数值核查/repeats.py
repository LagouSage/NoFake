"""同类的 3–6 次重复测量，枚举均值两侧的固定偏移、比例及重复离散度。"""
import argparse
import csv
import math
import sys
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
from openpyxl.utils import get_column_letter

from blocks import _decimal, bounds
from inputs import dump, sha
from readers import read_tables


def groups(table, args):
    """所有区块使用相同重复次序，按输入顺序合并，重叠时拒绝重复计数。"""
    regions = [bounds(text, table.values.shape) for text in args.ranges]
    across = args.replicates == "columns"
    widths = {t - j if across else s - i for i, j, s, t in regions}
    if len(widths) != 1 or not 3 <= min(widths) <= 6:
        raise ValueError("每个区块应有相同的 3–6 次重复，请核查 --replicates")
    k = widths.pop()
    n = sum(s - i if across else t - j for i, j, s, t in regions)
    if n < 3:
        raise ValueError("至少需要 3 组同类实测记录")
    if n * math.comb(k, 2) * (2 ** (k - 2) - 1) * 2 > args.max_comparisons:
        raise ValueError("组数乘规则数超出 --max-comparisons，请核对范围和输出空间")
    seen, meta, values = set(), [], []
    for label, (i, j, s, t) in zip(args.ranges, regions):
        for r in range(s - i if across else t - j):
            cells = [(i + r, j + c) if across else (i + c, j + r) for c in range(k)]
            if seen.intersection(cells):
                raise ValueError("输入区域重叠，同一原格不可重复参与定参与核对")
            seen.update(cells)
            values.append([table.values[row, col] for row, col in cells])
            meta.append(dict(group=len(meta) + 1, region=label, role="check" if len(meta) % 2 else "fit",
                             cells=[get_column_letter(c + 1) + str(r + 1) for r, c in cells],
                             raw=[table.raw[r][c] for r, c in cells],
                             formulas=[table.formulas.get(cell) for cell in cells]))
    return np.asarray(values), meta


def spreads(values, meta):
    """原值先转有理数。精确比较样本方差和 CV²，避免开方后靠近就算相同。"""
    buckets = defaultdict(list)
    counts = dict(incomplete=0, constant=0, nonpositive_mean=0, sd_eligible=0, cv_eligible=0)
    for row, info in zip(values, meta):
        if not np.isfinite(row).all():
            counts["incomplete"] += 1
            continue
        x = tuple(Fraction(_decimal(v)) for v in info["raw"])
        m = sum(x) / len(x)
        var = sum((v - m) ** 2 for v in x) / (len(x) - 1)
        if not var:
            counts["constant"] += 1
            continue
        counts["sd_eligible"] += 1
        record = (info["group"], tuple(sorted(x)))
        buckets["sd", var].append(record)
        if m > 0:
            counts["cv_eligible"] += 1
            buckets["cv", var / (m * m)].append(record)
        else:
            counts["nonpositive_mean"] += 1
    hits = []
    for (name, squared), records in buckets.items():
        if len(records) > 1:
            hits.append(dict(metric=name, squared_exact=str(squared),
                             groups=[n for n, _ in records], distinct_multisets=len({x for _, x in records})))
    return counts, hits


def _anchor(m, u, v, t, tu, tv, eligible):
    """仅在奇数组中选锚点。用区间覆盖数比较实测参数，避免组数平方级枚举。"""
    # 两个目标分别约束 t*p 的范围。按符号还原 p 的上下界。
    lo = np.maximum(m - u - tu, v - m - tv)
    hi = np.minimum(m - u + tu, v - m + tv)
    ok = eligible & (lo <= hi)
    index = np.flatnonzero(ok)
    if not len(index):
        return None
    l, h = lo[index] / t[index], hi[index] / t[index]
    low, high = np.minimum(l, h), np.maximum(l, h)
    params = (v[index] - u[index]) / (2 * t[index])
    fit = np.isfinite(params) & (params >= low) & (params <= high)
    if not fit.any():
        return None
    p = params[fit]
    votes = np.searchsorted(np.sort(low), p, side="right") - np.searchsorted(np.sort(high), p)
    best = np.argmax(votes)
    # 同票时选较靠近候选参数中位数的一组，仍从一对实际观测定参。
    tied = np.flatnonzero(votes == votes[best])
    best = tied[np.argmin(np.abs(p[tied] - np.median(p)))]
    return int(index[fit][best]), float(p[best])


def _levels(values, atol, rtol):
    # 只要求三个可区分的中心值，重复出现的同一中心不作额外支持。
    levels, last = 0, None
    for x in np.sort(values):
        if last is None or x - last > atol + rtol * max(abs(x), abs(last)):
            levels, last = levels + 1, x
    return levels


def _max(values):
    return float(np.max(values)) if values.size and np.isfinite(values).all() else None


def _novel(training, check, args):
    """计数核对侧吻合且中心区别于定参侧的组，防止按同一组重排后又算一次。"""
    if not len(training):
        return 0
    known = np.sort(training)
    pos = np.searchsorted(known, check)
    left = known[np.maximum(pos - 1, 0)]
    right = known[np.minimum(pos, len(known) - 1)]
    same = np.isclose(check, left, atol=args.atol, rtol=args.rtol)
    same |= np.isclose(check, right, atol=args.atol, rtol=args.rtol)
    return int((~same).sum())


def rule(values, source, target, model, args):
    """目标顺序在所有组中保持不变。一个参数同时决定两个目标值。"""
    m = values[:, source].mean(axis=1)
    u, v = values[:, target].T
    t = m if model == "ratio" else np.ones_like(m)
    tu, tv = args.atol + args.rtol * np.abs(u), args.atol + args.rtol * np.abs(v)
    complete = np.isfinite(m) & np.isfinite(u) & np.isfinite(v)
    valid = complete & (np.abs(t) > args.atol) if model == "ratio" else complete
    # 两个目标进入同一误差带时不能支持非零的对称偏移，仍计入有效分母。
    distinct = valid & (np.abs(v - u) > tu + tv)
    train = np.arange(len(m)) % 2 == 0
    anchor = _anchor(m, u, v, t, tu, tv, distinct & train)
    def columns(positions):
        return ",".join(str(k + 1) for k in positions)

    item = dict(source=columns(source), target=columns(target), model=model, anchor=None, parameter=None,
                missing=int((~complete).sum()), zero_center_excluded=int((complete & ~valid).sum()),
                unresolved=int((valid & ~distinct).sum()), fit_valid=int((train & valid).sum()),
                check_valid=int((~train & valid).sum()), fit_hits=0, check_hits=0, check_cells=0,
                check_max_abs=None, check_max_rel=None, distinct_centers=0, check_new_center_hits=0,
                min_target_levels=0, status="no_anchor")
    if anchor is None:
        return item, None
    i, p = anchor
    pred = np.column_stack((m - t * p, m + t * p))
    error = values[:, target] - pred
    if not np.isfinite(error[valid]).all():
        raise ValueError("超出浮点范围，请缩放单位后复核")
    passed = np.abs(error) <= np.column_stack((tu, tv))
    hits = distinct & passed.all(axis=1)
    check = valid & ~train
    nonzero = values[check][:, target] != 0
    with np.errstate(over="ignore"):
        rel = np.abs(error[check][nonzero] / values[check][:, target][nonzero])
    item.update(anchor=i + 1, parameter=p, fit_hits=int((train & hits).sum()),
                check_hits=int((check & hits).sum()), check_cells=int(passed[check].sum()),
                check_max_abs=_max(np.abs(error[check])), check_max_rel=_max(rel),
                distinct_centers=_levels(m[hits], args.atol, args.rtol),
                check_new_center_hits=_novel(m[train & hits], m[check & hits], args),
                min_target_levels=min(_levels(w[hits], args.atol, args.rtol) for w in (u, v)), status="below")
    # 保留所有通过定参侧门槛的规则，包括核对侧失败的规则，不以偶数组改选参数。
    if (not hits[i] or item["fit_hits"] < 2 or 10 * item["fit_hits"] < 7 * item["fit_valid"]
            or _levels(m[train & hits], args.atol, args.rtol) < 2):
        return item, None
    item["status"] = "fit_only"
    if (item["check_new_center_hits"] >= 1 and 10 * item["check_hits"] >= 7 * item["check_valid"]
            and item["distinct_centers"] >= 3 and item["min_target_levels"] >= 3):
        item["status"] = "candidate"
    detail = []
    for j in range(len(values)):
        state = ("missing" if not complete[j] else "zero_center" if not valid[j] else
                 "unresolved" if not distinct[j] else "match" if hits[j] else "exception")
        detail.append(dict(group=j + 1, state=state, mean=float(m[j]) if np.isfinite(m[j]) else None,
                           predicted=pred[j].tolist() if valid[j] else None,
                           observed_minus_predicted=error[j].tolist() if valid[j] else None,
                           within_tolerance=passed[j].tolist() if valid[j] else None))
    return item, detail


def scan(values, args):
    numbers = tuple(range(values.shape[1]))
    for target in combinations(numbers, 2):
        rest = [i for i in numbers if i not in target]
        for size in range(1, len(rest) + 1):
            for source in combinations(rest, size):
                for model in ("ratio", "offset"):
                    yield rule(values, source, target, model, args)


def run(args):
    if not (0 <= args.rtol < 1 and math.isfinite(args.atol) and args.atol >= 0):
        raise ValueError("容差须非负且有限，相对容差须小于 1")
    before = sha(args.path)
    table, = read_tables(args.path, sheets=[args.sheet])
    if table.error:
        raise ValueError(table.error)
    values, meta = groups(table, args)
    spread_counts, duplicate_spreads = spreads(values, meta)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError("本次输出须使用新的空目录")
    summaries = []
    with (args.out / "groups.jsonl").open("x", encoding="utf-8") as groups_file:
        for group in meta:
            groups_file.write(dump(group) + "\n")
    with (args.out / "evidence.jsonl").open("x", encoding="utf-8") as detail:
        for number, (summary, rows) in enumerate(scan(values, args), 1):
            summary["rule"] = number
            summaries.append(summary)
            if rows:
                detail.write(dump(dict(**summary, rows=rows)) + "\n")
    with (args.out / "rules.tsv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summaries[0], delimiter="\t")
        writer.writeheader()
        writer.writerows(summaries)
    if before != sha(args.path):
        raise ValueError("运行期间原件发生变化，须重新核版")
    report = dict(path=str(args.path.resolve()), sha256=before, input=table.info, groups=len(meta),
                  config={k: v for k, v in vars(args).items() if k not in ("path", "out")},
                  rules=len(summaries), candidates=sum(h["status"] == "candidate" for h in summaries),
                  fit_only=sum(h["status"] == "fit_only" for h in summaries),
                  spread_counts=spread_counts, equal_spreads=duplicate_spreads,
                  code={p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name("readers.py"),
                                                 Path(__file__).with_name("blocks.py"))})
    (args.out / "run.json").write_text(dump(report), encoding="utf-8")
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sheet", required=True, help="工作表原名，文本表填含后缀的文件名")
    parser.add_argument("--ranges", nargs="+", required=True, help="同类测量原格范围，按提供顺序合并")
    parser.add_argument("--replicates", choices=("columns", "rows"), default="columns",
                        help="columns 表示各次重复放在列中，每行一组。rows 则每列一组")
    parser.add_argument("--rtol", type=float, default=.001)
    parser.add_argument("--atol", type=float, default=1e-10)
    parser.add_argument("--max-comparisons", type=int, default=2_000_000)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    try:
        result = run(parse_args())
    except Exception as error:
        sys.exit(f"短组复算失败，本轮输出不可采信。{error}")
    print(f"{result['groups']} 组，枚举 {result['rules']} 条规则，"
          f"两侧达标 {result['candidates']} 条，仅定参侧达标 {result['fit_only']} 条，"
          f"相同离散度 {len(result['equal_spreads'])} 项")
