"""对同一矩阵两轴分别按原序查短段复用。命令与适用范围见大矩阵.md。"""

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import sys
from collections import Counter
from itertools import chain, combinations
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter, range_boundaries
from readers import _parse_text
from relations import masks


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(path, sheet, last_row, last_column):
    """流式读取，保留文本数字。公式不执行，也不借用旧的公式缓存。"""
    name = path.name.lower().removesuffix(".gz")
    if name.endswith((".csv", ".tsv")):
        if sheet:
            raise ValueError("CSV/TSV 不指定工作表")
        opener = gzip.open if path.suffix.lower() == ".gz" else open
        sep = "\t" if name.endswith(".tsv") else ","
        with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
            for row in csv.reader(f, delimiter=sep, strict=True):
                yield row[:last_column]
    elif name.endswith((".xlsx", ".xlsm")):
        if not sheet:
            raise ValueError("请用 --sheet 指定一张工作表")
        book = load_workbook(path, read_only=True, keep_links=False, data_only=False)
        try:
            yield from book[sheet].iter_rows(
                max_row=last_row, max_col=last_column, values_only=True
            )
        finally:
            book.close()
    else:
        raise ValueError("支持 xlsx、xlsm、CSV、TSV 和 gzip 压缩的文本表")


def as_number(value, stats):
    if value is None or value == "":
        return np.nan
    if isinstance(value, bool):
        stats["boolean"] += 1
        return np.nan
    if isinstance(value, str):
        if value.startswith("="):
            stats["formula_like"] += 1
            return np.nan
        kind, number = _parse_text(value)
        stats[kind] += 1
        return number if number is not None else np.nan
    if not isinstance(value, (float, int)):
        stats["other_type"] += 1
        return np.nan
    if not abs(value) < 2**53:
        stats["precision_excluded"] += 1
        return np.nan
    return value


def load_matrix(args):
    """只把指定范围放入双精度数组，另存对应的原件列号。"""
    first_col, first_row, last_col, last_row = range_boundaries(args.range)
    if not all((first_col, first_row, last_col, last_row)):
        raise ValueError("必须指定完整矩形，如 B2:BA200")
    height, width = last_row - first_row + 1, last_col - first_col + 1
    if min(height, width) <= 0 or height * width > args.max_cells:
        raise ValueError("矩形方向错误或超过 --max-cells，请分区并保留交叠")
    if args.columns_regex and not 1 <= args.header_row < first_row:
        raise ValueError("用于选列的表头须在数据行上方")
    pattern = re.compile(args.columns_regex) if args.columns_regex else None
    cols = list(range(first_col, last_col + 1))
    stats = Counter()
    data = None
    source = rows(args.path, args.sheet, last_row, last_col)
    try:
        for r, row in enumerate(source, start=1):
            if pattern and r == args.header_row:
                cols = [c for c in cols if c <= len(row) and pattern.fullmatch(str(row[c - 1]))]
                if not cols:
                    raise ValueError("列名筛选没有选中数据")
                stats["duplicate_headers"] = len(cols) - len({str(row[c - 1]) for c in cols})
            if r < first_row:
                continue
            if data is None:
                data = np.full((height, len(cols)), np.nan)
            if len(row) < last_col:
                stats["short_rows"] += 1
            data[r - first_row] = [
                as_number(row[c - 1], stats) if c <= len(row) else np.nan for c in cols
            ]
            stats["read_rows"] += 1
            if r == last_row:
                break
    finally:
        source.close()
    if data is None or stats["read_rows"] != height:
        raise ValueError("矩形超过可读行数，检查坐标和表名")
    finite = np.isfinite(data)
    stats["valid_numbers"] = int(finite.sum())
    stats["zero"] = int((data == 0).sum())
    stats["empty_rows"] = int((~finite.any(axis=1)).sum())
    stats["empty_columns"] = int((~finite.any(axis=0)).sum())
    if not stats["valid_numbers"]:
        raise ValueError("矩形内未读到可用数字")
    return data, first_row, cols, stats


def signature(left, middle, right, mode):
    """用三格的两个差或两个比召回。低 36 位取整仅用于索引。"""
    with np.errstate(all="ignore"):
        if mode == "shift":
            u, v = middle - left, right - left
        else:
            u, v = middle / left, right / left
    good = np.isfinite(u) & np.isfinite(v) & ((middle != left) | (right != left))
    if mode == "scale":
        good &= (left != 0) & (middle != 0) & (right != 0)
    # 28 位保留符号、指数与高位尾数。两数拼接成一个索引。
    def rounded(values):
        return (values.view(np.uint64) + (1 << 35)) >> 36
    key = (rounded(u) << 28) | rounded(v)
    key[~good] = np.iinfo(np.uint64).max
    return key, int(good.sum())


def seeds(data, args, stats):
    """沿序列位置分块，每个起点查全部向量。块右端多读两格防止断窗。"""
    n, size = data.shape
    stats["triplets"] = n * max(0, size - 2)
    stats["possible_vector_pairs"] = n * (n - 1) // 2
    candidates = {}
    if n < 2 or size < args.min_hits:
        stats["axis_too_short"] = 1
        return candidates
    step = max(1, 250000 // n)
    for start in range(0, size - 2, step):
        chunk = data[:, start:start + step + 2].T
        for mode in ("shift", "scale"):
            keys, eligible = signature(chunk[:-2], chunk[1:-1], chunk[2:], mode)
            stats[mode + "_eligible"] += eligible
            # 同一轴、同一起点、同一指纹的向量才能配成一组。
            order = np.argsort(keys, axis=1, kind="stable")
            ordered = np.take_along_axis(keys, order, axis=1)
            same = (ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] != np.iinfo(np.uint64).max)
            edges = np.diff(np.pad(same.astype(np.int8), ((0, 0), (1, 1))), axis=1)
            offsets, begins = np.where(edges == 1)
            ends = np.where(edges == -1)[1] + 1
            for offset, lo, hi in zip(offsets.tolist(), begins.tolist(), ends.tolist()):
                count = hi - lo
                stats["largest_bucket"] = max(stats["largest_bucket"], count)
                if count > args.max_bucket:
                    stats["large_buckets_skipped"] += 1
                    stats["bucket_pairs_skipped"] += count * (count - 1) // 2
                    continue
                for pair in combinations(order[offset, lo:hi].tolist(), 2):
                    if pair not in candidates and len(candidates) >= args.max_pairs:
                        stats["pair_limit_reached"] = 1
                        stats["stopped_at_offset"] = start + offset + 1
                        return candidates
                    if stats["seeds"] >= args.max_seeds:
                        stats["seed_limit_reached"] = 1
                        stats["stopped_at_offset"] = start + offset + 1
                        return candidates
                    candidates.setdefault(pair, []).append((mode, start + offset))
                    stats["seeds"] += 1
    return candidates


def runs(mask):
    """返回连续段的零基半开边界。"""
    change = np.diff(mask.astype(np.int8), prepend=0, append=0)
    return zip(np.flatnonzero(change == 1).tolist(), np.flatnonzero(change == -1).tolist())


def segments(matches, minimum):
    """分别保留无例外区段，及允许少数异格的扩展区段。"""
    for lo, hi in runs(matches):
        if hi - lo >= minimum:
            yield lo, hi, "continuous"
    # 只允许跨过最多 3 个相邻异格。每个起点取至少 75% 匹配的最远端点。
    positions = np.flatnonzero(matches)
    for pos in np.split(positions, np.flatnonzero(np.diff(positions) > 4) + 1):
        if len(pos) < minimum:
            continue
        # 区段内 4 × 吻合数 ≥ 3 × 区段长度，后缀最大值避免枚举全部区间。
        score = 4 * np.arange(len(pos)) - 3 * pos
        maxima = np.maximum.accumulate(score[::-1])
        ends = len(pos) - 1 - np.searchsorted(maxima, score - 1)
        next_start = 0
        for i in np.flatnonzero(ends - np.arange(len(pos)) + 1 >= minimum):
            if i < next_start:
                continue
            lo, hi = int(pos[i]), int(pos[ends[i]] + 1)
            if hi - lo > ends[i] - i + 1:
                yield lo, hi, "with_exceptions"
            next_start = ends[i] + 1


def control(matches, valid, lo, hi):
    """仅作组内参照。保持配对与参数，避开目标窗，要求有效分母相同。"""
    width = hi - lo
    def totals(mask):
        cum = np.cumsum(np.r_[0, mask])
        return cum[width:] - cum[:-width]
    den = totals(valid)
    eligible = den == den[lo]
    eligible[max(0, lo - width + 1):hi] = False
    counts = totals(matches)[eligible]
    return {"windows": int(counts.size), "max_hits": int(counts.max()) if counts.size else None}


def cell_name(axis, vector, offset, first_row, cols):
    r, c = (vector, offset) if axis == "rows" else (offset, vector)
    return get_column_letter(cols[c]) + str(r + first_row)


def evidence(data, axis, pair, probes, first_row, cols, args, stats):
    """用实际双精度值锁定规则。相同数值区段只能计入一次。"""
    i, j = pair
    x, y = data[i], data[j]
    emitted = set()
    covered = {"shift": np.zeros(len(x), bool), "scale": np.zeros(len(x), bool)}
    # 先试恒等规则。容差内已相同的一段，不再按微小平移和缩放重复上报。
    for mode, anchor in chain([("copy", None)], probes):
        if mode != "copy" and covered[mode][anchor]:
            continue
        a = float(y[anchor] / x[anchor]) if mode == "scale" else 1.0
        b = float(y[anchor] - x[anchor]) if mode == "shift" else 0.0
        if not math.isfinite(a) or not math.isfinite(b) or a == 0:
            continue
        predicted = a * x + b
        residual = np.abs(predicted - y)
        valid, matches = masks(x, y, dict(a=a, b=b, atol=args.atol, rtol=args.rtol))
        # 只合并三格都符合当前规则的种子，保留局部存在多个系数的机会。
        if mode == "copy":
            copied = matches
        else:
            covered[mode][:-2] |= matches[:-2] & matches[1:-1] & matches[2:]
        stats["rules_checked"] += 1
        if matches.sum() < args.min_hits:
            continue
        kind = mode
        for lo, hi, scope in segments(matches, args.min_hits):
            if (lo, hi, kind) in emitted:
                continue
            indices = np.flatnonzero(matches[lo:hi]) + lo
            if kind != "copy" and copied[indices].all():
                stats["identity_explains"] += 1
                continue
            values = x[indices]
            def distinct(v):
                ordered = np.sort(v)
                return 1 + np.count_nonzero(np.diff(ordered) > args.atol + args.rtol * np.abs(ordered[1:]))
            if min(distinct(values), distinct(y[indices])) < 4:
                stats["low_diversity"] += 1
                continue
            trend = np.interp(indices, [indices[0], indices[-1]], [values[0], values[-1]])
            if np.allclose(trend, values, rtol=args.rtol, atol=args.atol):
                stats["arithmetic_sequence"] += 1
                continue
            emitted.add((lo, hi, kind))
            def cell(k):
                def number(v):
                    return float(v) if np.isfinite(v) else None
                return {
                    "x_cell": cell_name(axis, i, k, first_row, cols),
                    "y_cell": cell_name(axis, j, k, first_row, cols),
                    "x": number(x[k]), "y": number(y[k]), "prediction": number(predicted[k]),
                    "delta": number(y[k] - predicted[k]),
                    "status": ("match" if matches[k] else "exception" if valid[k]
                               else "both_zero" if x[k] == y[k] == 0 else "missing"),
                }
            left, right = cell(lo), cell(hi - 1)
            nonzero = indices[y[indices] != 0]
            # 原种子可能远离目标区。另按段首单对重算，明示定参敏感性。
            start_rule = None
            if kind == "shift" or (kind == "scale" and x[lo] != 0):
                aa = float(y[lo] / x[lo]) if kind == "scale" else 1.0
                bb = float(y[lo] - x[lo]) if kind == "shift" else 0.0
                if math.isfinite(aa) and math.isfinite(bb) and aa != 0:
                    _, refit = masks(x, y, dict(a=aa, b=bb, atol=args.atol, rtol=args.rtol))
                    start_rule = {"a": aa, "b": bb, "hits": int(refit[lo:hi].sum()),
                                  "full_hits": int(refit.sum())}
            yield {
                "axis": axis, "kind": kind, "scope": scope, "a": a, "b": b,
                "x_range": left["x_cell"] + ":" + right["x_cell"],
                "y_range": left["y_cell"] + ":" + right["y_cell"],
                "anchor": cell(anchor) if anchor is not None else None,
                "start_rule": start_rule, "hits": len(indices),
                "exact": int((predicted[indices] == y[indices]).sum()),
                "valid": int(valid[lo:hi].sum()), "width": hi - lo,
                "max_abs_hit_error": float(residual[indices].max()),
                "max_rel_hit_error": float(np.max(residual[nonzero] / np.abs(y[nonzero]))) if nonzero.size else None,
                "full_hits": int(matches.sum()), "full_valid": int(valid.sum()),
                "control": control(matches, valid, lo, hi),
                "before": cell(lo - 1) if lo else None, "after": cell(hi) if hi < len(x) else None,
                "cells": [cell(k) for k in range(lo, hi)],
            }


def scan(data, axis, first_row, cols, args, stats):
    data = np.asarray(data, dtype=np.float64)
    vectors = data if axis == "rows" else data.T
    stats["vectors"], stats["length"] = vectors.shape
    candidates = seeds(vectors, args, stats)
    stats["candidate_pairs"] = len(candidates)
    for pair, probes in sorted(candidates.items()):
        stats["pairs_checked"] += 1
        with np.errstate(all="ignore"):
            for record in evidence(vectors, axis, pair, probes, first_row, cols, args, stats):
                if stats["cells_written"] + record["width"] > args.max_output_cells:
                    stats["output_limit_reached"] = 1
                    return
                stats["cells_written"] += record["width"]
                stats["records"] += 1
                yield record


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError("请为本次运行指定新的空目录")
    config = vars(args).copy()
    config.update(path=str(args.path.resolve()), out=str(args.out.resolve()))
    report = {"config": config, "sha256": digest(args.path), "axes": {},
              "software": {"numpy": np.__version__, "python": sys.version.split()[0],
                           "matrix_sha256": digest(Path(__file__)),
                           "readers_sha256": digest(Path(__file__).with_name("readers.py")),
                           "relations_sha256": digest(Path(__file__).with_name("relations.py"))}}
    data, first_row, cols, counts = load_matrix(args)
    report.update(input=counts, first_row=first_row, selected_columns=cols)
    axes = ["rows", "columns"] if args.axis == "both" else [args.axis]
    columns = ["axis", "kind", "scope", "x_range", "y_range", "hits", "valid", "width",
               "exact", "a", "b", "max_abs_hit_error", "max_rel_hit_error", "full_hits", "full_valid"]
    with (args.out / "hits.jsonl").open("x", encoding="utf-8") as detail, \
            (args.out / "candidates.tsv").open("x", encoding="utf-8-sig", newline="") as shortlist:
        writer = csv.DictWriter(shortlist, fieldnames=columns, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for axis in axes:
            stats = Counter()
            report["axes"][axis] = stats
            for hit in scan(data, axis, first_row, cols, args, stats):
                detail.write(json.dumps(hit, ensure_ascii=False, allow_nan=False) + "\n")
                writer.writerow(hit)
    if report["sha256"] != digest(args.path):
        raise ValueError("运行期间原件发生变化，结果无效")
    incomplete = any(
        k.endswith(("_reached", "_skipped", "_too_short")) or k.endswith("_eligible") and not v
        for stats in report["axes"].values() for k, v in stats.items()
    )
    report["status"] = "partial" if incomplete or any(
        counts[k] for k in ("formula_like", "short_rows", "empty_rows", "empty_columns",
                            "duplicate_headers", "precision_excluded", "other_type", "padded_ids", "text")
    ) else "screened"
    (args.out / "run.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report["status"], json.dumps(report["axes"], ensure_ascii=False))
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sheet")
    parser.add_argument("--range", required=True, help="仅实值区，如 D2:BKV12714")
    parser.add_argument("--columns-regex", help="按表头整串匹配，保留原始列顺序")
    parser.add_argument("--header-row", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--axis", choices=["rows", "columns", "both"], default="both")
    parser.add_argument("--rtol", type=float, default=1e-7)
    parser.add_argument("--atol", type=float, default=1e-10)
    parser.add_argument("--min-hits", type=int, default=6)
    parser.add_argument("--max-cells", type=int, default=30_000_000)
    parser.add_argument("--max-bucket", type=int, default=64)
    parser.add_argument("--max-pairs", type=int, default=20_000)
    parser.add_argument("--max-seeds", type=int, default=1_000_000)
    parser.add_argument("--max-output-cells", type=int, default=200_000)
    args = parser.parse_args(argv)
    if args.min_hits < 4 or args.max_bucket < 2 or min(
        args.max_cells, args.max_output_cells, args.max_pairs, args.max_seeds
    ) < 1:
        parser.error("容量应为正整数，min-hits ≥ 4，max-bucket ≥ 2")
    if not (0 <= args.rtol < 1 and math.isfinite(args.atol) and args.atol >= 0):
        parser.error("容差必须非负且有限，rtol 须小于 1")
    return args


if __name__ == "__main__":
    try:
        result = run(parse_args())
    except Exception as error:
        sys.exit(f"大矩阵扫描失败，已有输出不可采信。{error}")
    sys.exit(0 if result["status"] == "screened" else 2)
