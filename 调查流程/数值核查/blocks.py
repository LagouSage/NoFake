"""同一工作表中，按相对位置逐格比较所有等形矩形对。用法见矩形复算.md。"""

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
from openpyxl.utils import get_column_letter, range_boundaries

from inputs import sha
from readers import read_tables


def bounds(text, shape):
    """Excel 坐标转换成从零起的行、列和半开终点。"""
    if not re.fullmatch(r"[a-zA-Z]+[1-9]\d*:[a-zA-Z]+[1-9]\d*", text):
        raise ValueError(f"矩形格式不正确 {text}，请使用 A1:D8")
    a, r, b, s = range_boundaries(text.upper())
    if not (a <= b <= shape[1] and r <= s <= shape[0]):
        raise ValueError(f"矩形越界或方向错误 {text}")
    return r - 1, a - 1, s, b


@dataclass
class Block:
    row: int
    col: int
    values: np.ndarray
    mask: np.ndarray

    def cell(self, i, j):
        return get_column_letter(self.col + j + 1) + str(self.row + i + 1)

    def address(self, rect=None):
        i, j, s, t = rect or (0, 0, *self.values.shape)
        return f"{self.cell(i, j)}:{self.cell(s - 1, t - 1)}"


def expand(table, args):
    """先校验所有区块和比较量。掩码随模板等距平移，不根据结果选择位置。"""
    if args.repeat < 1 or (args.repeat > 1 and args.row_step <= 0) or (args.repeat == 1 and args.row_step):
        raise ValueError("重复展开须同时指定 --repeat 大于 1 和正数 --row-step")
    starts = [bounds(text, table.values.shape) for text in args.ranges]
    h, w = starts[0][2] - starts[0][0], starts[0][3] - starts[0][1]
    count = len(starts) * args.repeat
    if count < 2:
        raise ValueError("至少需要两个矩形")
    if comb(count, 2) * h * w > args.max_comparisons:
        raise ValueError("比较格数超过 --max-comparisons，请核对范围和输出空间后调整")
    exclude = args.exclude or [None]
    if len(exclude) not in (1, len(starts)):
        raise ValueError("--exclude 用一个相对范围，或为每个起始范围分别给出一个")
    mask_list = []
    for k, (i, j, s, t) in enumerate(starts):
        if (s - i, t - j) != (h, w):
            raise ValueError("只能比较行数和列数各自相同的矩形")
        if s + (args.repeat - 1) * args.row_step > table.values.shape[0]:
            raise ValueError("按行距展开后超出工作表")
        mask = np.ones((h, w), dtype=bool)
        if args.border is not None:
            d = args.border
            if not 0 < 2 * d < min(h, w):
                raise ValueError("--border 要求正整数并保留内部区域")
            mask[d:-d, d:-d] = False
        if args.exclude:
            a, b, c, e = bounds(exclude[k % len(exclude)], mask.shape)
            mask[a:c, b:e] = False
            if not mask.any():
                raise ValueError("--exclude 排除了全部位置")
        mask_list.append(mask)
    blocks = []
    for step in range(args.repeat):
        for (i, j, s, t), mask in zip(starts, mask_list):
            off = step * args.row_step
            blocks.append(Block(i + off, j, table.values[i + off:s + off, j:t], mask))
    if len({(b.row, b.col) for b in blocks}) != count:
        raise ValueError("展开后矩形重复，请核对坐标和行距")
    return blocks


def largest(mask):
    """直方图单调栈寻找全部为真的最大连续矩形。并列时留首次找到的一块。"""
    heights = [0] * (mask.shape[1] + 1)
    area, result = 0, None
    for i, row in enumerate(mask):
        for j, valid in enumerate(row):
            heights[j] = heights[j] + 1 if valid else 0
        stack = []
        for j, height in enumerate(heights):
            left = j
            while stack and stack[-1][1] > height:
                left, depth = stack.pop()
                if depth * (j - left) > area:
                    area = depth * (j - left)
                    result = (i + 1 - depth, left, i + 1, j)
            if height and (not stack or stack[-1][1] < height):
                stack.append((left, height))
    return area, result


def _decimal(value):
    # 文本数字按十进制再核，避免同一浮点近似值掩盖原串末位差异。
    text = str(value).strip().replace("−", "-")
    if text.endswith("%"):
        sign, digits, exponent = Decimal(text[:-1]).as_tuple()
        return Decimal((sign, digits, exponent - 2))
    return Decimal(text)


def compare(table, a, b, masked):
    x, y = a.values, b.values
    vx, vy = np.isfinite(x), np.isfinite(y)
    valid, equal = vx & vy, x == y
    both, single = ~vx & ~vy, vx ^ vy
    selected = a.mask & b.mask
    cells = []
    for i, j in np.ndindex(x.shape):
        r, s = (a.row + i, a.col + j), (b.row + i, b.col + j)
        p, q = table.raw[r[0]][r[1]], table.raw[s[0]][s[1]]
        # 例如 0.07% 和 0.0007 做二进制除法后可能差一位，直接比十进制。
        delta = None
        if both[i, j] or single[i, j]:
            status = "both_non_numeric" if both[i, j] else "one_non_numeric"
        else:
            source, target = _decimal(p), _decimal(q)
            equal[i, j] = source == target
            if source == target:
                status = "both_zero" if source == 0 else "equal"
                delta = "0"
            else:
                status = "different"
                delta = str(target - source)
        cells.append([a.cell(i, j), b.cell(i, j), p, q, status,
                      bool(selected[i, j]) if masked else None, delta, table.formulas.get(r), table.formulas.get(s)])
    nonzero = equal & (x != 0)

    def counts(region):
        seen = region & valid
        support = nonzero & region
        levels = np.unique(x[support]).size
        return dict(total=int(region.sum()), valid=int(seen.sum()), equal=int((region & equal).sum()),
                    different=int((seen & ~equal).sum()), both_zero=int((region & equal & ~nonzero).sum()),
                    one_non_numeric=int((region & single).sum()), both_non_numeric=int((region & both).sum()),
                    nonzero_hits=int(support.sum()), matched_levels=levels,
                    low_information=bool(support.sum() < 6 or levels < 4))

    # 共同零和共同非数值不用于扩展连续同值区。
    area, rect = largest(nonzero)
    h, w = x.shape
    summary = dict(left=a.address(), right=b.address(),
                   overlap=abs(a.row - b.row) < h and abs(a.col - b.col) < w,
                   **counts(np.ones_like(valid)), local_cells=area,
                   local_left=a.address(rect) if rect else "", local_right=b.address(rect) if rect else "")
    if masked:
        summary["same_mask"] = np.array_equal(a.mask, b.mask)
        summary.update({"mask_" + k: v for k, v in counts(selected).items()})
    return summary, cells


def run(args):
    before = sha(args.path)
    table, = read_tables(args.path, sheets=[args.sheet])
    if table.error:
        raise ValueError(table.error)
    blocks = expand(table, args)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError("输出目录已有文件，请为本次核查指定新目录")
    summaries = []
    with (args.out / "cells.jsonl").open("x", encoding="utf-8") as detail:
        for a, b in combinations(blocks, 2):
            summary, cells = compare(table, a, b, args.border is not None or bool(args.exclude))
            summaries.append(summary)
            detail.write(json.dumps(dict(**summary, cells=cells), ensure_ascii=False, allow_nan=False) + "\n")
    summaries.sort(key=lambda s: (-s["nonzero_hits"], -s["matched_levels"], s["left"], s["right"]))
    with (args.out / "pairs.tsv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summaries[0], delimiter="\t")
        writer.writeheader()
        writer.writerows(summaries)
    if before != sha(args.path):
        raise ValueError("运行期间原件发生变化，须重新核版")
    report = dict(path=str(args.path.resolve()), sha256=before, sheet=table.name,
                  config={k: v for k, v in vars(args).items() if k not in ("path", "out")},
                  input=table.info, ranges=[b.address() for b in blocks], pairs=len(summaries),
                  overlap_pairs=sum(s["overlap"] for s in summaries),
                  cell_fields=["left", "right", "value_left", "value_right", "status", "mask", "right_minus_left",
                               "formula_left", "formula_right"],
                  code={p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name("readers.py"))})
    (args.out / "run.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sheet", required=True, help="工作表原名，文本表填含后缀的文件名")
    parser.add_argument("--ranges", nargs="+", required=True, help="起始范围，例如 B10:M17 Q10:AB17")
    parser.add_argument("--repeat", type=int, default=1, help="含首组在内的总组数")
    parser.add_argument("--row-step", type=int, default=0, help="每组相对上一组下移的行数")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--border", type=int, help="另计固定宽度外圈")
    group.add_argument("--exclude", nargs="+", help="另计排除这些相对范围后的区域，左上格记作 A1")
    parser.add_argument("--max-comparisons", type=int, default=2_000_000, help="所有矩形对逐格对照总量上限")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    try:
        result = run(parse_args())
    except Exception as error:
        sys.exit(f"矩形复算失败，本轮输出不可采信。{error}")
    print(f"已比较 {len(result['ranges'])} 块的 {result['pairs']} 对，其中原区域重叠 {result['overlap_pairs']} 对")
