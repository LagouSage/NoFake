"""在批查清单的不同区域间，补查任意错位的行列数列及转置、反向的矩形。"""

import argparse
import gzip
import sys
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path

import numpy as np

from batch import load_paper, save
from inputs import canonical_doi, dump, engine, fingerprint, plan, sha
from matrix import signature
from relations import detect, masks
from review import safe
from suggestions import _BAD, _BUCKET, _collisions, _key


_VOTES = 150_000
_DETAILS = 100_000
_FIELDS = ["left", "right", "raw_left", "raw_right", "x", "y", "predicted", "error",
           "status", "anchor", "formula_left", "formula_right"]


@dataclass
class View:
    area: object
    transpose: bool = False
    reverse_rows: bool = False
    reverse_cols: bool = False

    def __post_init__(self):
        x = self.area.values.T if self.transpose else self.area.values
        self.data = x[::(-1 if self.reverse_rows else 1), ::(-1 if self.reverse_cols else 1)]
        self.direction = [self.transpose, self.reverse_rows, self.reverse_cols]

    def index(self, r, c):
        # 反查原件时先还原反向，再还原转置。Area.cell 负责起始行和被移除的键列。
        if self.reverse_rows:
            r = self.data.shape[0] - 1 - r
        if self.reverse_cols:
            c = self.data.shape[1] - 1 - c
        return (c, r) if self.transpose else (r, c)


def _features(data, block):
    """生成各起点的签名，允许绕过一个被改动或缺失的位置。"""
    if block:
        # 2×2 的四种三角形，每次只取三个不同实值。
        corners = [data[:-1, :-1], data[:-1, 1:], data[1:, :-1], data[1:, 1:]]
        for i, j, k in combinations(range(4), 3):
            a, b, c = corners[i], corners[j], corners[k]
            use = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
            use &= (a != b) & (b != c) & (a != c)
            for mode in ("shift", "scale"):
                key, _ = signature(a, b, c, mode)
                key[~use] = _BAD
                yield key
    else:
        for m, n in ((1, 2), (1, 3), (2, 3)):
            for mode in ("shift", "scale"):
                yield _key(data, 0, data.shape[1] - n, m, n, mode).T
        corners = [data[:, j:data.shape[1] - 3 + j] for j in range(4)]
    # 四点相对首项的差同时缩放，覆盖含非零截距的线性变换。
    with np.errstate(all="ignore"):
        a, b, c = (v - corners[0] for v in corners[1:])
    key, _ = signature(a, b, c, "scale")
    key[~(np.isfinite(a) & np.isfinite(b) & np.isfinite(c))] = _BAD
    yield key


def _regions(x, y, block, stats):
    """不限定两边起点一致。以行号和位移聚合数列，以二维位移聚合矩形。"""
    lines = []
    windows = defaultdict(set)
    for left, right in zip(_features(x, block), _features(y, block)):
        keys = np.concatenate((left.ravel(), right.ravel()))[None, :]
        stats["seeds"] += int(np.count_nonzero(keys != _BAD))
        pairs = _collisions(keys, left.size, right.size, False, True, stats)
        if pairs is None or not len(pairs):
            continue
        if stats["votes"] + len(pairs) > _VOTES:
            stats["gaps"].append("签名配对触限，本方向余下种子未展开")
            break
        stats["votes"] += len(pairs)
        i, j = np.divmod(pairs, right.size)
        r, c = np.divmod(i, left.shape[1])
        p, q = np.divmod(j, right.shape[1])
        if block:
            for dr, dc, row, col in zip((p-r).tolist(), (q-c).tolist(), r.tolist(), c.tolist()):
                windows[dr, dc].add((row, col))
        else:
            lines.append(np.column_stack((r, p, q-c)))
    if stats["skipped_buckets"]:
        stats["gaps"].append(f"跳过超过 {_BUCKET} 条的高频签名组")
    if lines:
        offsets, counts = np.unique(np.concatenate(lines), axis=0, return_counts=True)
        for (r, p, d), count in zip(offsets.tolist(), counts.tolist()):
            c, q = max(-d, 0), max(d, 0)
            width = min(x.shape[1] - c, y.shape[1] - q)
            yield count, r, c, p, q, 1, width
    # 只有相邻且变换方向、相对位移一致的窗口才能连成同一个候选块。
    for (dr, dc), cells in windows.items():
        while cells:
            todo = [cells.pop()]
            for r, c in todo:
                for pos in product(range(r-1, r+2), range(c-1, c+2)):
                    if pos in cells:
                        cells.remove(pos)
                        todo.append(pos)
            if len(todo) < 2:
                continue
            rr, cc = zip(*todo)
            r, c = min(rr), min(cc)
            yield len(todo), r, c, r+dr, c+dc, max(rr)-r+2, max(cc)-c+2


def _float(value):
    return float(value) if np.isfinite(value) else None


def _plane(values, mask, rule):
    """排除可以完全由行号、列号和固定步长生成的矩形编号。"""
    row, col = np.nonzero(mask)
    k = np.flatnonzero(row != row[0])[0]
    with np.errstate(all="ignore"):
        first = np.flatnonzero(mask.sum(axis=1) >= 2)[0]
        i, j = np.flatnonzero(mask[first])[:2]
        dc = (values[first, j] - values[first, i]) / (j - i)
        adjusted = values[mask] - col * dc
        dr = (adjusted[k] - adjusted[0]) / (row[k] - row[0])
        delta = adjusted - adjusted[0] - dr * (row - row[0])
    return bool(np.all(np.abs(delta) <= rule["atol"] + rule["rtol"] * np.abs(values[mask])))


def _verify(a, b, region, opt, stats, covered):
    """整段或整块共用一组参数，保留所有格、原始精度及不符合的例外。"""
    votes, i, j, p, q, h, w = region
    x = a.data[i:i+h, j:j+w].ravel()
    y = b.data[p:p+h, q:q+w].ravel()
    for rule in detect(x, y, **{k: opt[k] for k in ("rtol", "atol", "min_hits")}):
        if rule["low_diversity"] or rule["kind"] == "near_copy":
            stats["filtered"] += 1
            continue
        valid, match = masks(x, y, rule)
        lo, hi = rule["start"], rule["stop"]
        if h > 1:
            # 不允许仅靠一条直线、一列或众多缺测撑起矩形。
            m = match.reshape(h, w)
            if (lo or hi != len(x) or 3 * match.sum() < 2 * len(x)
                    or (m.sum(axis=0) >= 2).sum() < 2 or (m.sum(axis=1) >= 2).sum() < 2
                    or _plane(x.reshape(h, w), m, rule)):
                stats["filtered"] += 1
                continue
        if hi - lo > stats["remaining"]:
            stats["detail_limit"] = True
            stats["gaps"].append("候选逐格明细触限，后续请分区复算")
            return
        with np.errstate(all="ignore"):
            predicted = x * rule["a"] + rule["b"]
            err = y - predicted
        cells, positions = [], []
        for k in range(lo, hi):
            r, c = divmod(k, w)
            u, v = a.index(i+r, j+c), b.index(p+r, q+c)
            positions.append((u, v))
            state = "match" if match[k] else "exception"
            if not valid[k]:
                state = "both_zero" if x[k] == y[k] == 0 else "unpaired"
                if not np.isfinite(x[k]) and not np.isfinite(y[k]):
                    state = "both_non_numeric"
            cells.append([a.area.cell(*u), b.area.cell(*v), a.area.value(*u), b.area.value(*v),
                          _float(x[k]), _float(y[k]), _float(predicted[k]), _float(err[k]), state,
                          k in rule["anchors"], a.area.formula(*u), b.area.formula(*v)])
        if h == 1 and covered.issuperset(positions):
            stats["inside_block"] += 1
            continue
        if h > 1:
            covered.update(positions)
        matched = match[lo:hi]
        neighbors = []
        if h == 1:
            for k in (lo-1, hi):
                if 0 <= k < len(x):
                    u, v = a.index(i, j+k), b.index(p, q+k)
                    neighbors.append([a.area.cell(*u), b.area.cell(*v), a.area.value(*u),
                                      b.area.value(*v), bool(valid[k]), bool(match[k])])
        summary = dict(rule, geometry="block" if h > 1 else "line", shape=[h, w if h > 1 else hi-lo],
                       left=[cells[0][0], cells[-1][0]], right=[cells[0][1], cells[-1][1]],
                       direction=[a.direction, b.direction], offset=[p-i, q-j], votes=votes,
                       max_hit_error=float(np.max(np.abs(err[lo:hi][matched]))),
                       aligned_hits=int(match.sum()), aligned_valid=int(valid.sum()), neighbors=neighbors,
                       anchor_cells=[row[:2] for row in cells if row[9]],
                       exceptions=[row[:2] for row in cells if row[8] == "exception"],
                       unpaired=sum(row[8] == "unpaired" for row in cells),
                       both_non_numeric=sum(row[8] == "both_non_numeric" for row in cells),
                       both_zero=sum(row[8] == "both_zero" for row in cells))
        stats["remaining"] -= len(cells)
        stats["hits"] += 1
        yield summary, cells


def _directions(a, b, opt):
    flips = [False, True] if opt["reverse"] else [False]
    axes = [axis == "col" for axis in opt["axes"]]
    if len(axes) == 2:
        for t, r, c in product(axes, flips, flips):
            yield View(a), View(b, t, r, c), True
    for s, t, rev in product(axes, axes, flips):
        yield View(a, s), View(b, t, False, rev), False


def compare(a, b, opt, emit, *, max_area=100_000):
    report = dict(left=a.source, right=b.source, directions=[], gaps=[], hits=0)
    if max(a.values.size, b.values.size) > max_area:
        report["gaps"].append("区域超出 --max-area，需按原坐标分区并重叠边界")
        return report
    if a.source["sha256"] == b.source["sha256"]:
        if any(a.source[k] != b.source[k] for k in ("paper", "path")):
            report["gaps"].append("附件哈希相同，先核版本或共用来源")
            return report
        overlap = max(a.first, b.first) < min(a.first+len(a.values), b.first+len(b.values))
        if a.source["sheet"] == b.source["sheet"] and overlap and set(a.columns) & set(b.columns):
            report["gaps"].append("同工作表原格重叠，改为不相交范围复查")
            return report
    covered = set()
    for av, bv, block in _directions(a, b, opt):
        x, y = av.data, bv.data
        if block and min(*x.shape, *y.shape) < 2:
            continue
        if not block and min(x.shape[1], y.shape[1]) < opt["min_hits"]:
            continue
        stats = dict(block=block, direction=[av.direction, bv.direction], seeds=0, votes=0,
                     skipped_buckets=0, checked=0, checked_cells=0, remaining=_DETAILS, hits=0,
                     inside_block=0, filtered=0, gaps=[])
        report["directions"].append(stats)
        regions = [v for v in _regions(x, y, block, stats) if v[-2] * v[-1] >= opt["min_hits"]]
        stats["candidates"] = len(regions)
        for region in sorted(regions, key=lambda v: (-v[0], v[1:])):
            size = region[-1] * region[-2]
            if stats["checked"] >= opt["max_pairs"] or stats["checked_cells"] + size > opt["max_cells"]:
                stats["gaps"].append("候选复算触限")
                break
            stats["checked"] += 1
            stats["checked_cells"] += size
            for summary, cells in _verify(av, bv, region, opt, stats, covered):
                emit(summary, cells)
                report["hits"] += 1
            if stats.get("detail_limit"):
                break
        report["gaps"].extend(f"方向 {len(report['directions'])} {msg}" for msg in stats["gaps"])
    if not any(d["seeds"] for d in report["directions"]):
        report["gaps"].append("无适用方向或可用种子")
    return report


def _pairs(papers, opt, inventory):
    """按论文对读取，避免一次持有全部论文工作簿。"""
    for k, paper in enumerate(papers):
        left, log = load_paper(paper, opt)
        inventory.append(dict(id=paper["id"], gaps=log["gaps"], areas=[a.source for a in left]))
        for other in papers[k:]:
            if other is paper:
                yield [paper["id"]], combinations(left, 2), []
                continue
            right, _ = load_paper(other, opt)
            gaps = []
            if not left or not right:
                gaps.append("缺至少一端可比区域")
            doi = canonical_doi(paper["doi"])
            if doi and doi == canonical_doi(other["doi"]):
                gaps.append("两篇 DOI 相同，先核版本")
            yield [paper["id"], other["id"]], product(left, right), gaps


def run(path, out, *, max_area=100_000):
    opt, papers = plan(path)
    if not 1 <= max_area <= 500_000:
        raise ValueError("--max-area 请在 1 至 500000 之间取值，较大矩阵请在清单中分区")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("请指定新的空目录，避免与其他轮次混放")
    setup = engine()
    code = sha(__file__)
    inventory, jobs = [], []
    with ((out / "checks.jsonl").open("x", encoding="utf-8") as checks,
          (out / "hits.jsonl").open("x", encoding="utf-8") as hits,
          gzip.open(out / "cells.jsonl.gz", "xt", encoding="utf-8") as details):
        for ids, pairs, gaps in _pairs(papers, opt, inventory):
            job = dict(papers=ids, checks=0, seeds=0, checked=0, gaps=gaps, line=0, block=0)
            jobs.append(job)
            for a, b in pairs:
                job["checks"] += 1
                pair_id = fingerprint([a.source, b.source])[:20]

                def emit(summary, cells):
                    uid = fingerprint([pair_id, summary])[:20]
                    item = dict(summary, id=uid, pair_id=pair_id, papers=ids,
                                sources=[a.source, b.source])
                    hits.write(dump(item) + "\n")
                    details.write(dump(dict(id=uid, cells=cells)) + "\n")
                    job[summary["geometry"]] += 1

                report = compare(a, b, opt, emit, max_area=max_area)
                checks.write(dump(dict(report, pair_id=pair_id)) + "\n")
                if report["gaps"]:
                    gaps.append(f"{pair_id} 需回查，详见 checks.jsonl")
                for stats in report["directions"]:
                    job["seeds"] += stats["seeds"]
                    job["checked"] += stats["checked"]
    if (opt, papers) != plan(path) or setup != engine() or code != sha(__file__):
        raise ValueError("原件、清单或脚本变化，本次底稿不可沿用")
    review = any(it["gaps"] for it in inventory + jobs)
    result = dict(options=opt, papers=papers, inventory=inventory, jobs=jobs, review=review,
                  max_area=max_area, max_votes=_VOTES, max_group=_BUCKET, max_details=_DETAILS,
                  cell_fields=_FIELDS, exhaustive=False, engine=setup, mosaic_sha256=code)
    lines = ["# 跨轴补查", "", "仅列探索性候选。范围限不同区域，0 项须结合有效种子和缺口解释。",
             "候选按原始位置搜索。核清单位、字段身份、共用对照与派生公式后，再判断应否独立。",
             "原件版本、未选表和读取问题见 [运行清单](run.json)，方向与触限见 [区域对](checks.jsonl)。",
             "[候选](hits.jsonl) 与 [逐格明细](cells.jsonl.gz) 通过 id 对应，含原始数值，仅作本地底稿。", "",
             "|论文|区域对|两侧有效种子|实际复算|数列|矩形|需回查的区域对或其他缺口|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for job in jobs:
        ids = " × ".join(safe(pid) for pid in job["papers"])
        lines.append(f"|{ids}|{job['checks']}|{job['seeds']}|{job['checked']}|"
                     f"{job['line']}|{job['block']}|{len(job['gaps'])}|")
    for item in inventory:
        lines.extend(f"- {safe(item['id'])}　{safe(g)}" for g in item["gaps"])
    (out / "总览.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save(out / "run.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-area", type=int, default=100_000, help="单个区域最多参与多少格")
    args = parser.parse_args()
    try:
        result = run(args.manifest, args.out, max_area=args.max_area)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        sys.exit(f"本轮未生成完整补查结果。{exc}")
    print(args.out / "总览.md")
    sys.exit(2 if result["review"] else 0)
