"""给定可交换的行分组，在相同范围、相同参数下重做筛查。只算经验对照频数。"""
import argparse
import json
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

from batch import load_paper, save
from inputs import engine, plan, sha
from screen import compare


def groups(values, width, independent, fixed_zero):
    # 数据区起始行是每批的起点。保留缺失格位置，按需固定因结构原因产生的零。
    result = []
    valid = np.isfinite(values)
    if fixed_zero:
        valid &= values != 0
    for start in range(0, len(values), width):
        idx = np.arange(start, min(start + width, len(values)))
        if independent:
            for j in range(values.shape[1]):
                rows = idx[valid[idx, j]]
                if len(rows) > 1:
                    result.append((rows, j))
        else:
            # 记录整体重排，保持行内各字段的配对。
            masks = defaultdict(list)
            for i in idx:
                state = valid[i].tobytes(), np.isnan(values[i]).tobytes()
                masks[state].append(i)
            for rows in masks.values():
                if len(rows) > 1 and valid[rows[0]].any():
                    result.append((np.asarray(rows), slice(None)))
    return result


def permute(area, bins, rng):
    shuffled = area.values.copy()
    for rows, col in bins:
        shuffled[rows, col] = area.values[rng.permutation(rows), col]
    # 原始文件和键不动。重排输出只保留计数，不导出模拟原格。
    return replace(area, values=shuffled)


def scan(areas, opt):
    best = Counter()
    gaps = []
    effective = 0

    def observe(hit, cells):
        n = hit.get("nonzero_hits", hit["hits"])
        best[hit["kind"]] = max(n, best[hit["kind"]])
        best["any"] = max(n, best["any"])

    for left, right in combinations_with_replacement(areas, 2):
        check = compare(left, right, opt, observe)
        if check.get("retry"):
            raise ValueError(f"本轮有未成功执行的检查 {check['gaps']}")
        gaps.extend(check["gaps"])
        effective += sum(check.get(axis, {}).get("effective", 0) for axis in opt["axes"])
    return dict(max_hits=dict(best), gaps=len(gaps), effective=effective)


def simulate(path, *, width, unit, rounds, seed, fixed_zero=False):
    if min(width, rounds) < 1 or unit not in ("row", "column"):
        raise ValueError("检查分组宽度、轮数及重排单位")
    opt, papers = plan(path)
    env = engine()
    areas, notes = [], []
    selected = set()
    for p in papers:
        data, log = load_paper(p, opt)
        if log["retry"] or not data:
            raise ValueError(f"{p['id']} 输入不完整 {log['gaps']}")
        for area in data:
            key = area.source["sha256"], area.source["sheet"]
            if key in selected or area.key_space:
                raise ValueError("每张表限一个无样本键的数值区域，避免重排同一原件两次或拆散键配对")
            selected.add(key)
            areas.append(area)
        notes.extend(log["gaps"])
    bins = [groups(a.values, width, unit == "column", fixed_zero) for a in areas]
    if any(not idx for idx in bins):
        raise ValueError("区域内没有可重排的行组")
    rng = np.random.default_rng(seed)
    original = scan(areas, opt)
    shuffled = []
    for _ in range(rounds):
        sample = [permute(a, idx, rng) for a, idx in zip(areas, bins)]
        shuffled.append(scan(sample, opt))
    if (opt, papers) != plan(path) or engine() != env:
        raise ValueError("原件或程序已变化，请重新核版")
    freq = {}
    for kind, n in original["max_hits"].items():
        freq[kind] = dict(observed=n,
                          same_kind=sum(r["max_hits"].get(kind, 0) >= n for r in shuffled),
                          any_kind=sum(r["max_hits"].get("any", 0) >= n for r in shuffled))
    return dict(engine=env, script=sha(Path(__file__)), papers=papers, options=opt, width=width,
                unit=unit, rounds=rounds, seed=seed, fixed_zero=fixed_zero, notes=notes,
                bins=[len(idx) for idx in bins], original=original, frequencies=freq, shuffled=shuffled,
                scope="仅比较本清单相同搜索下的最大非零命中数。可交换性、未列范围及独立性须另核。")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--unit", choices=("row", "column"), required=True)
    cli.add_argument("--width", type=int, required=True)
    cli.add_argument("--rounds", type=int, default=199)
    cli.add_argument("--seed", type=int, default=20261213)
    cli.add_argument("--fixed-zero", action="store_true")
    args = cli.parse_args()
    result = simulate(args.manifest, width=args.width, unit=args.unit, rounds=args.rounds,
                      seed=args.seed, fixed_zero=args.fixed_zero)
    save(args.out, result)
    print(json.dumps(result["frequencies"], ensure_ascii=False))
    raise SystemExit(2 if result["original"]["gaps"] or any(r["gaps"] for r in result["shuffled"]) else 0)
