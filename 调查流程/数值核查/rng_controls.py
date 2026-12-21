"""对锁定位置和模型做其他种子对照。重排仅限实验设计明确可交换时使用。"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from inputs import dump
from rng_library import _group
from rng_patterns import transform
from rng_verify import load, verify_records


def fixed_scores(hit, y, x, seeds):
    rule = hit["rule"]
    total = max(hit["end"], hit.get("second_end", 0))
    draws = _group(hit["stream"], seeds, total)
    x1 = draws[:, hit["start"] - 1 : hit["end"]]
    baseline = rule["a"] + rule["b"] * x1
    if "g" in rule:
        x2 = draws[:, hit["second_start"] - 1 : hit["second_end"]]
        baseline *= 1 + rule["g"] * x2
    for degree, c in enumerate(rule.get("poly", []), 1):
        baseline += c * x[None, :] ** degree
    pred = transform(baseline, rule["step"])
    if hit["method"] == "unordered":
        # 无序比较时其他种子也获得自由排序的同等待遇。
        pred.sort(axis=1)
        y = np.sort(y)
    return np.sum(abs(y - pred) <= hit["tol"], axis=1)


def seed_controls(record, size=1000):
    h = record["hit"]
    kind = h["stream"]
    if kind.startswith(("export_", "vba_fresh")):
        return dict(id=h["id"], skipped="没有足够的独立对照种子")
    seeds = [s for s in range(size) if s != h["seed"]]
    if kind.startswith("matlab."):
        seeds = [s for s in seeds if s != 5489]
    if kind.startswith("atp_win."):
        seeds = [s for s in seeds if s < 32768]
    if kind.startswith("vba_"):
        from rng_ref.generators.vba import index_seeds

        seeds = index_seeds(kind.split(".")[0], [h["seed"], *seeds])[1:]
    if not seeds:
        return dict(id=h["id"], skipped="无对照")
    y = np.array([row[1] for row in record["rows"]])
    x = np.array([row[9] for row in record["rows"]], dtype=float)
    scores = []
    for i in range(0, len(seeds), 256):
        scores.extend(fixed_scores(h, y, x, seeds[i : i + 256]).tolist())
    return dict(
        id=h["id"],
        seed=h["seed"],
        valid=len(y),
        observed=h["hits"],
        tested=len(scores),
        max=max(scores),
        median=float(np.median(scores)),
        max_seed=seeds[int(np.argmax(scores))],
        at_least=sum(v >= h["hits"] for v in scores),
        frequencies=dict(Counter(map(str, scores))),
    )


def permuted_full_search(y, bank, rounds, rng, labels, opt):
    """在给出的可交换层内重排，重做本列全部搜索，保留每轮最佳分。"""
    from rng_screen import _search, _select
    from rng_sources import Signal

    if len(labels) != len(y) or not np.isfinite(y).all():
        raise ValueError("分层必须逐项对应同一段有限数值")
    groups = [np.flatnonzero(labels == k) for k in np.unique(labels)]
    if all(len(group) == 1 for group in groups):
        raise ValueError("无可交换观测")

    def search(values):
        report = dict(counts=Counter())
        s = Signal(dict(source="table", axis="col", use="unknown"), values, 1, 1)
        results = _select(_search([s], bank, report, opt["rng_budget"]))
        if any(key.endswith("_skipped") and n for key, n in report["counts"].items()):
            raise ValueError("重排搜索触限")
        return max([hit["score"] for hit, _ in results], default=0.0)

    target = search(y)
    scores = []
    for _ in range(rounds):
        shuffled = y.copy()
        for group in groups:
            shuffled[group] = y[rng.permutation(group)]
        scores.append(search(shuffled))
    return dict(observed=target, rounds=rounds, at_least=sum(s >= target for s in scores), maxima=scores)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--id")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seeds", type=int, default=1000)
    cli.add_argument("--strata", type=Path, help="一个原序表段的可交换层，逐行写入分层标识")
    cli.add_argument("--rounds", type=int, default=199)
    cli.add_argument("--seed", type=int, default=20261220)
    args = cli.parse_args()
    if args.seeds < 2 or args.seeds > 100000 or args.rounds < 1:
        cli.error("种子上限须为 2 到 100000，重排轮数须为正数")
    records = list(verify_records(load(args.run, args.id)))
    if not records or not all(r["agreement"] for r in records):
        cli.error("未找到候选或回原件复算不符")
    result = dict(
        method="固定位置、模型与参数，替换种子。不是全搜索假阳性率。",
        sequential_seeds=args.seeds,
        rows=[seed_controls(r, args.seeds) for r in records],
    )
    if args.strata:
        import json

        from rng_index import get_index

        if (
            not args.id
            or records[0]["hit"]["source"]["source"] != "table"
            or records[0]["hit"]["method"] == "unordered"
        ):
            cli.error("分层重排须指定单个原序原表候选")
        labels = np.array(args.strata.read_text(encoding="utf-8-sig").splitlines())
        if any(not s.strip() for s in labels):
            cli.error("空层标识")
        opt = json.loads((args.run / "run.json").read_text(encoding="utf-8"))["options"]
        bank = get_index(opt["rng_mode"], dump(opt["rng_references"]))
        result["permutation"] = permuted_full_search(
            np.array([row[1] for row in records[0]["rows"]]),
            bank,
            args.rounds,
            np.random.default_rng(args.seed),
            labels,
            opt,
        )
        result.update(seed=args.seed, scope="指定列段内重做候选搜索，未重做其他选段和全篇择优")
    with args.out.open("x", encoding="utf8") as fp:
        fp.write(dump(result) + "\n")
    print("已复核", len(records), "项，对照结果", args.out)


if __name__ == "__main__":
    main()
