"""整批背景对照。替换常用种子后，按相同深度、参数和材料重跑检索，单独保存输出。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from batch import load_paper
from inputs import dump, engine, sha
from rng_index import StreamIndex
from rng_library import _group, library_plan
from rng_ref.generators import vba
from rng_screen import screen


def decoys(mode, seed):
    # 常见种子在各分布间共享替换，尽可能保留原库之间的依赖结构。
    plan = list(library_plan(mode))
    forbidden = {s for _, items, _ in plan for s in items}
    forbidden.add(5489)
    rng = np.random.default_rng(seed)
    mapping = {}
    vba_states = {
        vba.start_state(k.split(".")[0], i) for k, items, _ in plan if k.startswith("vba_") for i in items
    }
    for kind, original, n in plan:
        name = kind.split(".")[0]
        if name == "vba_fresh":
            continue
        space = name if name.startswith("vba_") or name == "atp_win" else "regular"
        # 工具库 Windows 只用 15 位正种子。VBA 按起始状态而非整数去重。
        low, high = (1, 32768) if space == "atp_win" else (2**24, 2**31 - 1)
        for prior in original:
            if (space, prior) in mapping:
                continue
            for _ in range(50_000):
                candidate = int(rng.integers(low, high))
                if candidate in forbidden:
                    continue
                if name.startswith("vba_"):
                    state = vba.start_state(name, candidate)
                    if state in vba_states:
                        continue
                    vba_states.add(state)
                mapping[space, prior] = candidate
                forbidden.add(candidate)
                break
            else:
                raise ValueError(f"无法生成等量对照 {name}")
        seeds = [mapping[space, i] for i in original]
        yield kind, seeds, _group(kind, seeds, n), original


def run_control(run, seed=20261220):
    manifest = json.loads((run / "run.json").read_text(encoding="utf-8"))
    if manifest["engine"] != engine():
        raise ValueError("请用本轮对应的程序与依赖执行，以保持搜索方法一致")
    opt = manifest["options"]
    mode = opt["rng_mode"]
    if mode == "off":
        raise ValueError("本轮关闭了序列检查")
    bank = StreamIndex(mode, controls=decoys(mode, seed))
    output = dict(
        seed=seed,
        mode=mode,
        run=run.name,
        run_sha256=sha(run / "run.json"),
        method="整批替换参考种子，保留各流搜索深度并重新择优。排除无种子 VBA 与外部参考。"
        "这是等规模背景检查，不是全局假阳性率或显著性。",
        references=bank.families,
        streams=len(bank.series),
        draws=bank.size,
        fingerprints=len(bank.keys),
        excluded_exports=len(opt.get("rng_references", [])),
        papers=[],
    )
    jobs = {j["papers"][0]: j for j in manifest["jobs"] if j["single"]}
    for paper in manifest["papers"]:
        # 仅复用固定的原件范围，不读取原候选坐标、种子、公式、参数或例外。
        sources = paper["files"] + paper.get("figures", [])
        if any("error" in f or sha(f["path"]) != f["sha256"] for f in sources):
            raise ValueError(f"{paper['id']} 的原件缺失或已改变")
        areas, notes = load_paper(paper, opt)
        if notes["retry"]:
            raise ValueError(f"{paper['id']} 原表读取有缺口")
        hits = []
        report = screen(
            areas, paper.get("figures", []), opt, lambda h, _, dest=hits: dest.append(h), control_bank=bank
        )
        if report["retry"] or any(sha(f["path"]) != f["sha256"] for f in sources):
            raise ValueError(f"{paper['id']} 背景对照未完成")
        original = jobs[paper["id"]]
        folder = run.parent / "jobs" / original["folder"]
        info = json.loads((folder / "coverage.json").read_text(encoding="utf-8"))["rng"]
        if any(
            info["counts"].get(k, 0) != report["counts"].get(k, 0)
            for k in ("signals", "searched", "coarse_windows", "unordered_checked", "fingerprints")
        ):
            raise ValueError("与原搜索的覆盖不一致")
        output["papers"].append(
            dict(
                id=paper["id"],
                counts=report["counts"],
                gaps=report["gaps"],
                observed=original["rng"],
                control=len(hits),
                candidates=hits,
            )
        )
        print(
            paper["id"],
            "原搜索",
            original["rng"],
            "背景库",
            len(hits),
            "专项缺口",
            len(report["gaps"]),
            flush=True,
        )
    if engine() != manifest["engine"]:
        raise ValueError("复算过程中程序已变")
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--seed", type=int, default=20261220)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result = run_control(args.run.resolve(), args.seed)
    with args.out.open("x", encoding="utf8") as fp:
        fp.write(dump(result) + "\n")


if __name__ == "__main__":
    main()
