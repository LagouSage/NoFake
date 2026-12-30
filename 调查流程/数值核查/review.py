"""分论文和论文对生成复核页，按编号查看原格。"""
import argparse
import csv
import gzip
import heapq
import json
import re
from collections import defaultdict
from itertools import chain
from pathlib import Path

from openpyxl.utils.cell import coordinate_to_tuple


KINDS = {"shift": "平移", "scale": "缩放", "copy": "复制或接近", "near_copy": "小幅差异",
         "affine": "仿射", "record": "多字段记录", "block": "连续记录"}
MODES = {"order": "原序", "reverse": "倒序", "voted": "远距", "sorted": "排序",
         "fields": "记录", "key": "按键"}


def safe(value):
    return str(value).replace("|", "｜").replace("\n", " ").replace("\r", " ").replace("<", "＜")


def _where(source):
    return safe(f"{source['paper']} / {Path(source['path']).name} / {source['sheet']}!{source['range']}")


def _priority(hit):
    # 只决定查看顺序。每个区域和手法都留入口。
    weak = (hit.get("low_diversity") or hit.get("overlap_cells") or
            hit["kind"] == "near_copy" or hit["mode"] == "sorted")
    return bool(weak), -hit.get("nonzero_hits", hit["hits"]), hit["id"]


def _line(hit):
    kind = KINDS[hit["kind"]]
    mode = MODES[hit["mode"]]
    if hit["axis"] == "record":
        mode = "倒序" if hit["direction"] < 0 else mode
        rule = f"{hit['nrows']} 行 × {hit['ncols']} 列"
    else:
        rule = f"y≈{hit['a']:.10g}x{hit['b']:+.9g}"
        if hit["offset"]:
            mode += f" {hit['offset']:+}"
    start = " ↔ ".join("…".join(hit[k]) for k in ("left", "right"))
    if "column_pairs" in hit and len(hit["column_pairs"]) <= 12:
        start += " (" + ", ".join(f"{u}→{v}" for u, v in hit["column_pairs"]) + ")"
    status = "低辨识" if _priority(hit)[0] else "待复核"
    if hit.get("overlap_cells"):
        status = f"共享 {hit['overlap_cells']} 格"
    return (f"|{hit['id']}|{hit['check']}|{status} · {kind}|{start}|{mode} · {rule}|"
            f"{hit['hits']}/{hit['valid']}|{hit['zero_pairs']} / {hit['both_missing']} / {hit['one_missing']}|")


def _gaps(items):
    # 同一项缺口可以涉及数百个区域。压缩同类提示，逐项原文仍在 coverage.json。
    groups = defaultdict(list)
    lines = []
    for msg in items:
        match = re.match(r"表对 (\d+) (.+)", msg)
        if not match:
            lines.append("- " + safe(msg))
            continue
        issue = match[2].rstrip("。")
        if "向量对" in issue and "触限" in issue:
            issue = issue[:3] + " 向量对触限，分区或提高上限"
        elif "远距候选" in issue:
            issue = issue[:3] + " 远距提名超出上限，提高 extra_lags 或指定 offset"
        groups[issue].append(match[1])
    for issue, indices in groups.items():
        ids = "、".join(indices[:8]) + (" 等" if len(indices) > 8 else "")
        lines.append(f"- {len(indices)} 项，区域对 {ids}。{safe(issue)}。明细及原数见覆盖记录。")
    return lines or ["本轮未记录运行缺口，仍须核工作表、口径与搜索范围。"]


def _fragments(hits):
    """不同起点的两个不交叠同序区段即可提示。候选数不相加，参数须回原件锁定。"""
    groups = defaultdict(list)
    for h in hits:
        if h["mode"] not in ("order", "voted") or _priority(h)[0]:
            continue
        axis = h["axis"]
        dimension = 0 if axis == "col" else 1
        pos = [coordinate_to_tuple(c) for name in ("left","right") for c in h[name]]
        vectors = tuple(pos[i][1-dimension] for i in (0,2))
        # 只为提示合并浮点尾差。不得直接把四舍五入的系数用作证据。
        key = (h["check"], axis, vectors, h["kind"], format(h["a"], ".9g"), format(h["b"], ".9g"))
        groups[key].append((*[p[dimension] for p in pos], h["id"], h["offset"]))
    results = []
    for key, items in groups.items():
        if len(items) < 2:
            continue
        # 按左侧起点迭代，堆里保存尚未结束的窗口，记录已结束窗口中最早的右端点。
        waiting, prior = [], None
        for start, stop, other, end, uid, d in sorted(items):
            while waiting and waiting[0][0] < start:
                finished = heapq.heappop(waiting)[1:]
                if prior is None or finished < prior:
                    prior = finished
            if prior is not None and prior[0] < other:
                results.append((key, prior[1], uid, prior[2], d))
                break
            heapq.heappush(waiting, (stop, end, uid, d))
    return results


def page(dest, folder, number):
    report = json.loads((folder / "coverage.json").read_text(encoding="utf-8"))
    title = " × ".join(safe(x) for x in report["papers"])
    lines = [f"# {title}", ""]
    if "audit" in report:
        lines.extend([f"[图表与数值专项、定参复读和模拟对照](专项-{number:04}.md)",""])
    lines.extend(["## 覆盖缺口", ""])
    lines.extend(_gaps(report["gaps"]))
    from audit_scope import review_lines
    lines.extend(review_lines(report, safe))
    if "rng" in report:
        from rng_review import section
        lines.extend(section(folder,report["rng"]))
    inv = report.get("inventory", {})
    if inv.get("summaries"):
        lines.extend(["", "## 刊出数字复算", ""])
        for r in inv["summaries"]:
            lines.append(f"- {safe(r['location'])} · {r['status']}　{safe(r['calculation'])}　{safe(r['conditions'])}")
    if inv.get("model"):
        from model_audit import render_markdown
        lines.append("")
        lines.extend(render_markdown(inv["model"], heading="## 模型、数据划分与代码核查"))
    if inv.get("tables"):
        lines.extend(["", "## 读表和弱提示", ""])
        for t in inv["tables"]:
            info = t["info"]
            label = safe(Path(t["path"]).name + " / " + t["sheet"])
            lines.append(f"- {label}　{info.get('numeric', 0)} 个数值，其中普通文本数字 "
                         f"{info.get('counts', {}).get('text_numbers', 0)} 个。公式 {info.get('formulas', '未知')} 个。"
                         f"{'隐藏表' if info.get('hidden') else ''}")
            for item in t.get("profile", []):
                lines.append(f"  - {safe(item['location'])}　{safe(item['reason'])}")
    areas = ["", "## 区域对", "", "序号从 0 开始。每行末尾给出有效数列对齐次数和记录比对的字段数。", ""]
    for c in report["checks"]:
        axes = "，".join(f"{name} 连续实查/达标 {c[name].get('searched', 0)}/{c[name].get('effective', 0)}，"
                         f"不同向量位移（尝试/已分配理论/全部理论）{c[name].get('positions_tested',0)}/"
                         f"{c[name].get('positions_possible',0)}/{c[name].get('positions_all',0)}"
                         f"，另补 {c[name].get('recovered_positions',0)} 个不同向量位移，"
                         f"新增连续规则对齐（含自比）{c[name].get('recovered_searches',0)}"
                         for name in ("col", "row") if name in c)
        info = c.get("records", {})
        mode = "已映射" if info.get("mapping") == "named" else "按位置待核"
        status = " · 待补查" if c["gaps"] else ""
        areas.append(f"- **{c['check']}**　{_where(c['left'])} ↔ {_where(c['right'])}　"
                     f"{axes}　{mode} {info.get('fields', 0)}{status}")
    header = ["|编号|区域对|提示|两端首末格|规则或大小|吻合/有效|共同零 / 共同非数值 / 单侧非数值|",
              "|---|---:|---|---|---|---:|---|"]
    lines.extend(["", "## 数值与记录候选", "",
                  "优先看非零命中较多的候选。同一底层数据的重复条目合并复核。"
                  "数列不计共同零，多字段记录的实值分母含共同零。共同非数值须查缺失码是否相同。",
                  "首末格仅供定位，换列、按键或排序后请看逐格明细。公式显示约数，原参数见候选文件。", ""])
    first, rest = {}, []
    with (folder / "hits.jsonl").open(encoding="utf-8") as f:
        for line in f:
            h = json.loads(line)
            k = h["check"], h["kind"]
            if k not in first:
                first[k] = h
            elif _priority(h) < _priority(first[k]):
                rest.append(first[k])
                first[k] = h
            else:
                rest.append(h)
    fragments = _fragments(chain(first.values(), rest))
    if fragments:
        lines.extend(["### 同一对数列有多段相近规则", "",
                      "下列每组列两个同序、两端各自不交叠的候选。系数按 9 位有效数字分组。"
                      "先在原格锁定参数，检查中间跳过了哪些记录，按调查流程做跳行复核。", ""])
        for (c, axis, vectors, kind, a, b), left, right, d1, d2 in fragments:
            lines.append(f"- 区域对 {c} · {KINDS[kind]} · a≈{a}，b≈{b} · "
                         f"{left}（错位 {d1}）和 {right}（错位 {d2}）")
        lines.append("")
    if first:
        lines.extend(["### 每个区域对和手法先看一项", ""])
        lines.extend(header)
        lines.extend(_line(h) for h in sorted(first.values(), key=_priority))
    else:
        lines.append("本次范围内未生成数列或记录候选。先核缺口、原件、汇总及短组。")
    lines.extend(areas)
    if rest:
        lines.extend(["", "## 其余候选", "", *header])
        lines.extend(_line(h) for h in sorted(rest, key=_priority))
    name = f"复核-{number:04}.md"
    (dest / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return name


def detail(run, uid):
    if uid.startswith("AUD-"):
        from audit_review import detail as audit_detail
        return audit_detail(run,uid)
    if uid.startswith("RNG-"):
        from rng_review import rng_detail
        return rng_detail(run,uid)
    index = json.loads((run / "run.json").read_text(encoding="utf-8"))
    for job in index["jobs"]:
        folder = run.parent / "jobs" / job["folder"]
        with (folder / "hits.jsonl").open(encoding="utf-8") as f:
            entries = (json.loads(s) for s in f if uid in s)
            hit = next((h for h in entries if h["id"] == uid), None)
        if hit is None:
            continue
        meta = json.loads((folder / "coverage.json").read_text(encoding="utf-8"))
        check = meta["checks"][hit["check"]]
        with gzip.open(folder / "cells.jsonl.gz", "rt", encoding="utf-8") as f:
            for s in f:
                if uid in s:
                    obj = json.loads(s)
                    if obj["id"] == uid:
                        return dict(hit=hit, left=check["left"], right=check["right"], cells=obj["cells"])
        raise ValueError("逐格明细损坏或不完整，请从原件重跑")
    raise ValueError("本轮未找到该编号")


def _text(x):
    # 公式和不受信任的文本仅作文本展示，精度以 JSON 和原件为准。
    if isinstance(x, str) and x.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + x
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="含核查总览.md 的目录")
    parser.add_argument("id", help="复核页中的候选编号")
    parser.add_argument("--out", type=Path, help="将逐格值另存为新的 TSV 文件")
    args = parser.parse_args()
    item = detail(args.run.resolve(), args.id)
    if args.out:
        with args.out.open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            if args.id.startswith("AUD-"):
                from audit_review import tabular
                writer.writerow(["编号","记录路径（序号从 0 起）","数值或文本"])
                for row in tabular(item):
                    writer.writerow([args.id,*map(_text,row)])
                print(args.out)
                return
            if args.id.startswith("RNG-"):
                from rng_review import HEAD
                writer.writerow(["编号",*HEAD])
            else:
                writer.writerow(["编号", "原格 X", "原格 Y", "X", "Y", "预测", "Y减预测", "状态", "位置", "公式 X", "公式 Y"])
            for row in item.pop("cells"):
                writer.writerow([args.id, *map(_text, row)])
    print(json.dumps(item, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
