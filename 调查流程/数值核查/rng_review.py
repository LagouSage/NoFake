"""将单列参考流命中与两端实测比较分开展示。"""

from __future__ import annotations

import gzip
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from review import safe
from rng_library import describe

HEAD = [
    "原格或点",
    "原值",
    "抽取序号",
    "参考值 Z",
    "未舍入预测",
    "最终预测",
    "原值减预测",
    "状态",
    "第二段 W",
    "趋势自变量",
    "另一轴",
]
CATEGORIES = {
    "review": "原表待核",
    "disclosed": "登记用途待核",
    "plot_jitter": "绘图抖动待排",
    "figure": "图上坐标",
    "order_unknown": "仅集合对应",
    "linked_trend": "同序趋势列",
}
METHODS = {
    "ordered": "有序",
    "trend": "序号趋势",
    "paired_trend": "配对轴趋势",
    "unordered": "按秩",
    "two_stream": "双段扰动",
}


def equation(rule):
    result = f"{rule['a']:.12g}{rule['b']:+.12g}×Z"
    if "g" in rule:
        result = f"({result})×(1{rule['g']:+.10g}×W)"
    for power, c in enumerate(rule.get("poly", []), 1):
        if c:
            result += f"{c:+.12g}×X^{power}"
    if rule["step"]:
        result = f"round({result}, {-int(round(math.log10(rule['step'])))})"
    return result


def _items(folder):
    with (folder / "rng_hits.jsonl").open(encoding="utf-8") as fp:
        return [json.loads(line) for line in fp]


def _where(h):
    f = h["source"]
    origin = f"{Path(f['path']).name} / {f['sheet']}"
    if f["source"] != "table":
        origin += f" / {f['family']} {f['scope']}"
    return safe(f"{origin} / {h['first']}…{h['last']}")


def _relations(hits, chains):
    lines = []
    by_id = {h["id"]: h for h in hits}
    for group in chains:
        members = [by_id[i] for i in group["ids"]]
        if group["type"] == "continuous":
            positions = " → ".join(h["first"] for h in members)
            lines.append(
                f"- 连续抽取 {group['kind']} · 种子 {group['seed']} · "
                f"第 {members[0]['start']}–{members[-1]['end']} 项，"
                f"{sum(h['hits'] for h in members)}/{sum(h['valid'] for h in members)}。"
                f"按抽取次序列出各段首格　{positions}。"
            )
        else:
            lines.append(
                f"- 共用起点 {group['kind']} · 种子 {group['seed']} · 第 {members[0]['start']} 项　"
                + "、".join(h["first"] for h in members)
                + "。"
            )
    related = [h for h in hits if h.get("linked")]
    if related:
        lines += [
            "",
            f"另有 {len(related)} 个趋势列或图上坐标与已检出的表段共用抽取区间。核对衍生计算和绘图，避免重复计数。",
            "",
        ]
        for h in related:
            refs = "、".join(_where(by_id[i]) for i in h["linked"][:4])
            lines.append(f"- {_where(h)} ↔ {refs}")
    for h in hits:
        prev = h.get("preceding", {})
        for trial in prev.get("candidates", [])[:5]:
            std = "样本标准差" if trial["ddof"] else "总体标准差"
            lines.append(
                f"- {_where(h)}　前段 {trial['first']}…{trial['last']} 的均值与{std}"
                f"代入可重现 {trial['hits']}/{h['valid']} 格。{equation(trial['rule'])}。"
                f"相邻前段共试 {prev['trials']} 组，符合 {len(prev['candidates'])} 组，属事后追溯。"
            )
    return lines


def _rows(hits, margin=0.0):
    lines = [
        "|编号|分类|文件、表和位置|参考流与种子|抽取位置|规则|吻合/分母|例外|排序分|",
        "|---|---|---|---|---|---|---:|---|---:|",
    ]
    for h in sorted(hits, key=lambda x: (x["category"] != "review", -x["score"], x["id"])):
        interval = f"{h['start']}–{h['end']}"
        if "second_start" in h:
            interval += f"，W {h['second_start']}–{h['second_end']}"
        name = describe(h["stream"]) + " · " + str(h["seed"])
        rule = METHODS[h["method"]] + " · " + equation(h["rule"])
        exceptions = "、".join(h["exceptions"][:10]) or "无"
        if len(h["exceptions"]) > 10:
            exceptions += f" 等 {len(h['exceptions'])} 个"
        lines.append(
            f"|{h['id']}|{CATEGORIES[h['category']]}|{_where(h)}|{name}|{interval}|{rule}|"
            f"{h['hits']}/{h['valid']}|{exceptions}|{h['score'] - margin:.1f}|"
        )
    return lines


def section(folder, rg):
    c = rg.get("counts", {})
    link = "../jobs/" + folder.name + "/"
    lines = [
        "",
        "## 计算机生成数据检查",
        "",
        f"模式 {rg['mode']}，进入至少一条检索路径 {c.get('searched', 0)}/{c.get('signals', 0)} 段或轴。"
        f"无序过短 {c.get('unordered_short',0)}，过长 {c.get('unordered_long',0)}，触限 {c.get('budget',0)}。"
        f"参考流 {rg.get('stream_count', 0)} 条，指纹 {rg.get('fingerprint_count', 0)} 个。"
        f"实际核过 {c.get('fingerprints', 0)} 个观测指纹、{c.get('coarse_windows', 0)} 个粗精度与趋势窗口、"
        f"{c.get('unordered_checked', 0)} 个无序段。详见[覆盖记录]({link}coverage.json)的 rng 字段。",
        f"[序列候选]({link}rng_hits.jsonl) · [逐格明细]({link}rng_cells.jsonl.gz) · [整批复核](随机数复核.md)",
        "",
        "数字对应关系只供追溯。先排除有披露的模拟、随机分组、插补、重采样、绘图抖动和参考数据重复。"
        "排序分只用于安排核查先后。图像单位为 PDF 点或图像像素，不能当作作者原值。",
        "",
    ]
    if rg["hits"]:
        hits = _items(folder)
        lines.extend(_rows(hits))
        lines.extend(["", *_relations(hits, rg.get("chains", []))])
    elif rg.get("gaps"):
        lines.append("本轮未报告序列候选，存在专项缺口。")
    else:
        lines.append("本轮完成的范围内未报告序列候选。")
    lines.extend(["", "### 分区与其他线索", ""])
    for area in rg.get("areas", []):
        src = area["source"]
        label = safe(f"{Path(src['path']).name} / {src['sheet']}!{src['range']}")
        counts = "，".join(
            f"{k} {v['values']}/{v['finite']} 格，短段 {v['short']} 格，低变化 {v['low_variation']} 格"
            for k, v in area["axes"].items()
        )
        scope = area.get("search", {})
        lines.append(f"- {label}　{counts}。检索 {scope.get('searched',0)}/{scope.get('extracted',0)} 段。{area.get('formula_status', '')}")
        if area["formulas"]:
            example = "、".join(x["cell"] + " " + "/".join(x["functions"]) for x in area["formulas"][:8])
            lines.append(f"  - 直接含随机函数 {len(area['formulas'])} 格。{example}。完整公式见覆盖记录。")
        for z in area["changes"][:12]:
            lines.append(
                f"  - 存值精度变化 {z['first']}…{z['last']} 共 {z['n']} 格，至多 {z['digits']} 位小数。核对仪器导出与取整。"
            )
        for check in area["constraints"]:
            lines.append(
                f"  - {safe(check['rule']['reason'])}，违反 {check['failed']}/{check['valid']} 格。"
                + "、".join(check["cells"][:10])
            )
        for pair in area["structure"][:6]:
            lines.append(
                f"  - 同表波动或 SD 接近 {'/'.join(pair['columns'])}，n={pair['n']}，r={pair['r']:.6g}。核共同来源。"
            )
    for fig in rg.get("figures", []):
        scope = fig.get("search", {})
        lines.append(
            f"- 图形 {safe(Path(fig['file']['path']).name)}　{fig.get('pages_examined', 0)} 页，"
            f"位图 {fig.get('embedded', 0)} 幅，略过小图或扫描页 {fig.get('small_or_scan', 0)} 幅，"
            f"暗底反极性分析 {len(fig.get('dark_inverted', []))} 幅，检索轴 {scope.get('searched',0)}/{fig['axes']} 个。"
        )
        for skipped in fig.get("skipped", [])[:5]:
            lines.append(f"  - 未检索 {safe(skipped['sheet'])} {safe(skipped.get('family',''))} "
                         f"{skipped['axis']} 共 {skipped['size']} 点（{skipped['reason']}）")
        for term, places in fig.get("terms", {}).items():
            pages = "、".join(str(p) for p, _ in places)
            lines.append(f"  - 用途检索　{term}见文件第 {pages} 页，逐项核对是否涉及该批读数。")
    if rg.get("gaps"):
        lines.extend(["", "### 专项缺口", "", *(f"- {safe(g)}" for g in rg["gaps"])])
    lines.extend(["", *(f"- {x}" for x in rg.get("notes", []))])
    return lines


def overview(dest, results):
    lines = [
        "# 随机数序列复核",
        "",
        "[返回核查总览](核查总览.md)",
        "",
        "逐格候选按原表和图像分别核实。抽取位置从 1 开始。整批排名再扣除单篇任务数的二进制对数，"
        "保留所有候选。分数为筛查指标，不是概率。只有用途和原件都核定后才进入调查成果。",
        "",
    ]
    total = sum(r["single"] for r in results)
    by_stream = defaultdict(list)
    for number, row in enumerate(results, 1):
        if not row["single"]:
            continue
        label = safe(row["papers"][0])
        lines.extend(
            [
                f"## [{label}](复核-{number:04}.md)",
                "",
                f"{row['rng']} 个候选，{row['formulas']} 个直接随机公式，{row['rng_gaps']} 项专项缺口。",
                "",
            ]
        )
        if row["rng"]:
            folder = dest.parent / "jobs" / row["folder"]
            items = _items(folder)
            rg = json.loads((folder / "coverage.json").read_text(encoding="utf8"))["rng"]
            counts = "，".join(f"{CATEGORIES[k]} {v}" for k, v in sorted(rg.get("categories", {}).items()))
            lines.extend([counts, "", *_relations(items, rg.get("chains", [])), ""])
            lines.extend(_rows(items, math.log2(total)))
            for h in items:
                if h["source"]["source"] == "table":
                    by_stream[h["stream"], h["seed"]].append((label, h))
        lines.append("")
    lines.extend(
        [
            "## 跨篇相同参考区间",
            "",
            "仅关联已命中的表格。常用种子可被独立采用，相同序列起点本身不证明跨篇复制。"
            "需另核原件哈希、数据身份和文中用途。",
            "",
        ]
    )
    n = 0
    for (kind, seed), items in by_stream.items():
        for (p, a), (q, b) in combinations(items, 2):
            if p == q:
                continue
            lo, hi = max(a["start"], b["start"]), min(a["end"], b["end"])
            if hi - lo + 1 >= 8:
                n += 1
                if n <= 250:
                    lines.append(f"- {p} {a['id']} ↔ {q} {b['id']}　{kind} · {seed} · {lo}–{hi}")
    lines.append(f"\n共有 {n} 对，页面最多展示 250 对。")
    (dest / "随机数复核.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def rng_detail(run, uid):
    index = json.loads((run / "run.json").read_text(encoding="utf-8"))
    for job in index["jobs"]:
        if not job.get("rng"):
            continue
        folder = run.parent / "jobs" / job["folder"]
        for hit in _items(folder):
            if hit["id"] == uid:
                with gzip.open(folder / "rng_cells.jsonl.gz", "rt", encoding="utf-8") as fp:
                    for line in fp:
                        if uid in line:
                            obj = json.loads(line)
                            if obj["id"] == uid:
                                return dict(hit=hit, columns=HEAD, cells=obj["cells"])
                raise ValueError("随机数逐格文件损坏")
    raise ValueError("本轮没有此随机数编号")
