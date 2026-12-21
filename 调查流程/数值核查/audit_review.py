"""按编号核实专项明细，提供分任务复核页和原件重跑。"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

from inputs import dump, engine, fingerprint, sha
from review import safe

LABELS = dict(
    candidate="待复算",
    review="核口径",
    compatible="相符",
    unresolved="待补查",
    simulation="模拟对照",
    recheck="定参复读",
    influence="敏感性",
    weak="弱提示",
)
TYPES = dict(
    error_mapping="均值与误差列",
    bar_mapping="柱图配对",
    panel="登记面板",
    panels="面板登记",
    segments="分段变换",
    permutation="乱序对应",
    rounded_permutation="乱序仿射后舍入",
    residual="标准化波动",
    joint="联合记录",
    missing_pattern="缺失分布",
    categorical="分类序列",
    influence="影响复算",
    formula_constant="夹入常量",
    formula_reference="引用变化",
    formula_cache="缓存差异",
    formula="公式模板",
    measurement="测量约束",
    grid="精度提示",
    rounded="舍入关系",
    formula_value="公式数值复算",
    formula_compare="公式与缓存比较",
    mosaic="换轴与局部块",
    blocks="同形块",
    repeats="短组",
    matrix="大矩阵",
    spread="重复离散度",
    chains="跳行路径",
    controls="分层对照",
    verify="从原件定参复读",
    sensitivity="植入对照",
    patterns="向量比较",
    pair="区域分配",
    summary_link="均值锁定",
    mosaic_dispatch="换轴调度",
    pdf_paths="PDF 路径解析",
    summary_discovery="误差表头",
    bar_link="图表定位",
    followup="复读提名",
    matrix_read="流式载入",
    joint_bucket="联合索引",
    rectangles="分块",
    figure="图件",
    figure_registry="图框登记",
    time_grid="时间轴另计",
    common_grid="共同时间段",
    panel_points="图表观测位置",
    recovery="常规触限补查",
)
PRIORITY = [
    "panel",
    "bar_mapping",
    "error_mapping",
    "segments",
    "blocks",
    "joint",
    "permutation",
    "formula_reference",
    "formula_constant",
    "measurement",
    "mosaic",
    "chains",
    "rounded",
]


def label(s):
    return TYPES.get(s, s)


def _items(folder):
    with (folder / "audit.jsonl").open(encoding="utf-8") as f:
        for row in f:
            yield json.loads(row)


def _where(source):
    if not isinstance(source, dict):
        return safe(source)
    name = Path(source.get("path", "")).name
    if "sheet" in source:
        return safe(f"{name} / {source['sheet']}!{source.get('range', '')}")
    if "page" in source:
        return safe(f"{name} p.{source['page']}")
    return safe(name or source.get("transcribed", ""))


def _scope(s):
    if isinstance(s, list):
        return " ↔ ".join(_where(r) for r in s)
    if isinstance(s, int):
        return "区域对 " + str(s)
    return _where(s)


def _value(v):
    if v is None:
        return "缺"
    return f"{v:.9g}" if isinstance(v, float) else str(v)


def _panel(row):
    d = row["data"]
    lines = []
    if row["kind"] == "panel":
        lines.extend(["", f"**{safe(d['id'])}**　{safe(d['claim'])}（{safe(d['unit'])}）", ""])
        for s in d["series"]:
            name = safe(s["label"])
            n = s.get("sample_size")
            if n:
                lines.append(
                    f"- {name} 的声明 n={n['declared']}（{safe(n['unit'])}），原组宽度 {n['units']}。{n['note']}"
                )
            if "subsets" in s:
                sub = s["subsets"]
                lines.append(
                    f"- {name}　固定组合已查 {sub['tested']}/{sub['total']}，全部观测位置相符 "
                    f"{sub.get('complete', 0)} 组。没有任何已试组合符合的位置数为 {len(sub.get('outside_all', []))}。"
                )
            if s.get("integer_denominator"):
                lo, hi = s["integer_denominator"]
                lines.append(f"- {name}　按全部观测误差窗求交，共同正整数分母范围为 [{lo}, {hi}]。")
            if s["bound_violations"]:
                for k in s["bound_violations"][:15]:
                    v = s["integral"]["points"][k]
                    lines.append(
                        f"- {name}　{v['range']} 最高 {v['maximum_cell']}={_value(v['maximum'])}，"
                        f"积分范围 [{_value(v['lower'])}, {_value(v['upper'])}]，"
                        f"读图 {_value(v['observed'])} ± {_value(v['error'])}。"
                    )
            if "curve" in s:
                c = s["curve"]
                lines.append(
                    f"- {name} {len(c['variants'])} 个全点及留出模型，符合 {len(c['successful'])} 个，"
                    f"失败 {c['failed']} 个，最接近为 {safe(c['best']['omitted'])}。"
                )
        if d["mapping"].get("complete"):
            lines.append(
                "- 观测对应原表第 "
                + "、".join(str(i + 1) for i in d["mapping"]["order"])
                + " 组，按登记顺序计。"
            )
    elif row["kind"] == "bar_mapping":
        labels = d["plot"]["labels"]
        lines.append(
            "- "
            + safe("，".join(f"{labels[i]} → {d['labels'][j]}" for i, j in enumerate(d["stats"]["order"])))
            + f"。最大绝对差 {_value(d['max_error'])}，读图窗 {_value(d['plot']['uncertainty'])}。"
        )
        if d["inferred_label"] is not None:
            lines.append("- 其中第 " + str(d["inferred_label"] + 1) + " 个原始组名按剩余项推定，请核图注。")
        reversed_labels = [d["plot"]["headers"][i] for i in d["direction"].get("reversed", [])]
        if reversed_labels:
            lines.append(
                "- 按图例与表中原标签计算的组间差值方向相反，涉及 " + safe("、".join(reversed_labels)) + "。"
            )
    elif row["kind"] == "error_mapping":
        lines.append(
            f"- 最吻合规则最大绝对差 {_value(d['best']['max_error'])}，完整拟合 {d['complete_models']} 种。"
            "缺失位置 " + ("、".join(d["missing"][:10]) or "无") + "。核实图上所用误差列。"
        )
    return lines


def page(dest, folder, number, report):
    a = report["audit"]
    title = " × ".join(safe(s) for s in report["papers"])
    name = f"专项-{number:04}.md"
    path = "../jobs/" + folder.name + "/"
    headings = [
        f"# {title}",
        "",
        "[专项总览](专项复核.md) · " + f"[常规复核](复核-{number:04}.md) · "
        f"[来源、参数和分母]({path}coverage.json) · [逐项原格]({path}audit.jsonl)",
        "",
        "优先查原始量和刊出图的具体矛盾。拟合、相似、敏感性与模拟均单独标记。不同方法可能指向相同一批原格。"
        "序号从 0 起，正文页码和原表行号从 1 起。",
        "",
    ]
    headings.extend("- " + safe(t) for t in a["notes"] + a["errors"])
    records = []
    states = Counter()
    highlights = []
    for row in _items(folder):
        state = row["state"]
        states[state] += 1
        key = row["kind"]
        rank = (
            list(LABELS).index(state),
            PRIORITY.index(key) if key in PRIORITY else len(PRIORITY),
            row["id"],
        )
        links = " ↔ ".join(dict.fromkeys(_where(s) for s in row["sources"]))
        display = row["id"]
        if key in ("panel", "bar_mapping", "error_mapping", "influence"):
            from audit_tables import evidence

            url = evidence(dest, row, name)
            display = f"[{row['id']}]({url})"
            highlights.extend(
                [
                    "",
                    f"### {row['id']}　{safe(row['title'])}",
                    "",
                    f"[逐点值、原格和误差]({url})",
                    "",
                    *_panel(row),
                ]
            )
        text = f"|{display}|{LABELS[state]}|{label(key)}|{safe(row['title'])}|{links}|"
        records.append((rank, text))
    issues = []
    totals = Counter()
    seen = Counter()
    for t in a["tasks"]:
        namekey = t["kind"], t["unit"]
        totals[namekey] += t["total"]
        seen[namekey] += t["done"]
        if t["done"] < t["total"] or t["reason"]:
            why = t["reason"] or "预算或范围未覆盖，按原格分区补查"
            issues.append(
                f"|{safe(label(t['kind']))}|{_scope(t['scope'])}|{t['done']}/{t['total']} {t['unit']}|{safe(why)}|"
            )
    lines = headings + [
        "",
        "## 核查范围",
        "",
        "下表列出每类方法实际处理的单位。向量或区域进入初筛后，各模型仍有适用条件，实际试算次数见下方。"
        "矩阵与换轴按索引提名，PDF 解析页数不表示全部面板已配对。",
        "",
        "|检查|已处理/范围|单位|",
        "|---|---:|---|",
    ]
    for k, n in sorted(totals.items()):
        lines.append(f"|{safe(label(k[0]))}|{seen[k]}/{n}|{k[1]}|")
    attempted = Counter()
    for t in a["tasks"]:
        attempted.update(t.get("trials", {}))
    if attempted:
        lines.extend(
            ["", "分支调用次数　" + "，".join(f"{label(k)} {v}" for k, v in sorted(attempted.items())) + "。"]
        )
    if highlights:
        lines.extend(["", "## 图与表的对应", *highlights])
    lines.extend(
        [
            "",
            "## 逐项结果",
            "",
            "从本轮目录用 review.py 按 AUD 编号查看原数和例外。复算时用 audit_review.py 加 --replay。",
        ]
    )
    if records:
        lines.extend(
            [
                "",
                "|编号|性质|类别|结果|来源|",
                "|---|---|---|---|---|",
                *(text for _, text in sorted(records)),
            ]
        )
    else:
        lines.append("本次没有生成专项条目，请核缺件和适用条件。")
    if issues:
        lines.extend(
            ["", "## 缺口与补查", "", "|项目|所在位置|已处理/范围|原因|", "|---|---|---:|---|", *issues]
        )
    (dest / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return states


def overview(dest, results):
    lines = [
        "# 图表与数值专项",
        "",
        "[核查总览](核查总览.md)",
        "",
        "每篇和每对分别计量。条数包括相符、复读和模拟背景，不能合计为独立发现。"
        "自动搜索覆盖有限，未映射的图形须回到图注和原表登记。",
        "",
        "|任务|待复算|核口径|待补查|相符|敏感性|定参复读|模拟|弱提示|范围缺口|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, row in enumerate(results, 1):
        folder = dest.parent / "jobs" / row["folder"]
        report = json.loads((folder / "coverage.json").read_text(encoding="utf-8"))
        counts = page(dest, folder, i, report)
        title = " × ".join(safe(p) for p in row["papers"])
        total = "|".join(
            str(counts[k])
            for k in (
                "candidate",
                "review",
                "unresolved",
                "compatible",
                "influence",
                "recheck",
                "simulation",
                "weak",
            )
        )
        lines.append(f"|[{title}](专项-{i:04}.md)|{total}|{row['audit_gaps']}|")
    (dest / "专项复核.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _lookup(run, uid):
    if not re.fullmatch(r"AUD-[0-9a-f]{18}", uid):
        raise ValueError("编号格式无效")
    index = json.loads((run / "run.json").read_text(encoding="utf-8"))
    for j in index["jobs"]:
        folder = run.parent / "jobs" / j["folder"]
        if not j.get("audit"):
            continue
        done = folder / "done.json"
        seal = done if done.is_file() else folder / "partial.json"
        stamp = json.loads(seal.read_text(encoding="utf-8"))
        inputs = [p for p in index["papers"] if p["id"] in j["papers"]]
        key = fingerprint([inputs, index["options"], index["engine"]])[:24]
        if key != stamp["key"] or any(
            sha(folder / k) != stamp["files"][k] for k in ("coverage.json", "audit.jsonl")
        ):
            raise ValueError("专项底稿或清单已变化，须从原件重跑")
        for row in _items(folder):
            if row["id"] == uid:
                if fingerprint({k: v for k, v in row.items() if k != "id"})[:18] != uid[4:]:
                    raise ValueError("复核记录内容与编号不符")
                return row, index, inputs, not done.is_file()
    raise ValueError("本轮没有这个专项编号")


def detail(run, uid):
    row, _, _, partial = _lookup(run, uid)
    return dict(row, partial_job=partial)


def replay(run, uid):
    """从同一任务原件重新运行，比较完整数据、参数和输出，旧产物始终只读。"""
    import batch

    row, index, inputs, partial = _lookup(run, uid)
    env = engine()
    if index["engine"] != env:
        raise ValueError("代码版本或环境已变化，先按原清单 --fresh 重跑")
    opt = index["options"]
    files = [
        f
        for p in inputs
        for f in p["files"] + p.get("figures", []) + ([p["summary"]] if "summary" in p else [])
    ]
    files.extend(opt["rng_references"])

    def check_sources():
        for f in files:
            if "error" not in f and sha(f["path"]) != f["sha256"]:
                raise ValueError("原件已变化，请先核版本")

    check_sources()
    materials = {p["id"]: batch.load_paper(p, opt) for p in inputs}
    with tempfile.TemporaryDirectory(prefix="numeric-audit-") as d:
        folder, report = batch._job(Path(d), "replay", inputs, opt, materials)
        target = next((t for t in _items(folder) if t["id"] == uid), None)
        if not target or dump(target) != dump(row):
            raise ValueError("该条未重现，须查输入版本、运行错误及数值环境")
    check_sources()
    if engine() != env:
        raise ValueError("复读期间程序发生变化")
    return dict(
        id=uid,
        reproduced=True,
        old_partial=partial,
        new_partial=report["retry"],
        gaps=len(report["gaps"]),
        errors=report["audit"]["errors"],
        note="同环境从原件复跑同一方法，非独立模型或留出检验。",
    )


def tabular(row):
    """逐项导出路径和原值，不把嵌套例外截断成首行。"""

    def tree(value, key):
        if isinstance(value, dict):
            for k, v in value.items():
                yield from tree(v, key + "." + str(k))
        elif isinstance(value, list):
            for i, v in enumerate(value):
                yield from tree(v, f"{key}[{i}]")
        else:
            yield [key, value]

    yield from tree(row["sources"], "sources")
    yield from tree(row["data"], "data")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("id")
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    result = (replay if a.replay else detail)(a.run.resolve(), a.id)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
