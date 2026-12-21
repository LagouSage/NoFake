"""逐点复核表。显示值取有限位，完整读数与参数按编号保存在专项原记录。"""

from __future__ import annotations

from pathlib import Path

from review import safe


def fmt(x):
    if x is None:
        return "缺"
    if isinstance(x, list):
        return "、".join(fmt(v) for v in x)
    if isinstance(x, float):
        return f"{x:.10g}"
    return safe(x)


def row(*items):
    return "|" + "|".join(fmt(v) for v in items) + "|"


def head(*items):
    return ["", row(*items), "|" + "---|" * len(items)]


def _grouped(data):
    plot = data["plot"]
    out = [
        f"原文件第 {data['page']} 页。按色块和组名确定原配对，指标按表头对应。{safe(data['note'])}",
        f"按刻度坐标 {fmt(plot['ticks'])} 换算。每根柱的读图窗为 ±{fmt(plot['uncertainty'])}。"
        f"同名兼容原表有 {data['possible_tables']} 张。",
    ]
    if data["inferred_label"] is not None:
        i = data["inferred_label"]
        out.append(
            f"图例 {safe(plot['labels'][i])} 的原配对 {safe(data['labels'][i])} 由剩余项推定，请核原文定义。"
        )
    out += head(
        "图例与颜色",
        "指标",
        "PDF 路径及子序号",
        "顶点 y",
        "图读值",
        "原配对",
        "表值",
        "图减原配对",
        "重配",
        "对应值",
        "图减重配",
    )
    for i, (name, series) in enumerate(zip(plot["labels"], plot["values"])):
        k = data["stats"]["order"][i]
        for j, observed in enumerate(series):
            path = plot["paths"][j * len(plot["labels"]) + i]
            out.append(
                row(
                    name + " " + plot["colors"][i],
                    plot["headers"][j],
                    path[-2:],
                    path[1],
                    observed,
                    data["coordinates"][i][j],
                    data["source"][i][j],
                    data["stated_difference"][i][j],
                    data["coordinates"][k][j],
                    data["source"][k][j],
                    data["reassigned_difference"][i][j],
                )
            )
    if data["direction"]:
        d = data["direction"]
        out += ["", "## 组间差值", "", f"第二组减第一组。顺序为 {fmt(plot['labels'])}。"]
        out += head("指标", "表中原标签差", "图例差", "超出读图误差且反向")
        for j, name in enumerate(plot["headers"]):
            out.append(
                row(
                    name,
                    d["source_second_minus_first"][j],
                    d["figure_second_minus_first"][j],
                    "是" if j in d["reversed"] else "",
                )
            )
    return out


def _summaries(d):
    out = [
        d["note"],
        f"均值原组数 {d['anchors']}，搜索半步加绝对容差 {fmt(d['source_half_step'])}，"
        f"逐行关系可完整复现的处理共 {d['complete_models']} 种，缺失格为 {fmt(d['missing']) or '无'}。",
    ]
    out += head("计算", "原始行差", "符合", "观测非空", "可比较", "最大绝对差")
    for f in d["fits"]:
        out.append(row(f["method"], f["offset"], f["hits"], f["observed"], f["valid"], f["max_error"]))
    out += head(
        "原组",
        "原始数",
        "均值格",
        "汇总均值",
        "均值差",
        "误差格",
        "刊出源表值",
        "同排复算",
        "同排差",
        "重配来源",
        "重配复算",
        "重配差",
    )
    for v in d["cells"][:1000]:
        out.append(
            row(
                v["raw"],
                v["values"],
                v["mean_cell"],
                v["mean"],
                v["mean_diff"],
                v["error_cell"],
                v["reported"],
                v["same_row"],
                v["same_diff"],
                v["mapped"],
                v["alternate"],
                v["difference"],
            )
        )
    if len(d["cells"]) > 1000:
        out += ["", f"此处展示前 1000/{len(d['cells'])} 组，余项按编号查看。"]
    return out


def _registered(d):
    out = [f"**正文或图注**　{safe(d['claim'])}", "", f"**单位**　{safe(d['unit'])}。{safe(d['note'])}"]
    mapping = d["mapping"]
    if mapping:
        names = [s["label"] for s in d["series"]]
        if mapping["complete"]:
            out.extend(
                [
                    "",
                    "组别按同一套观测位置一一配对。"
                    + ("完整配对有多解。" if mapping["ambiguous"] else "在所列组内完整配对唯一。"),
                ]
            )
        else:
            out.extend(["", "不存在各组全部相符的一一配对。下表保留每一种组间对比。"])
        out += head("发表组", "原表组", "原标签", "符合", "观测非空", "最大绝对差", "完整配对采用")
        for i, group in enumerate(mapping["scores"]):
            for j, score in enumerate(group):
                out.append(
                    row(
                        names[i],
                        names[j],
                        "是" if i == j else "",
                        score["hits"],
                        score["observed"],
                        score["max_error"],
                        "是" if mapping["complete"] and mapping["order"][i] == j else "",
                    )
                )
        if mapping["directions"].get("reversed"):
            out.extend(
                [
                    "",
                    "两组比较方向相反且超过读图误差的位置（从 1 起） "
                    + fmt([i + 1 for i in mapping["directions"]["reversed"]])
                    + "。",
                ]
            )
    for index, s in enumerate(d["series"]):
        out += ["", f"## {safe(s['label'])}　{safe(s['stat'])}", ""]
        obs = s["observed"]
        if "plot" in obs["source"]:
            spec = obs["source"]["plot"]
            out.append(
                f"图框 {fmt(spec['bbox'])}，纵轴标定 {fmt(spec['y'])}，颜色或路径 "
                f"{fmt(spec.get('color', spec.get('path')))}，定位误差 ±{fmt(spec['error'])} {safe(obs['source']['unit'])}。"
            )
        if s.get("sample_size"):
            n = s["sample_size"]
            out.append(f"登记 n={n['declared']}，按原表每组 {n['units']} 列或行。{safe(n['note'])}")
        if s.get("subsets"):
            sub = s["subsets"]
            out.append(
                f"固定组合比较 {sub['tested']}/{sub['total']}，其中 {sub.get('complete', 0)} 组符合全部观测。"
            )
        if s.get("integer_denominator"):
            lo, hi = s["integer_denominator"]
            out.append(f"共同正整数分母可行范围 [{lo}, {hi}]。")
        if "integral" in s:
            a = s["integral"]
            out += [f"原时间点 {fmt(a['times'])}。梯形权重 {fmt(a['weights'])}。{safe(a['assumption'])}"]
            out += head(
                "表头",
                "源表范围",
                "各孔积分",
                "全组均值",
                "最高格",
                "最大值",
                "面积上界",
                "图示",
                "读图及舍入误差",
                "越界",
            )
            for i, r in enumerate(a["points"][:1000]):
                out.append(
                    row(
                        r.get("group_label", ""),
                        r["range"],
                        r["well_areas"],
                        r["mean"],
                        r["maximum_cell"],
                        r["maximum"],
                        r["upper"],
                        r["observed"],
                        r["error"],
                        "是" if i in s["bound_violations"] else "",
                    )
                )
        if "curve" in s:
            curve = s["curve"]
            out.extend([curve["formula"], curve["note"]])
            out += head("留出原格，all 表示全点", "模型参数", "符合", "观测非空", "最大绝对差", "失败原因")
            for v in curve["variants"]:
                out.append(
                    row(
                        v["omitted"],
                        v.get("parameters"),
                        v.get("hits"),
                        v.get("observed"),
                        v.get("max_error"),
                        v.get("error", ""),
                    )
                )
        else:
            out += head("方法", "符合", "观测非空", "可比较", "最大绝对差", "均方根差")
            for k, v in s["scores"].items():
                out.append(row(k, v["hits"], v["observed"], v["valid"], v["max_error"], v["rms"]))
        remap = mapping and mapping["complete"] and mapping["order"][index] != index
        if remap:
            alt = d["series"][mapping["order"][index]]
            best = alt["declared"]
            errors = [v - w if v is not None and w is not None else None for v, w in zip(obs["values"], best)]
            label = "整组重配 " + safe(alt["label"])
        else:
            best, errors = s["best_values"], s["best_residual"]
            label = safe(s["best"])
        out += ["", f"按固定位置比较，重配列显示 {label}。正差表示观测值较高。"]
        out += head(
            "顺序",
            "原格或横轴",
            "观测位置",
            "观测值",
            "误差限",
            "原法或全组",
            "差值",
            "最接近",
            "差值",
            "各固定组合最小差绝对值",
        )
        n = len(obs["values"])
        coords = s.get("coordinates", obs["x"])
        mins = s.get("subsets", {}).get("minimum_error")
        for i in range(min(n, 1000)):
            pos = obs["positions"][i]
            out.append(
                row(
                    i + 1,
                    coords[i] if coords is not None else "",
                    pos[:2] if isinstance(pos, list) else pos,
                    obs["values"][i],
                    s["allowed"][i],
                    s["declared"][i],
                    s["declared_residual"][i],
                    best[i],
                    errors[i],
                    mins[i] if mins is not None else "",
                )
            )
        if n > 1000:
            out += ["", f"此处展示前 1000/{n} 个位置，余项按编号查看。"]
    return out


def _influence(d):
    base = d["base"]
    out = [
        f"依据　{safe(d['reason'])}。单位　{safe(d['unit'])}。双侧 {safe(d['test'])} t 检验。",
        "",
        f"全组 n = {fmt(base['n'])}，左减右 {fmt(base['effect'])}，95% CI [{fmt(base['ci95'])}]，"
        f"P = {fmt(base['p'])}，登记阈值 {fmt(d['alpha'])}。",
        "",
        d["note"],
        "",
        "下表优先排出跨阈值及方向改变的复算。原件版本按前述顺序列出，同一行的联合替换与单项分开。",
    ]
    actions = dict(
        leave_pair_out="留出一对",
        leave_one_out="留出一项",
        observed_alternative="替代版本",
        all_differences="合并替换",
    )
    out += head(
        "复算", "涉及组", "原格与对应格", "原值", "替代值", "左减右", "95% CI", "P", "跨阈值", "方向变化"
    )
    for r in sorted(d["rows"], key=lambda v: (not v["threshold_crossed"], not v["direction_changed"])):
        t = r["estimate"] or {}
        out.append(
            row(
                actions[r["action"]],
                r["side"],
                r["cells"],
                r["original"],
                r["replacement"],
                t.get("effect"),
                t.get("ci95"),
                t.get("p"),
                "是" if r["threshold_crossed"] else "",
                "是" if r["direction_changed"] else "",
            )
        )
    return out


def evidence(dest, item, parent):
    directory = dest / "图表逐点"
    directory.mkdir(exist_ok=True)
    uid = item["id"]
    name = uid + ".md"
    lines = [
        f"# {safe(item['title'])}",
        "",
        f"[返回本任务](../{parent}) · [专项总览](../专项复核.md)",
        "",
        f"编号 {uid}。展示值保留至多 10 位有效数字。图件路径和子序号从 0 起。差值均为观测减复算。",
        "",
    ]
    for src in item["sources"]:
        if "path" in src:
            lines.append(
                f"- {safe(Path(src['path']).name)}　{safe(src.get('sheet', ''))} {safe(src.get('range', ''))}"
                f"　SHA-256  {src['sha256']}"
            )
        elif "transcribed" in src:
            lines.append("- 转录位置　" + safe(src["transcribed"]))
    lines.append("")
    method = {
        "panel": _registered,
        "error_mapping": _summaries,
        "bar_mapping": _grouped,
        "influence": _influence,
    }[item["kind"]]
    lines.extend(method(item["data"]))
    (directory / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "图表逐点/" + name
