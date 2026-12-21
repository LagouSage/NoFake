"""按工作表原坐标统计选区并集，按任务记录进入连续数值规则的实值。"""

from collections import defaultdict
from pathlib import Path

import numpy as np
from openpyxl.utils import column_index_from_string, get_column_letter, range_boundaries


def _examples(mask):
    # 仅截取展示坐标，计数使用完整掩码。
    return [
        get_column_letter(int(c) + 1) + str(int(r) + 1)
        for r, c in zip(*np.unravel_index(np.flatnonzero(mask)[:12], mask.shape))
    ]


def selection(table, areas, paper, path, used):
    finite = np.isfinite(table.values)
    measured = np.zeros_like(finite)
    keys = np.zeros_like(finite)
    explained = np.zeros_like(finite)
    for a in areas:
        rows = slice(a.first - 1, a.first - 1 + len(a.values))
        measured[rows, np.asarray(a.columns) - 1] = True
        code = a.source["spec"].get("key")
        if code:
            keys[rows, column_index_from_string(code) - 1] = True
    # 键可以在选区外。同格在别的区作测量时单独标出冲突。
    out = finite & ~measured & ~keys
    reasons = []
    for i, spec in enumerate(paper.get("audit", {}).get("exclusions", [])):
        if spec.get("sheet") != table.name or spec.get("file") not in (str(path), path.name):
            continue
        if i in used or set(spec) != {"file", "sheet", "range", "reason"} or not str(spec["reason"]).strip():
            raise ValueError("排除说明重复或不完整，请给出唯一文件、表、范围与原因")
        l, t, r, b = range_boundaries(spec["range"])
        if not (1 <= t <= b <= len(finite) and 1 <= l <= r <= finite.shape[1]):
            raise ValueError("排除说明范围越界")
        sub = np.s_[t - 1 : b, l - 1 : r]
        if measured[sub].any() or keys[sub].any() or explained[sub].any():
            raise ValueError("排除范围与选区、样本键或其他排除项重叠")
        explained[sub] = True
        reasons.append(dict(spec, numeric=int(out[sub].sum())))
        used.add(i)
    remaining = out & ~explained
    return dict(
        read=int(finite.sum()),
        selected=int((finite & measured).sum()),
        key_only=int((finite & keys & ~measured).sum()),
        key_conflict=int((keys & measured).sum()),
        explained=int((out & explained).sum()),
        reasons=reasons,
        unselected=int(remaining.sum()),
        examples=_examples(remaining),
    )


class Tracker:
    """每个单篇或跨篇任务独立计量。任一次比较覆盖该格即登记，不能外推到全部对齐。"""

    def __init__(self, areas):
        self.items = list(areas)
        self.masks = {id(a): np.zeros(a.values.shape, dtype=np.uint8) for a in self.items}

    def touch(self, area, axis, vector, positions, valid):
        mask = self.masks[id(area)]
        if axis == "col":
            mask[positions[valid], vector] |= 1
        else:
            mask[vector, positions[valid]] |= 2

    def results(self):
        groups = defaultdict(list)
        for a in self.items:
            groups[tuple(a.source[k] for k in ("paper", "path", "sheet"))].append(a)
        for (paper, path, sheet), parts in groups.items():
            # 同一原表中多块可以相交，按原格去重计量。
            mask = np.zeros((len(parts[0].raw), len(parts[0].raw[0])), dtype=np.uint8)
            for a in parts:
                sub = np.s_[a.first - 1 : a.first - 1 + len(a.values), np.asarray(a.columns) - 1]
                mask[sub] |= self.masks[id(a)] | (np.isfinite(a.values).astype(np.uint8) << 2)
            missed = mask == 4
            yield dict(
                paper=paper,
                path=path,
                sheet=sheet,
                selected=int((mask >= 4).sum()),
                col=int(((mask & 1) != 0).sum()),
                row=int(((mask & 2) != 0).sum()),
                searched=int(((mask & 3) != 0).sum()),
                untested=int(missed.sum()),
                examples=_examples(missed),
            )


def review_lines(report, safe):
    actual = report.get("actual")
    if actual is None:
        return []
    lines = [
        "",
        "## 常规连续数值检索的实际范围",
        "",
        "选区和实查按原格去重。实查指至少一次达到实值数及取值种类门槛并进入连续数值规则。"
        "共同零、非数值、样本键和低基数另计。某格已查不能代表所有错位、所有对手均已排查。"
        "跨篇任务按两端分别计量，记录块、专项及随机数各自计量。下方理论位移按重叠长度达标计算，"
        "不扣共同零和缺失，不含自比、按键、排序。尝试位移仍需经实值和种类过滤。",
        "",
        "|论文与原表|选中数字|纵向|横向|实查并集|未入连续检索|未入示例|",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in actual:
        name = safe(f"{r['paper']} / {Path(r['path']).name} / {r['sheet']}")
        lines.append(
            f"|{name}|{r['selected']}|{r['col']}|{r['row']}|{r['searched']}|{r['untested']}|"
            + " ".join(r["examples"])
            + "|"
        )
    for t in report.get("inventory", {}).get("tables", []):
        f = t.get("selection")
        if f:
            lines.append(
                f"- {safe(Path(t['path']).name)} / {safe(t['sheet'])}　实读 {f['read']}，"
                f"选中 {f['selected']}，仅作键 {f['key_only']}，有说明的区外数字 {f['explained']}，"
                f"未选待核 {f['unselected']}。{' '.join(f['examples'])}"
            )
    if report.get("after_recovery"):
        lines.extend(
            [
                "",
                "### 追加未分配的向量后",
                "",
                "下表保留首次实查数和追加后的原格并集。重复进入的原格只计一次。",
                "",
                "|论文与原表|首次实查|追加后并集|仍未入连续规则|示例|",
                "|---|---:|---:|---:|---|",
            ]
        )
        for before, after in zip(actual, report["after_recovery"]):
            name = safe(f"{after['paper']} / {Path(after['path']).name} / {after['sheet']}")
            lines.append(
                f"|{name}|{before['searched']}|{after['searched']}|{after['untested']}|"
                + " ".join(after["examples"])
                + "|"
            )
    return lines
