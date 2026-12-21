"""提取本轮获准区域的原序数列，保持精确地址、空格和公式边界。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from openpyxl.formula.tokenizer import Tokenizer
from openpyxl.utils import get_column_letter

from rng_patterns import MINIMUM, decimal_steps


@dataclass
class Signal:
    meta: dict
    y: np.ndarray
    row: int = 0
    col: int = 0
    precision: float = 0.0
    other: np.ndarray | None = None
    # 图中点的源序号在分色、分簇或重排时保持不变。
    indices: list | None = None

    def address(self, k):
        if self.indices is not None:
            return f"{self.meta['axis']}{self.indices[k] + 1}"
        down = self.meta["axis"] == "col"
        return get_column_letter(self.col + (0 if down else k)) + str(self.row + (k if down else 0))

    def info(self):
        return dict(self.meta, vector=[self.address(0), self.address(len(self.y) - 1)], size=len(self.y))


def runs(mask):
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(boundaries[::2].tolist(), boundaries[1::2].tolist())


def functions(formula):
    if not formula or not isinstance(formula, str):
        return []
    # 只认函数 token，不会把单元格文本、命名范围或字符串中的 RAND 认作调用。
    names = set()
    for t in Tokenizer(formula).items:
        if t.type == "FUNC" and t.subtype == "OPEN":
            name = t.value[:-1].strip().upper().split(".")[-1].lstrip("@")
            if name in ("RAND", "RANDBETWEEN", "RANDARRAY"):
                names.add(name)
    return sorted(names)


def _notes(area, report):
    source = area.source
    cols = set(area.columns)
    if source["path"].lower().endswith(".xls"):
        report["formula_status"] = "XLS 仅缓存，公式不可见"
    elif source["path"].lower().endswith((".xlsx", ".xlsm")):
        report["formula_status"] = "读取存档公式，未执行"
    else:
        report["formula_status"] = "文本表不含可核工作簿公式"
    for (r, c), formula in sorted(area.formulas.items()):
        if not (area.first <= r + 1 < area.first + len(area.values)) or c + 1 not in cols:
            continue
        coord = get_column_letter(c + 1) + str(r + 1)
        try:
            names = functions(formula)
        except Exception as e:
            report["gaps"].append(f"{coord} 公式分词失败 {type(e).__name__}")
            continue
        if names:
            report["formulas"].append(
                dict(cell=coord, functions=names, formula=formula, cached=area.raw[r][c] is not None)
            )
    # 仅对能够复核实际单位及阈值来源的规则检查越界、步长与变量关系。
    checks = source["spec"].get("constraints", [])
    labels = {get_column_letter(k): i for i, k in enumerate(area.columns)}
    for spec in checks:
        names = [spec["column"]] + ([spec["other"]] if "other" in spec else [])
        if not all(k in labels for k in names):
            report["gaps"].append(f"约束列不属于已选读数 {names}")
            continue
        c = labels[names[0]]
        y = area.values[:, c]
        valid = np.isfinite(y)
        bad = np.zeros(len(y), dtype=bool)
        eps = spec.get("tol", 1e-10)
        if "min" in spec:
            bad |= y < spec["min"] - eps
        if "max" in spec:
            bad |= y > spec["max"] + eps
        if "step" in spec:
            d = (y - spec.get("base", 0)) / spec["step"]
            bad |= abs(d - np.rint(d)) * spec["step"] > eps
        if "other" in spec:
            x = area.values[:, labels[names[1]]]
            valid &= np.isfinite(x)
            diff = y - (spec.get("slope", 1) * x + spec.get("intercept", 0))
            if "at_least" in spec:
                bad |= diff < spec["at_least"] - eps
            if "at_most" in spec:
                bad |= diff > spec["at_most"] + eps
        fail = np.flatnonzero(valid & bad)
        report["constraints"].append(
            dict(
                rule=spec,
                valid=int(valid.sum()),
                failed=len(fail),
                cells=[area.cell(int(r), c) for r in fail],
            )
        )


def _structure(area, report, budget):
    # 同表列之间的标准化波动、均值和方差仅供分流，不能单独判为随机生成。
    x = area.values
    if x.shape[0] < 12:
        return
    possible = x.shape[1] * (x.shape[1] - 1) // 2
    bound = min(budget, max(64, 50_000_000 // len(x)))
    report["profile_pairs"] = [min(possible, bound), possible]
    if possible > bound:
        report["gaps"].append(f"标准化波动检查仅比较前 {bound}/{possible} 对列，按组分区补查")
    for n, (i, j) in enumerate(combinations(range(x.shape[1]), 2)):
        if n >= bound:
            break
        a, b = x[:, i], x[:, j]
        ids = np.flatnonzero(np.isfinite(a) & np.isfinite(b))
        if len(ids) < 12:
            continue
        a, b = a[ids], b[ids]
        s, t = float(a.std(ddof=1)), float(b.std(ddof=1))
        if not s or not t:
            continue
        u, v = (a - a.mean()) / s, (b - b.mean()) / t
        corr = float((u @ v) / (len(u) - 1))
        if abs(corr) >= 0.985 or abs(s - t) < max(s, t) * 1e-8:
            report["structure"].append(
                dict(
                    columns=[get_column_letter(area.columns[c]) for c in (i, j)],
                    n=len(a),
                    r=corr,
                    sd=[s, t],
                    means=[float(a.mean()), float(b.mean())],
                    rms_z=float(np.mean((u - np.sign(corr) * v) ** 2) ** 0.5),
                )
            )


def table_signals(area, axes, report, budget=12000):
    _notes(area, report)
    _structure(area, report, budget)
    src = {k: area.source[k] for k in ("path", "sha256", "paper", "sheet", "range")}
    spec = area.source["spec"]
    src.update(source="table", use=spec.get("use", "unknown"), note=spec.get("note", ""))
    for axis in axes:
        vectors = area.values.T if axis == "col" else area.values
        # 整列键被去掉后，行序列仍以原表的实际间隔为准。
        chunks = [(0, vectors.shape[1])]
        if axis == "row":
            edges = [0, *list(np.flatnonzero(np.diff(area.columns) > 1) + 1), len(area.columns)]
            chunks = list(zip(edges, edges[1:]))
        info = report["axes"][axis] = dict(
            vectors=len(vectors),
            finite=int(np.isfinite(vectors).sum()),
            eligible=0,
            values=0,
            short=0,
            low_variation=0,
        )
        for j, v in enumerate(vectors):
            if len(v) < MINIMUM:
                info["short"] += int(np.isfinite(v).sum())
                continue
            for lo, hi in chunks:
                for l, r in runs(np.isfinite(v[lo:hi])):
                    begin = int(l + lo)
                    y = v[begin : r + lo]
                    if len(y) < MINIMUM:
                        info["short"] += len(y)
                        continue
                    if len(np.unique(y)) < 5 or np.allclose(np.diff(y), np.diff(y)[0], atol=0, rtol=1e-11):
                        info["low_variation"] += len(y)
                        continue
                    info["eligible"] += 1
                    info["values"] += len(y)
                    row, c = (begin, j) if axis == "col" else (j, begin)
                    seq = Signal(dict(src, axis=axis), y, row + area.first, area.columns[c])
                    if len(y) >= 24:
                        d = decimal_steps(y)
                        # 局部低精度区独立登记，不以 Excel 显示格式作为证据。
                        least = int(np.quantile(d, 0.9, method="higher"))
                        occupied = []
                        for p in range(min(6, least)):
                            for start, end in runs(d <= p):
                                if end - start >= 12 and not any(
                                    a <= start and b >= end for a, b in occupied
                                ):
                                    report["changes"].append(
                                        dict(
                                            first=seq.address(start),
                                            last=seq.address(end - 1),
                                            n=end - start,
                                            digits=p,
                                            other_digits=least,
                                        )
                                    )
                                    occupied.append((start, end))
                    yield seq


def area_report(area):
    return dict(source=area.source, axes={}, formulas=[], changes=[], constraints=[], structure=[], gaps=[])


def validate_constraint(obj):
    if not isinstance(obj, dict) or set(obj) - set(
        "column min max step base other slope intercept at_least at_most tol reason".split()
    ):
        raise ValueError("未知测量约束字段")
    if not obj.get("reason") or not isinstance(obj["reason"], str):
        raise ValueError("测量约束须给出单位和依据 reason")
    if not any(k in obj for k in ("min", "max", "step", "other")):
        raise ValueError("空测量约束")
    for k in ("column", "other"):
        if k == "column" or k in obj:
            if not re.fullmatch("[A-Z]{1,3}", str(obj.get(k, ""))):
                raise ValueError(f"约束列无效 {k}")
    if ("other" in obj) != bool({"at_least", "at_most"}.intersection(obj)):
        raise ValueError("跨列约束应提供 other 和差值上下界")
    if ("base" in obj and "step" not in obj) or (
        {"slope", "intercept"}.intersection(obj) and "other" not in obj
    ):
        raise ValueError("base 须配合 step，slope / intercept 须配合 other")
    for k in set(obj) - {"column", "other", "reason"}:
        if type(obj[k]) not in (int, float) or not np.isfinite(obj[k]):
            raise ValueError(f"约束无效 {k}")
    if obj.get("tol", 0) < 0 or obj.get("step", 1) <= 0:
        raise ValueError("测量步长和容差无效")
    for low, high in (("min", "max"), ("at_least", "at_most")):
        if low in obj and high in obj and obj[low] > obj[high]:
            raise ValueError("测量上限小于下限")
