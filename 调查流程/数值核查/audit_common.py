"""专项共用的坐标、预算和逐项复核记录。所有定位均限本轮清单。"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from openpyxl.utils import range_boundaries

from inputs import Area, dump, fingerprint


def clean(value):
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def number(v, name, *, minimum=None):
    if type(v) not in (int, float) or not math.isfinite(v) or (minimum is not None and v < minimum):
        raise ValueError(f"{name} 超出有效数值范围")
    return float(v)


def integer(v, name, low=1, high=1000000):
    if type(v) is not int or not low <= v <= high:
        raise ValueError(f"{name} 应为 {low} 到 {high} 的整数")
    return v


def fields(obj, allowed, required=""):
    if not isinstance(obj, dict):
        raise ValueError("专项配置须为对象")
    extra = set(obj) - set(allowed.split())
    missing = set(required.split()) - set(obj)
    if extra or missing:
        raise ValueError(f"无法识别字段 {sorted(extra)}，缺 {sorted(missing)}")


def filename_match(ref, path):
    return ref is None or ref in (path, Path(path).name)


def piece(a, top, bottom, start, end):
    """切片保留原地址。行列下标从零开始，终点不含。"""
    if not (0 <= top < bottom <= len(a.values) and 0 <= start < end <= len(a.columns)):
        raise ValueError("切片超出选区")
    region = a.cell(top, start) + ":" + a.cell(bottom - 1, end - 1)
    return Area(
        dict(a.source, range=region),
        a.values[top:bottom, start:end],
        a.raw,
        a.formulas,
        a.first + top,
        a.columns[start:end],
        {s: v - start for s, v in a.fields.items() if start <= v < end},
        {k: i - top for k, i in a.keys.items() if top <= i < bottom},
        a.key_space,
    )


def resolve(areas, ref):
    """对清单选区内的原格做唯一定位，不允许通过位置引用偷偷读入留出组。"""
    fields(ref, "file sheet range paper", "sheet range")
    if not re.fullmatch(r"[A-Za-z]{1,3}[1-9]\d*:[A-Za-z]{1,3}[1-9]\d*", ref["range"]):
        raise ValueError("需要 A1:B4 形式的完整矩形")
    l, t, r, b = range_boundaries(ref["range"])
    possible = {}
    for a in areas:
        src = a.source
        if (
            ref.get("paper", src["paper"]) != src["paper"]
            or ref["sheet"] != src["sheet"]
            or not filename_match(ref.get("file"), src["path"])
        ):
            continue
        if not (a.first <= t <= b < a.first + len(a.values) and l <= r and l in a.columns and r in a.columns):
            continue
        start, end = a.columns.index(l), a.columns.index(r) + 1
        if end - start != r - l + 1:
            continue
        value = piece(a, t - a.first, b - a.first + 1, start, end)
        possible[src["paper"], src["path"], a.source["range"]] = value
    if len(possible) != 1:
        raise ValueError(f"{ref} 匹配 {len(possible)} 个选区，核文件、范围、键及版本")
    return next(iter(possible.values()))


def loc(a):
    return {k: a.source[k] for k in ("paper", "path", "sha256", "sheet", "range")}


def separate(a, b):
    if a.source["sha256"] != b.source["sha256"]:
        return True
    if (a.source["paper"], a.source["path"]) != (b.source["paper"], b.source["path"]):
        return False
    if a.source["sheet"] != b.source["sheet"]:
        return True
    return max(a.first, b.first) >= min(a.first + len(a.values), b.first + len(b.values)) or set(
        a.columns
    ).isdisjoint(b.columns)


def vector(a, axis="col", k=0):
    """取原格数值和对应坐标。"""
    if axis == "col":
        return a.values[:, k], [a.cell(j, k) for j in range(len(a.values))]
    return a.values[k], [a.cell(k, j) for j in range(len(a.columns))]


def line(a):
    if min(a.values.shape) != 1:
        raise ValueError("该项须为单列或单行")
    return vector(a, "row" if len(a.values) == 1 else "col")


def limited_pairs(n, m, same, limit):
    """在上限内依次覆盖近邻和分散的位置，返回索引及理论对数。"""
    from itertools import islice

    from screen import _pairs

    total = n * (n - 1) // 2 if same else n * m
    if not total or limit < 1:
        return [], total
    pairs = list(islice(_pairs(range(n), range(m), same), total if total <= limit else (limit + 1) // 2))
    if len(pairs) < min(total, limit):
        # 散列位置按每一对区域独立生成，顺序和补件不影响另一项的结果。
        rng = np.random.default_rng(20261221 + n + m)
        seen = set(pairs)
        for i, j in zip(rng.integers(0, n, 4 * limit), rng.integers(0, m, 4 * limit)):
            if same and i == j:
                continue
            p = (int(i), int(j))
            if same and i > j:
                p = p[::-1]
            if p not in seen:
                seen.add(p)
                pairs.append(p)
            if len(pairs) == limit:
                break
    return pairs, total


class AuditWriteError(OSError):
    """输出失败时必须中止，不能发布残缺的逐条证据。"""


class Audit:
    """每任务单独限量。算法失败、预算不足、缺材料和真实执行分别记录。"""

    def __init__(self, opt, fp):
        self.opt = opt
        self.fp = fp
        self.deep = opt["audit_mode"] == "deep"
        self.scale = 8 if self.deep else 1
        self.pairs = opt["audit_pairs"] * self.scale
        self.cells = opt["audit_cells"] * self.scale
        self.tasks = []
        self.counts = Counter()
        self.used = Counter()
        self.notes = []
        self.ids = set()
        self.retry = False
        self.errors = []
        self.omitted = Counter()
        self.saved_cells = Counter()
        self.regions = defaultdict(list)

    def log(self, kind, unit, total, done, *, scope="", reason="", **data):
        if not 0 <= done <= total:
            raise ValueError("专项分母不合法")
        item = dict(
            kind=kind, unit=unit, total=int(total), done=int(done), scope=scope, reason=reason, **data
        )
        self.tasks.append(clean(item))
        if done < total or reason:
            self.omitted[kind] += 1

    def problem(self, kind, reason):
        self.log(kind, "项", 1, 0, reason=str(reason))

    def run(self, kind, fn, *args, **kw):
        try:
            return fn(*args, **kw)
        except AuditWriteError:
            raise
        except Exception as exc:
            # 失败落入缺口，不影响其它区域，不复用本轮失败任务。
            self.retry = True
            self.errors.append(f"{kind} {type(exc).__name__} {exc}")
            self.problem(kind, self.errors[-1])
            return None

    def add(self, kind, title, sources, data, *, state="candidate", weight=1, manual=False):
        # 标识符只依赖该条证据。保存全部原格与例外，不以截断的候选冒充整段。
        row = clean(dict(kind=kind, title=title, sources=sources, state=state, data=data))
        key = "AUD-" + fingerprint(row)[:18]
        if key in self.ids:
            return key
        if not manual and (self.counts[kind] >= self.pairs or self.saved_cells[kind] + weight > self.cells):
            self.used[kind + "_unsaved"] += 1
            return None
        try:
            self.fp.write(dump(dict(row, id=key)) + "\n")
        except OSError as exc:
            raise AuditWriteError("专项底稿写入失败") from exc
        self.ids.add(key)
        self.counts[kind] += 1
        self.saved_cells[kind] += weight
        return key

    def finish(self):
        for k, v in self.used.items():
            if k.endswith("_unsaved") and v:
                self.log(k[:-8], "超出输出限额的结果", v, 0, reason="扩大 audit_pairs / audit_cells 后复跑")
        return dict(
            counts=dict(self.counts),
            tasks=self.tasks,
            notes=self.notes,
            errors=self.errors,
            gaps=dict(self.omitted),
            retry=self.retry,
            mode=self.opt["audit_mode"],
        )
