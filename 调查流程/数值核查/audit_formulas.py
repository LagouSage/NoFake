"""同向邻格公式连续性与测量精度。只作静态解释，从不执行作者公式、宏或外链。"""

from __future__ import annotations

import ast
import math
import operator
import re
from collections import Counter
from functools import lru_cache

import numpy as np
from openpyxl.formula.translate import Translator
from openpyxl.utils import get_column_letter, range_boundaries

from audit_common import loc
from rng_sources import _notes, area_report

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_FN = {
    "AVERAGE": np.mean,
    "SUM": np.sum,
    "MIN": np.min,
    "MAX": np.max,
    "STDEV": lambda x: np.std(x, ddof=1),
    "STDEV.S": lambda x: np.std(x, ddof=1),
    "STDEVP": np.std,
    "STDEV.P": np.std,
    "COUNT": len,
}


def formula_value(a, formula):
    """仅识别当前区域内的简单算术和同表矩形汇总。未支持的语法不产生数值。"""
    if not formula or len(formula) > 1024 or not formula.startswith("="):
        return None
    cols = {c: j for j, c in enumerate(a.columns)}

    def read(ref):
        l, t, r, b = range_boundaries(ref.replace("$", ""))
        if not (
            a.first <= t <= b < a.first + len(a.values)
            and l in cols
            and r in cols
            and 0 <= r - l == cols[r] - cols[l]
        ):
            raise ValueError("跨选区")
        v = a.values[t - a.first : b - a.first + 1, cols[l] : cols[r] + 1].ravel()
        if not np.isfinite(v).all():
            raise ValueError("存在非数值或缺失")
        return v

    def aggregate(m):
        name, ref = m.groups()
        return repr(float(_FN[name](read(ref))))

    def calc(node):
        if isinstance(node, ast.Constant) and type(node.value) in (float, int):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.USub, ast.UAdd):
            return calc(node.operand) * (-1 if type(node.op) == ast.USub else 1)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](calc(node.left), calc(node.right))
        raise ValueError("未支持的运算")

    try:
        expr = formula[1:].strip().upper().replace("_XLFN.", "")
        if re.search(r"[^0-9A-Z$.:()+*/\s-]", expr):
            return None
        ref = r"\$?[A-Z]{1,3}\$?[1-9]\d*"
        expr = re.sub(r"([A-Z.]+)\((" + ref + ":" + ref + r")\)", aggregate, expr)
        expr = re.sub(
            r"(?<![0-9A-Z_.])" + ref + r"(?![A-Z0-9_.])", lambda m: repr(float(read(m[0])[0])), expr
        )
        if re.search(r"[^0-9eE.()+*/\s-]", expr) or "//" in expr or "**" in expr:
            return None
        v = calc(ast.parse(expr, mode="eval").body)
        return v if math.isfinite(v) else None
    except (SyntaxError, ValueError, KeyError, TypeError, ArithmeticError, RecursionError):
        return None


def formulas(audit, a):
    """对夹在一致模板中间的常量、公式偏移、错误范围给出左右双侧依据。"""
    src = loc(a)
    shape = a.values.shape
    cols = {c - 1: j for j, c in enumerate(a.columns)}
    forms = {
        (r + 1 - a.first, cols[c]): v
        for (r, c), v in a.formulas.items()
        if a.first <= r + 1 < a.first + shape[0] and c in cols
    }
    if not forms:
        return
    stats = Counter()

    @lru_cache(maxsize=4096)
    def translated(i, j, r, c):
        value = forms.get((i, j))
        if not value or not value.startswith("="):
            return None
        try:
            return Translator(value, origin=a.cell(i, j)).translate_formula(a.cell(r, c))
        except Exception:
            stats["untranslatable"] += 1
            return None

    limit = min(len(forms), audit.cells // 4)
    for pos, (r, c) in enumerate(sorted(forms)):
        if pos >= limit:
            break
        observed = a.values[r, c]
        pred = formula_value(a, forms[r, c])
        if pred is None:
            stats["not_evaluated"] += 1
        else:
            stats["calculated"] += 1
            if np.isfinite(observed):
                stats["compared"] += 1
            if np.isfinite(observed) and not math.isclose(
                pred, observed, abs_tol=audit.opt["atol"], rel_tol=audit.opt["rtol"]
            ):
                stats["cache_conflict"] += 1
                audit.add(
                    "formula_cache",
                    f"{a.cell(r, c)} 公式复算与缓存不符",
                    [src],
                    dict(
                        cell=a.cell(r, c),
                        formula=forms[r, c],
                        prediction=pred,
                        stored=observed,
                        difference=observed - pred,
                        limitation="仅按当前引用格的数值缓存静态验算",
                    ),
                    state="review",
                )
        for di, dj in ((1, 0), (0, 1)):
            i, j = r + di, c + dj
            u, v = r + 2 * di, c + 2 * dj
            if (u, v) not in forms or (dj and a.columns[v] - a.columns[c] != 2):
                continue
            expected = translated(r, c, i, j)
            if not expected or translated(u, v, i, j) != expected:
                continue
            stats["flanked"] += 1
            actual = forms.get((i, j))
            if actual == expected or (not actual and not np.isfinite(a.values[i, j])):
                continue
            # 对孤立常量或公式变体给出独立复算，邻格模板不等同于真实设计。
            stats["changed"] += 1
            where = a.cell(i, j)
            value = formula_value(a, expected)
            raw = a.value(i, j)
            audit.add(
                "formula_reference" if actual else "formula_constant",
                f"{where} 与两侧平移到本格的公式不一致",
                [src],
                dict(
                    cell=where,
                    before=[a.cell(r, c), forms[r, c]],
                    after=[a.cell(u, v), forms[u, v]],
                    actual=actual,
                    stored=raw,
                    expected=expected,
                    prediction=value,
                    difference=a.values[i, j] - value if value is not None else None,
                ),
                state="review",
            )
    audit.log(
        "formula",
        "公式格",
        len(forms),
        limit,
        scope=src,
        statistics=dict(stats),
        reason="部分公式无法作引用平移" if stats["untranslatable"] else "",
    )
    audit.log(
        "formula_value",
        "公式格",
        len(forms),
        stats["calculated"],
        scope=src,
        reason="未支持的表达式、越区、缺数或触限" if stats["calculated"] < len(forms) else "",
    )
    if stats["calculated"]:
        audit.log(
            "formula_compare",
            "已算公式格",
            stats["calculated"],
            stats["compared"],
            scope=src,
            reason="无可比的数值缓存" if stats["compared"] < stats["calculated"] else "",
        )


def decimal_step(x):
    # 只在目标向量整体读数支持相同十进制网格时推测，不能把它视作仪器标称精度。
    good = x[np.isfinite(x)]
    if len(good) < 6 or len(np.unique(good)) < 5:
        return
    for d in range(7):
        v = good * 10**d
        if np.max(abs(v)) >= 1e12:
            break
        if np.all(np.abs(v - np.rint(v)) <= np.maximum(1e-8, 8 * np.spacing(abs(v)))):
            return 10.0 ** (-d)


def measurement(audit, a):
    src = loc(a)
    if a.source["spec"].get("constraints"):
        # 独立于随机数开关；规则须由使用者在清单注明单位和出处。
        report = area_report(a)
        _notes(a, report)
        for item in report["constraints"]:
            rule = item["rule"]
            j = next(j for j, c in enumerate(a.columns) if get_column_letter(c) == rule["column"])
            sample = set(item["cells"])
            values = [[a.cell(i, j), a.value(i, j)] for i in range(len(a.values)) if a.cell(i, j) in sample]
            audit.add(
                "measurement",
                f"{rule['column']} 列违反登记约束 {item['failed']}/{item['valid']}",
                [src],
                dict(item, exceptions=values),
                state="candidate" if values else "compatible" if item["valid"] else "unresolved",
                manual=True,
            )
            audit.log("measurement", "记录", len(a.values), item["valid"], scope=src, rule=rule)
        for issue in report["gaps"]:
            audit.problem("measurement", issue)
    if len(a.values) < 20:
        return
    count = 0
    for j, x in enumerate(a.values.T):
        if audit.used["grid"] + len(x) > audit.cells:
            break
        audit.used["grid"] += len(x)
        count += 1
        ii = np.flatnonzero(np.isfinite(x))
        y = x[ii]
        if len(y) < 20 or len(np.unique(y)) < 8 or np.max(abs(y)) > 1e9:
            continue
        for d in range(6):
            v = y * 10**d
            if np.max(abs(v)) >= 1e12:
                break
            bad = np.abs(v - np.rint(v)) > np.maximum(1e-8, 8 * np.spacing(abs(v)))
            if not bad.any():
                break
            if bad.sum() <= len(ii) * 0.05:
                exc = [[a.cell(int(i), j), a.value(int(i), j)] for i in ii[bad]]
                audit.add(
                    "grid",
                    f"{a.cell(0, j)} 所在列有 {len(exc)}/{len(ii)} 项偏离常用精度",
                    [src],
                    dict(
                        grid=10.0**-d,
                        valid=len(ii),
                        exceptions=exc,
                        note="按存值推测。先核单位、量程和导出舍入。",
                    ),
                    state="review",
                    weight=len(exc),
                )
                break
    audit.log("grid", "列", a.values.shape[1], count, scope=src)
