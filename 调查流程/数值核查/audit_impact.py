"""在声明的独立单位和检验下重算，逐项分析删除或更换可核版本后的影响。"""

import math

import numpy as np
from scipy import stats

from audit_common import fields, line, loc, number, resolve, separate


def test_stat(x, y, test):
    """双侧等方差、Welch 或成对 t，不替作者选择模型。"""
    if min(len(x), len(y)) < 2:
        return
    a, b = np.mean(x), np.mean(y)
    v, w = np.var(x, ddof=1), np.var(y, ddof=1)
    if test == "paired":
        d = x - y
        a, b = np.mean(d), 0.0
        df = len(x) - 1
        variance = np.var(d, ddof=1) / len(x)
    elif test == "welch":
        p, q = v / len(x), w / len(y)
        variance = p + q
        if not variance:
            return
        df = variance**2 / (p * p / (len(x) - 1) + q * q / (len(y) - 1))
    elif test == "student":
        df = len(x) + len(y) - 2
        variance = ((len(x) - 1) * v + (len(y) - 1) * w) / df * (1 / len(x) + 1 / len(y))
    else:
        raise ValueError("test 仅支持 paired / welch / student")
    if variance <= 0 or not np.isfinite([variance, df]).all():
        return
    se = math.sqrt(variance)
    t = (a - b) / se
    margin = stats.t.ppf(0.975, df) * se
    return dict(
        n=[len(x), len(y)],
        effect=a - b,
        se=se,
        df=df,
        t=t,
        p=2 * stats.t.sf(abs(t), df),
        ci95=[a - b - margin, a - b + margin],
    )


def influence(audit, areas, task):
    fields(
        task,
        "id type left right test alpha unit reason alternate_left alternate_right paired_order",
        "left right test unit reason",
    )
    if not str(task["reason"]).strip() or not str(task["unit"]).strip():
        raise ValueError("影响分析必须注明样本单位和文中检验依据")
    alpha = number(task.get("alpha", 0.05), "阈值")
    if not 0 < alpha < 1:
        raise ValueError("阈值应介于 0 和 1")
    a, b = [resolve(areas, task[k]) for k in ("left", "right")]
    if not separate(a, b):
        raise ValueError("检验不能把相同或相交的原格作为两端")
    x, u = line(a)
    y, v = line(b)
    test = task["test"]
    paired = test == "paired"
    if paired and (len(x) != len(y) or task.get("paired_order") is not True):
        raise ValueError("配对检验须为等长且已确认同序的记录")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("先按论文口径处理缺失并锁定范围，不能自动删行")
    if len(x) + len(y) > min(12000, audit.pairs * 4):
        raise ValueError("逐项影响复算触限，请提高 audit_pairs 或按预定组拆分")
    base = test_stat(x, y, test)
    if not base:
        raise ValueError("检验自由度或方差不足")
    rows = []
    sources = [loc(a), loc(b)]

    def compare(action, coords, p, q, old, new, side):
        result = test_stat(p, q, test)
        flip = bool(result and (result["p"] < alpha) != (base["p"] < alpha))
        rows.append(
            dict(
                action=action,
                side=side,
                cells=coords,
                original=old,
                replacement=new,
                estimate=result,
                threshold_crossed=flip,
                direction_changed=bool(result and np.sign(result["effect"]) != np.sign(base["effect"])),
            )
        )

    for i in range(len(x)):
        compare(
            "leave_pair_out" if paired else "leave_one_out",
            [u[i], v[i]] if paired else [u[i]],
            np.delete(x, i),
            np.delete(y, i) if paired else y,
            [x[i], y[i]] if paired else [x[i]],
            None,
            "双侧配对" if paired else "左组",
        )
    if not paired:
        for i in range(len(y)):
            compare("leave_one_out", [v[i]], x, np.delete(y, i), [y[i]], None, "右组")
    # 只接受另一份明确指定的原格。既列逐项替换，也列全部差异同时换回的结果。
    versions = [x, y]
    changed = []
    for k, key in enumerate(("alternate_left", "alternate_right")):
        if key not in task:
            continue
        alt = resolve(areas, task[key])
        if not separate(a, alt) or not separate(b, alt):
            raise ValueError("替代版本不能直接引用原分组中的记录")
        z, names = line(alt)
        sources.append(loc(alt))
        target, coords = [(x, u), (y, v)][k]
        if len(z) != len(target) or not np.isfinite(z).all():
            raise ValueError("替代记录须按原顺序逐项对应且不含缺失")
        versions[k] = z
        for i in np.flatnonzero(target != z):
            vals = [x.copy(), y.copy()]
            vals[k][i] = z[i]
            changed.append([coords[i], names[i]])
            compare(
                "observed_alternative", [coords[i], names[i]], *vals, [target[i]], [z[i]], ["左组", "右组"][k]
            )
    if changed:
        compare("all_differences", changed, *versions, None, None, "全部差异")
    flip = sum(r["threshold_crossed"] for r in rows)
    possible = sum(bool(r["estimate"]) for r in rows)
    audit.log("influence", "敏感性复算", len(rows), possible, scope=task.get("id", ""))
    audit.add(
        "influence",
        f"{task.get('id', '影响复算')} 全量 P={base['p']:.6g}，{flip}/{possible} 次跨过 {alpha:g}",
        sources,
        dict(
            test=test,
            alpha=alpha,
            unit=task["unit"],
            reason=task["reason"],
            base=base,
            rows=rows,
            groups=[dict(n=len(z), mean=z.mean(), sd=z.std(ddof=1), median=np.median(z)) for z in (x, y)],
            note="敏感性分析。逐项删除不构成原始记录被修改的证据，不据此选取删点后的结论。",
        ),
        state="influence",
        manual=True,
    )
