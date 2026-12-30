"""批量检验有明确分母和统计口径的刊出数字。输入约定见同目录《汇总核查.md》。"""

import argparse
import csv
import json
import math
import re
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from pathlib import Path


FIELDS = ("paper", "location", "kind", "line", "status", "calculation", "conditions", "inputs")
CONDITIONS = {
    "percent": "同一分母的未加权人数比例，原文百分数须带 %。",
    "grim": "完整等权整数观测或相同题数的题均分。SD 用 n−1。仅检验必要条件。",
    "auc": "单次未加权、全范围经验 ROC AUC，同分计半。仅检验必要条件。",
    "matrix": "同一批二分类样本、同一阳性类和阈值，指标均按人数合并计算。",
    "prf1": "同一批样本、同一阳性类与单阈值的合并计数，精确率、召回率、F1 与 IoU 按未加权计数比计算。宏平均、加权平均或曲线积分（AP/mAP）不适用。",
    "average": "同一量纲下各子类、子任务或各折刊出值的等权（宏平均/mIoU/mAP/折均）或给定正权重均值；填 sd 时按 ddof（默认 1）检验标准差必要条件。",
    "table2x2": "独立观测的 2×2 计数表，指定的未调整双侧检验。",
    "z": "标准正态双侧、未调整 P。",
    "t": "固定精确整数自由度的双侧 t 检验，未调整 P。",
    "chi2": "固定精确整数自由度的卡方检验，右尾、未调整 P。",
    "f": "固定精确整数自由度的 F 检验，右尾、未调整 P。",
}
PARAMS = {
    "percent": "n value count", "grim": "n mean items sd", "auc": "pos neg value",
    "matrix": "pos neg accuracy sensitivity specificity tp tn fp fn",
    "prf1": "precision recall f1 iou pos neg accuracy tp fp fn tn",
    "average": "values mean sd weights ddof",
    "table2x2": "a b c d method p", "z": "stat p", "t": "stat df p",
    "chi2": "stat df p", "f": "stat df df2 p",
}


def _integer(row, key, minimum=1):
    """人数或自由度必须是精确整数。"""
    token = row.get(key, "")
    if not re.fullmatch(r"[0-9]{1,18}", token) or int(token) < minimum:
        raise ValueError(f"{key} 须为 ≥{minimum} 的整数")
    return int(token)


def _printed(token, *, rate=False):
    """直接读取末位单位，保留 0.30 与 0.3 的精度差别。"""
    token = token.replace("−", "-").replace("％", "%")
    percent = rate and token.endswith("%")
    token = token[:-1].strip() if percent else token
    pattern = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?"
    if len(token) > 60 or not re.fullmatch(pattern, token):
        raise ValueError(f"缺数字或格式不支持 {token!r}")
    printed = Decimal(token)
    if abs(printed.as_tuple().exponent) > 300 or printed.adjusted() > 300:
        raise ValueError("数字超出支持精度")
    divisor = 100 if percent else 1
    center = Fraction(printed) / divisor
    half = Fraction(10) ** printed.as_tuple().exponent / (2 * divisor)
    if rate and not 0 <= center <= 1:
        raise ValueError("比例应在 0 至 1，百分数请带 %")
    return center, half


def _count_bounds(token, n):
    """闭区间兼容恰在半格时的两种取舍。"""
    center, half = _printed(token, rate=True)
    return max(0, math.ceil((center - half) * n)), min(n, math.floor((center + half) * n))


def _status(ok):
    return "compatible" if ok else "inconsistent"


def _proportion(row):
    # 经验 AUC 每对可贡献 0、1/2 或 1，乘 2 后落在整数网格。
    if row["kind"] == "auc":
        n = 2 * _integer(row, "pos") * _integer(row, "neg")
    else:
        n = _integer(row, "n")
    lo, hi = _count_bounds(row["value"], n)
    if lo > hi:
        return "inconsistent", f"舍入区间无格点。相邻值 {hi}/{n} 与 {lo}/{n}"
    if "count" in row:
        count = _integer(row, "count", 0)
        return _status(lo <= count <= hi), f"原文 {count}/{n}，舍入允许分子 {lo} 至 {hi}"
    return "compatible", f"分母 {n}，舍入允许分子 {lo} 至 {hi}"


def _grim(row):
    # 每人分值乘题数变成整数。先确定所有可行总和 S。
    n = _integer(row, "n", 2 if "sd" in row else 1)
    items = _integer(row, "items") if "items" in row else 1
    mean, half = _printed(row["mean"])
    lo = math.ceil((mean - half) * n * items)
    hi = math.floor((mean + half) * n * items)
    if "sd" in row:
        sd, half_sd = _printed(row["sd"])
        if sd < 0:
            raise ValueError("标准差须非负")
    if lo > hi:
        return "inconsistent", f"舍入区间无整数总和。相邻均值 {hi}/{n*items} 与 {lo}/{n*items}"
    if "sd" not in row:
        return "compatible", f"允许整数总和 S 为 {lo} 至 {hi}"

    # 样本 SD 限制平方和 Q 的范围。整数平方与自身同奇偶。
    low_term = (n - 1) * (max(0, sd - half_sd) * items) ** 2
    high_term = (n - 1) * ((sd + half_sd) * items) ** 2
    for total in range(lo, min(hi + 1, lo + 10000)):
        base = Fraction(total * total, n)
        # 总和固定时，最均匀的整数分配给出最小平方和。
        k, rem = divmod(total, n)
        min_q = (n - rem) * k**2 + rem * (k + 1)**2
        q = max(min_q, math.ceil(base + low_term))
        q += (total - q) % 2
        if q <= base + high_term:
            return "compatible", f"S={total}、Q={q} 通过平方和下界及奇偶检查，未构造原始样本"
    if hi - lo >= 10000:
        return "unresolved", f"可选总和 {lo} 至 {hi}，只查了前 10000 个，尚未找到满足约束的平方和"
    return "inconsistent", f"S 从 {lo} 到 {hi}，均无满足 SD、下界及奇偶约束的整数平方和"


def _matrix(row):
    # 用三个整数区间代替逐格枚举，人数再大也不改变搜索空间。
    pos, neg = _integer(row, "pos"), _integer(row, "neg")
    if not (set(PARAMS["matrix"].split()[2:]) & row.keys()):
        raise ValueError("缺分组指标或四格计数")

    def bounds(n, metric, hit, miss):
        low, high = _count_bounds(row[metric], n) if metric in row else (0, n)
        for field in (hit, miss):
            if field in row:
                v = _integer(row, field, 0)
                expected = v if field == hit else n - v
                low, high = max(low, expected), min(high, expected)
        return low, high

    a, b = bounds(pos, "sensitivity", "tp", "fn")
    c, d = bounds(neg, "specificity", "tn", "fp")
    low, high = _count_bounds(row["accuracy"], pos + neg) if "accuracy" in row else (0, pos + neg)
    limits = f"TP∈[{a},{b}]，TN∈[{c},{d}]，TP+TN∈[{low},{high}]"
    if a > b or c > d or max(a + c, low) > min(b + d, high):
        return "inconsistent", f"无共同整数解。下界大于上界时区间为空。{limits}"
    # 先给出总正确人数最低的一个解，避免将示例误当唯一解。
    tp = max(a, low - d)
    tn = max(c, low - tp)
    return "compatible", f"一组可行 TP/FN/TN/FP={tp}/{pos-tp}/{tn}/{neg-tn}。{limits}"


def _rate_interval(token):
    center, half = _printed(token, rate=True)
    return max(Fraction(0), center - half), min(Fraction(1), center + half)


def _fp_bounds_for_ratio(numerator, offset, lo, hi):
    """求满足 lo <= numerator / (offset + FP) <= hi 且分母 ≥ 1 的非负整数 FP 区间。"""
    min_fp = max(0, 1 - offset)
    if numerator == 0:
        return (min_fp, None) if lo == 0 else (1, 0)
    if hi == 0:
        return 1, 0
    low = max(min_fp, math.ceil(Fraction(numerator, 1) / hi) - offset)
    high = None if lo == 0 else math.floor(Fraction(numerator, 1) / lo) - offset
    return low, high


def _prf1(row):
    rate_keys = [k for k in ("precision", "recall", "f1", "iou") if k in row]
    bounds = {k: _rate_interval(row[k]) for k in rate_keys}
    has_pos = "pos" in row or {"tp", "fn"} <= row.keys()
    has_neg = "neg" in row or {"fp", "tn"} <= row.keys()
    if not has_pos:
        if {"neg", "accuracy", "tp", "fp", "fn", "tn"} & row.keys():
            raise ValueError("核对样本计数、neg 或 accuracy 时需提供 pos（或同时提供 tp 与 fn）")
        if len(rate_keys) < 2 or not ({"f1", "iou"} & bounds.keys()):
            raise ValueError("未填 pos 时至少填入两项指标，且须包含 f1 或 iou")

    zero_ok = all(lo == 0 for lo, _ in bounds.values())
    p_lo, p_hi = bounds.get("precision", (Fraction(0), Fraction(1)))
    r_lo, r_hi = bounds.get("recall", (Fraction(0), Fraction(1)))
    a_min = (1 - p_hi) / p_hi if "precision" in bounds else Fraction(0)
    a_max = None if p_lo == 0 else (1 - p_lo) / p_lo
    b_min = (1 - r_hi) / r_hi if "recall" in bounds else Fraction(0)
    b_max = None if r_lo == 0 else (1 - r_lo) / r_lo
    s_low = a_min + b_min
    s_high = None if (a_max is None or b_max is None) else a_max + b_max
    if "f1" in bounds:
        f_lo, f_hi = bounds["f1"]
        s_low = max(s_low, 2 * (1 - f_hi) / f_hi)
        if f_lo > 0:
            f_cap = 2 * (1 - f_lo) / f_lo
            s_high = f_cap if s_high is None else min(s_high, f_cap)
    if "iou" in bounds:
        j_lo, j_hi = bounds["iou"]
        s_low = max(s_low, (1 - j_hi) / j_hi)
        if j_lo > 0:
            j_cap = (1 - j_lo) / j_lo
            s_high = j_cap if s_high is None else min(s_high, j_cap)
    pos_tp_ok = s_high is None or s_low <= s_high

    implied = []
    if {"precision", "recall"} & bounds.keys():
        f_max = float(2 / (2 + a_min + b_min))
        f_min = 0.0 if (a_max is None or b_max is None) else float(2 / (2 + a_max + b_max))
        implied.append(f"P/R 允许 F1∈[{f_min:.6g},{f_max:.6g}]")
    if "f1" in bounds and "iou" in bounds:
        f_lo, f_hi = bounds["f1"]
        implied.append(f"F1 对应 IoU∈[{float(f_lo / (2 - f_lo)):.6g},{float(f_hi / (2 - f_hi)):.6g}]")
    summary_note = "；".join(implied) or "按有理数舍入区间核对指标关系"

    if not has_pos:
        return _status(zero_ok or pos_tp_ok), summary_note

    if "pos" in row:
        pos = _integer(row, "pos")
    else:
        pos = _integer(row, "tp", 0) + _integer(row, "fn", 0)
        if pos < 1:
            raise ValueError("tp 与 fn 合计须 ≥1")
    if ("accuracy" in row or "tn" in row) and not has_neg:
        raise ValueError("核对 accuracy 或 tn 需提供 neg（或同时提供 fp 与 tn）")
    neg = None
    if has_neg:
        neg = _integer(row, "neg", 0) if "neg" in row else _integer(row, "fp", 0) + _integer(row, "tn", 0)
    if not (rate_keys or {"accuracy", "tp", "fp", "fn", "tn"} & row.keys()):
        raise ValueError("缺分组指标或四格计数")

    tp_lo, tp_hi = _count_bounds(row["recall"], pos) if "recall" in bounds else (0, pos)
    if "tp" in row:
        v = _integer(row, "tp", 0)
        tp_lo, tp_hi = max(tp_lo, v), min(tp_hi, v)
    if "fn" in row:
        v = _integer(row, "fn", 0)
        tp_lo, tp_hi = max(tp_lo, pos - v), min(tp_hi, pos - v)
    if tp_lo > tp_hi:
        return "inconsistent", f"正例区间为空：TP∈[{tp_lo},{tp_hi}]（pos={pos}）"
    if not (zero_ok or pos_tp_ok):
        return "inconsistent", f"有理数比例已不相容。{summary_note}"

    fp_fixed_lo, fp_fixed_hi = 0, neg
    if "fp" in row:
        v = _integer(row, "fp", 0)
        fp_fixed_lo = max(fp_fixed_lo, v)
        fp_fixed_hi = v if fp_fixed_hi is None else min(fp_fixed_hi, v)
    if "tn" in row:
        v = _integer(row, "tn", 0)
        if v > neg:
            return "inconsistent", f"tn={v} 超过 neg={neg}"
        fp_fixed_lo = max(fp_fixed_lo, neg - v)
        fp_fixed_hi = min(fp_fixed_hi, neg - v)
    if fp_fixed_hi is not None and fp_fixed_lo > fp_fixed_hi:
        return "inconsistent", f"假阳性区间为空：FP∈[{fp_fixed_lo},{fp_fixed_hi}]"
    acc_bounds = _count_bounds(row["accuracy"], pos + neg) if "accuracy" in row else None

    def feasible_fp(tp):
        lo, hi = fp_fixed_lo, fp_fixed_hi
        checks = []
        if "precision" in bounds:
            checks.append((tp, tp, *bounds["precision"]))
        if "f1" in bounds:
            checks.append((2 * tp, pos + tp, *bounds["f1"]))
        if "iou" in bounds:
            checks.append((tp, pos, *bounds["iou"]))
        for num, off, m_lo, m_hi in checks:
            c_lo, c_hi = _fp_bounds_for_ratio(num, off, m_lo, m_hi)
            lo = max(lo, c_lo)
            if c_hi is not None:
                hi = c_hi if hi is None else min(hi, c_hi)
            if hi is not None and lo > hi:
                return None
        if acc_bounds is not None:
            a_lo, a_hi = acc_bounds
            lo = max(lo, tp + neg - a_hi)
            hi = min(hi, tp + neg - a_lo)
            if lo > hi:
                return None
        return lo if hi is None or lo <= hi else None

    probes = list(dict.fromkeys([tp_lo, (tp_lo + tp_hi) // 2, tp_hi]))
    for tp in probes:
        fp = feasible_fp(tp)
        if fp is not None:
            if neg is None:
                return "compatible", f"一组可行 TP/FN/FP={tp}/{pos-tp}/{fp}。TP∈[{tp_lo},{tp_hi}]"
            return "compatible", f"一组可行 TP/FN/TN/FP={tp}/{pos-tp}/{neg-fp}/{fp}。TP∈[{tp_lo},{tp_hi}]"

    limit = min(tp_hi + 1, tp_lo + 10000)
    for tp in range(tp_lo, limit):
        fp = feasible_fp(tp)
        if fp is not None:
            if neg is None:
                return "compatible", f"一组可行 TP/FN/FP={tp}/{pos-tp}/{fp}。TP∈[{tp_lo},{tp_hi}]"
            return "compatible", f"一组可行 TP/FN/TN/FP={tp}/{pos-tp}/{neg-fp}/{fp}。TP∈[{tp_lo},{tp_hi}]"
    if tp_hi - tp_lo >= 10000:
        return "unresolved", f"可选 TP {tp_lo} 至 {tp_hi}，只查了前 10000 个，尚未找到共同整数解"
    return "inconsistent", f"TP 从 {tp_lo} 到 {tp_hi}（pos={pos}），均无同时满足刊出指标的整数 FP"


def _scaled_interval(token, *, percent):
    raw = token.replace("−", "-").replace("％", "%").strip()
    has_pct = raw.endswith("%")
    if has_pct != percent:
        raise ValueError("同一行的百分号格式须一致（均带 % 或均不带 %）")
    if has_pct:
        raw = raw[:-1].strip()
    center, half = _printed(raw)
    scale = 100 if percent else 1
    return (center - half) / scale, (center + half) / scale


def _ss_bounds(intervals):
    """求 X_i ∈ [l_i, u_i] 时 ∑(X_i − X̄)² 的精确全局下界与精确上界（k>14 时给出严格外包界）。"""
    k = len(intervals)
    points = sorted({x for pair in intervals for x in pair})
    min_ss = None
    segments = [(points[0], points[0])] if len(points) == 1 else list(zip(points, points[1:]))
    for left, right in segments:
        num = Fraction(0)
        active = 0
        for lo, hi in intervals:
            if hi <= left:
                num += hi
                active += 1
            elif lo >= right:
                num += lo
                active += 1
        if active == 0:
            min_ss = Fraction(0)
            break
        mu = min(right, max(left, num / active))
        ss = sum((lo - mu) ** 2 if mu < lo else ((mu - hi) ** 2 if mu > hi else Fraction(0))
                 for lo, hi in intervals)
        min_ss = ss if min_ss is None else min(min_ss, ss)

    denom = math.lcm(*(x.denominator for pair in intervals for x in pair))
    scaled = [(int(lo * denom), int(hi * denom)) for lo, hi in intervals]

    def scaled_k_ss(vec):
        s1 = sum(vec)
        s2 = sum(v * v for v in vec)
        return k * s2 - s1 * s1

    if k <= 14:
        grouped = Counter(scaled)
        distinct = list(grouped.items())
        best_k_ss = 0

        def dfs(idx, count_acc, s1_acc, s2_acc):
            nonlocal best_k_ss
            if idx == len(distinct):
                val = k * s2_acc - s1_acc * s1_acc
                if val > best_k_ss:
                    best_k_ss = val
                return
            (lo_i, hi_i), mult = distinct[idx]
            for up in range(mult + 1):
                down = mult - up
                dfs(idx + 1, count_acc + mult,
                    s1_acc + down * lo_i + up * hi_i,
                    s2_acc + down * lo_i * lo_i + up * hi_i * hi_i)

        dfs(0, 0, 0, 0)
        exact_max = Fraction(best_k_ss, k * denom * denom)
        return min_ss, exact_max, exact_max

    order = sorted(range(k), key=lambda idx: (scaled[idx][0] + scaled[idx][1], scaled[idx][1] - scaled[idx][0]))
    best_k_ss = 0
    for split in range(k + 1):
        vec = [scaled[i][0] for i in order[:split]] + [scaled[i][1] for i in order[split:]]
        best_k_ss = max(best_k_ss, scaled_k_ss(vec))
    vec = [scaled[i][0] for i in order[: k // 2]] + [scaled[i][1] for i in order[k // 2 :]]
    improved = True
    while improved:
        improved = False
        cur = scaled_k_ss(vec)
        for idx in range(k):
            alt = scaled[idx][1] if vec[idx] == scaled[idx][0] else scaled[idx][0]
            if alt == vec[idx]:
                continue
            old = vec[idx]
            vec[idx] = alt
            cand = scaled_k_ss(vec)
            if cand > cur:
                cur = cand
                best_k_ss = max(best_k_ss, cand)
                improved = True
            else:
                vec[idx] = old
    low_max = Fraction(best_k_ss, k * denom * denom)
    mids = [(lo + hi) / 2 for lo, hi in intervals]
    probes = {sum(mids, Fraction(0)) / k, *mids}
    up_max = min(sum(max((lo - mu) ** 2, (hi - mu) ** 2) for lo, hi in intervals) for mu in probes)
    return min_ss, low_max, max(low_max, up_max)


def _average(row):
    if "values" not in row:
        raise ValueError("缺分项列表 values（以分号 ; 分隔）")
    if not ({"mean", "sd"} & row.keys()):
        raise ValueError("至少提供 mean 或 sd 之一")
    tokens = [t.strip() for t in row["values"].split(";")]
    if len(tokens) < 2 or len(tokens) > 500 or any(not t for t in tokens):
        raise ValueError("values 须含 2 至 500 个非空分项，以分号 ; 分隔")
    pct = tokens[0].replace("％", "%").endswith("%")
    intervals = [_scaled_interval(t, percent=pct) for t in tokens]
    k = len(intervals)
    unit = 100 if pct else 1
    suffix = "%" if pct else ""

    if "weights" in row:
        if "sd" in row:
            raise ValueError("核对 sd 时不支持同时指定 weights")
        w_tokens = [t.strip() for t in row["weights"].split(";")]
        if len(w_tokens) != k or any(not t for t in w_tokens):
            raise ValueError("weights 数量须与 values 一致，且不能为空")
        weights = []
        for t in w_tokens:
            w, _ = _printed(t)
            if w <= 0:
                raise ValueError("weights 各项须为正数")
            weights.append(w)
    else:
        weights = [Fraction(1)] * k

    if "ddof" in row and "sd" not in row:
        raise ValueError("仅在提供 sd 时可指定 ddof")

    notes = []
    ok = True
    unresolved = False
    if "mean" in row:
        m_lo, m_hi = _scaled_interval(row["mean"], percent=pct)
        w_sum = sum(weights, Fraction(0))
        mu_lo = sum(w * lo for w, (lo, _) in zip(weights, intervals)) / w_sum
        mu_hi = sum(w * hi for w, (_, hi) in zip(weights, intervals)) / w_sum
        mean_ok = max(m_lo, mu_lo) <= min(m_hi, mu_hi)
        ok = ok and mean_ok
        notes.append(
            f"分项（k={k}）允许均值 [{float(mu_lo * unit):.6g}{suffix}, {float(mu_hi * unit):.6g}{suffix}]，"
            f"刊出 {row['mean']}"
        )

    if "sd" in row:
        ddof_tok = row.get("ddof", "1")
        if ddof_tok not in ("0", "1"):
            raise ValueError("ddof 仅支持 1（样本标准差）或 0（总体标准差）")
        ddof = int(ddof_tok)
        denom = k - ddof
        if denom < 1:
            raise ValueError("分项数不足以计算指定 ddof 的标准差")
        s_lo, s_hi = _scaled_interval(row["sd"], percent=pct)
        if (s_lo + s_hi) / 2 < 0:
            raise ValueError("标准差须非负")
        s_lo = max(Fraction(0), s_lo)
        req_lo = denom * s_lo * s_lo
        req_hi = denom * s_hi * s_hi
        ss_min, ss_max_lo, ss_max_hi = _ss_bounds(intervals)
        sd_min = math.sqrt(float(ss_min / denom)) * unit
        sd_max = math.sqrt(float(ss_max_hi / denom)) * unit
        notes.append(f"允许 SD（ddof={ddof}）∈ [{sd_min:.6g}{suffix}, {sd_max:.6g}{suffix}]，刊出 {row['sd']}")
        if req_hi < ss_min or req_lo > ss_max_hi:
            ok = False
        elif req_lo > ss_max_lo:
            unresolved = True

    if not ok:
        return "inconsistent", "；".join(notes)
    if unresolved:
        return "unresolved", "；".join(notes) + "，贴近高维方差上界请逐项复算"
    return "compatible", "；".join(notes)


def _p_range(row, stats):
    """P 的可取范围。双侧检验要考虑统计量舍入区间横跨零。"""
    kind = row["kind"]
    if kind == "table2x2":
        a, b, c, d = (_integer(row, name, 0) for name in "abcd")
        if min(a + b, c + d, a + c, b + d) == 0:
            raise ValueError("四格表有行或列合计为零")
        method = row["method"].lower()
        table = [[a, b], [c, d]]
        if method == "fisher":
            p = stats.fisher_exact(table, alternative="two-sided").pvalue
        elif method in ("pearson", "yates"):
            p = stats.chi2_contingency(table, correction=method == "yates").pvalue
        else:
            raise ValueError("method 仅支持 pearson、yates 或 fisher")
        return p, p
    center, half = _printed(row["stat"])
    dfs = () if kind == "z" else (_integer(row, "df"),)
    if kind in ("t", "z"):
        sf = stats.t.sf if kind == "t" else stats.norm.sf
        lo, hi = max(0, abs(center) - half), abs(center) + half
        return 2 * sf(float(hi), *dfs), 2 * sf(float(lo), *dfs)
    if center < 0:
        raise ValueError("卡方和 F 统计量应非负")
    if kind == "f":
        dfs += (_integer(row, "df2"),)
    sf = stats.f.sf if kind == "f" else stats.chi2.sf
    lo, hi = max(0, center - half), center + half
    return sf(float(hi), *dfs), sf(float(lo), *dfs)


def _p_check(row):
    # 等号按末位舍入，其他符号按刊出的阈值比较。
    token = row["p"].replace("≤", "<=").replace("≥", ">=")
    op, number = re.fullmatch(r"(<=|>=|=|<|>)?(.*)", token, re.DOTALL).groups()
    value, half = _printed(number.strip(), rate=True)
    if op in ("<", "<="):
        lo, hi = 0, value
    elif op in (">", ">="):
        lo, hi = value, 1
    else:
        lo, hi = max(0, value - half), min(1, value + half)
    try:
        from scipy import stats
    except ImportError:
        return "unresolved", "未能导入 scipy.stats，P 值未计算"
    p_min, p_max = _p_range(row, stats)
    if not 0 <= p_min <= p_max <= 1:
        return "unresolved", "数值计算未得到有效概率，请独立复算"
    note = f"复算 P ∈ [{p_min:.12g}, {p_max:.12g}]，刊出 P {token}"
    # 自然上界 1 可直接保留。靠近判别阈值及概率下溢时请高精度复核。
    near_high = (hi < 1 or op == "<") and math.isclose(p_min, float(hi), rel_tol=1e-12, abs_tol=1e-300)
    near_low = math.isclose(p_max, float(lo), rel_tol=1e-12, abs_tol=1e-300)
    if near_high or near_low:
        return "unresolved", note + "，贴近边界或概率下溢"
    return _status(p_min <= float(hi) and p_max >= float(lo)), note


def _record(row, line, error=""):
    """每条记录独立校验。禁止拼错的列名或跨方法字段被静默忽略。"""
    kind = row.get("kind", "").lower()
    result = dict(paper=row.get("paper", ""), location=row.get("location", ""),
                  kind=kind, line=line, status="invalid", calculation=error,
                  conditions=CONDITIONS.get(kind, ""), inputs=json.dumps(row, ensure_ascii=False))
    if error:
        return result
    try:
        if not result["location"] or kind not in PARAMS:
            raise ValueError("缺原文位置 location 或 kind 不支持")
        extra = set(row) - {"kind", "paper", "location", "note"} - set(PARAMS[kind].split())
        if extra:
            raise ValueError("存在与本方法不匹配的列 " + ", ".join(sorted(extra)))
        handler = {"percent": _proportion, "auc": _proportion, "grim": _grim,
                   "matrix": _matrix, "prf1": _prf1, "average": _average}.get(kind, _p_check)
        result["status"], result["calculation"] = handler({**row, "kind": kind})
    except KeyError as exc:
        result["calculation"] = f"缺字段 {exc.args[0]}"
    except (ValueError, ArithmeticError, TypeError) as exc:
        result["calculation"] = str(exc)
    return result


def check_file(path):
    """读取 UTF-8 CSV。返回行号、原文位置、参数、条件、计算和状态。"""
    records = []
    reader = None
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            keys = [k.strip() for k in next(reader, [])]
            if not {"location", "kind"} <= set(keys) or "" in keys or len(set(keys)) != len(keys):
                raise ValueError("表头应含 location 和 kind，且无空列名或重复列名")
            for values in reader:
                if not any(v.strip() for v in values):
                    continue
                row = {k: v.strip() for k, v in zip(keys, values) if v.strip()}
                error = "该行字段数超过表头" if len(values) > len(keys) else ""
                records.append(_record(row, reader.line_num, error))
    except (OSError, ValueError, csv.Error) as exc:
        records.append(_record({}, reader.line_num if reader else 0, f"未完整读取清单。{exc}"))
    return records or [_record({}, 1, "清单无数据行")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.input.exists() and args.out.exists() and args.input.samefile(args.out):
        parser.error("请使用独立输出文件，避免覆盖清单")
    records = check_file(args.input)
    with args.out.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for row in records:
            # 避免外来论文名、位置等被表格软件当作公式。
            writer.writerow({k: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@"))
                             else v for k, v in row.items()})
    counts = Counter(r["status"] for r in records)
    print(dict(counts))
    return 2 if counts["invalid"] or counts["unresolved"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
