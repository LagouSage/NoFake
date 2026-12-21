"""从授权原表区域和图形坐标自动提出参考序列候选，独立于常规表对比。"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from contextlib import nullcontext

import numpy as np

from inputs import dump, fingerprint
from rng_index import WIDTH, get_index
from rng_library import COMMON, NOTES
from rng_patterns import (
    MINIMUM,
    adjusted_score,
    affine_fit,
    decimal_steps,
    predict,
    product_fit,
    tolerance,
    transform,
    trend_fit,
)
from rng_sources import area_report, runs, table_signals


def _pack(seq, bank, sid, start, ids, rule, method, attempts, anchor, x=None):
    """每个命中必须能够逐项给出预测、例外、整段分母与相邻格。"""
    n = len(ids)
    if n < MINIMUM or not rule["b"]:
        return
    y = seq.y[ids]
    stream = bank.series[sid]
    z = stream[start : start + n]
    second = start + rule.get("gap", 0)
    w = stream[second : second + n] if "gap" in rule else None
    raw, pred = predict(rule, z, w, x)
    if not np.isfinite(pred).all() or len(np.unique(y)) < 5:
        return
    tol = tolerance(y, seq.precision)
    err = y - pred
    ok = abs(err) <= tol
    count = int(ok.sum())
    if count < MINIMUM or count < n * 0.8:
        return
    params = 2 + len(rule.get("poly", [])) + int(w is not None)
    if w is not None:
        attempts *= len(stream)
    # 去趋势后剩下的变化量决定该候选的辨识度，不能借用趋势本身的幅度。
    noise = y if x is None else y - np.polynomial.polynomial.polyval(x, [0.0, *rule["poly"]])
    score = adjusted_score(noise, count, rule["step"], tol, params, attempts, method == "unordered")
    if score < 16:
        return
    kind, seed = bank.names[sid]
    where = seq.info()
    refs = [seq.address(int(i)) for i in ids]
    neighbors = [
        [seq.address(k), float(seq.y[k])]
        for k in (int(min(ids) - 1), int(max(ids) + 1))
        if 0 <= k < len(seq.y)
    ]
    category = "review"
    if where.get("use") in ("simulation", "imputation", "randomization", "jitter", "bootstrap"):
        category = "disclosed"
    elif where.get("role") == "jitter":
        category = "plot_jitter"
    elif where["source"] != "table":
        category = "figure"
    elif method == "unordered":
        category = "order_unknown"
    hit = dict(
        source=where,
        first=seq.address(int(min(ids))),
        last=seq.address(int(max(ids))),
        stream=kind,
        seed=seed,
        start=int(start + 1),
        end=int(start + n),
        method=method,
        rule=rule,
        hits=count,
        valid=n,
        tol=tol,
        score=round(score, 3),
        category=category,
        max_error=float(np.max(abs(err))),
        max_inlier_error=float(np.max(abs(err[ok]))),
        neighbors=neighbors,
        anchor=anchor,
        exceptions=[refs[i] for i in np.flatnonzero(~ok)],
    )
    if w is not None:
        hit.update(second_start=int(second + 1), second_end=int(second + n))
    hit["id"] = "RNG-" + fingerprint([where, refs[0], refs[-1], kind, seed, start, rule, method])[:16]
    rows = []
    for j, i in enumerate(ids):
        rows.append(
            [
                refs[j],
                float(y[j]),
                int(start + j + 1),
                float(z[j]),
                float(raw[j]),
                float(pred[j]),
                float(err[j]),
                "match" if ok[j] else "exception",
                None if w is None else float(w[j]),
                None if x is None else float(x[j]),
                None if seq.other is None else float(seq.other[i]),
            ]
        )
    return hit, rows


def _prior_parameters(seq, start, hit, rows):
    """仅在命中之后检查相邻前段的均值和标准差能否解释同一段的参数。"""
    if (
        start < 3
        or hit["method"] != "ordered"
        or hit["source"]["source"] != "table"
        or ".normal" not in hit["stream"]
        and not hit["stream"].endswith(".randn")
    ):
        return
    z = np.array([r[3] for r in rows])
    y = np.array([r[1] for r in rows])
    maximum = min(start, 256)
    candidates = []
    for n in range(3, maximum + 1):
        baseline = seq.y[start - n : start]
        mu = float(baseline.mean())
        for ddof in (0, 1):
            b = math.copysign(float(np.std(baseline, ddof=ddof)), hit["rule"]["b"])
            if b == 0:
                continue
            rule = dict(a=mu, b=b, step=hit["rule"]["step"])
            _, forecast = predict(rule, z)
            matches = abs(y - forecast) <= hit["tol"]
            if int(matches.sum()) >= hit["hits"]:
                candidates.append(
                    dict(
                        first=seq.address(start - n),
                        last=seq.address(start - 1),
                        n=n,
                        ddof=ddof,
                        rule=rule,
                        hits=int(matches.sum()),
                        exceptions=[rows[k][0] for k in np.flatnonzero(~matches)],
                    )
                )
    hit["preceding"] = dict(trials=(maximum - 2) * 2, candidates=candidates)


def _candidate(seq, bank, sid, shift, pos, width, method, attempts):
    stream = bank.series[sid]
    left = max(0, -shift)
    right = min(len(seq.y), len(stream) - shift)
    y = seq.y[left:right]
    start = left + shift
    anchor = pos - left
    z = stream[start : start + len(y)]
    if len(y) < MINIMUM or anchor < 0 or anchor + width > len(y):
        return
    if not np.all(np.isfinite(z)):
        return
    x = None
    if method == "two_stream":
        fit = product_fit(y, stream, start, anchor, width, seq.precision)
    elif method == "trend":
        x = np.arange(left, right, dtype=float)
        fit = trend_fit(y, z, x, anchor, width, seq.precision)
    elif method == "paired_trend":
        x = seq.other[left:right]
        fit = trend_fit(y, z, x, anchor, width, seq.precision)
    else:
        fit = affine_fit(y, z, anchor, width, seq.precision)
    if fit is None:
        return
    l, r, rule = fit
    # 扩展时允许接近半个刻度的误差。边缘若已脱离整段存值网格，按精度划界并保留邻格。
    # 不以是否吻合预测决定边界，不剔除段内例外，也不裁掉同一网格的端点。
    if rule["step"] and not seq.precision:
        observed = y[l:r]
        on_grid = abs(observed - transform(observed, rule["step"])) <= 8 * np.spacing(abs(observed))
        idx = np.flatnonzero(on_grid)
        if len(idx) < MINIMUM:
            return
        l, r = l + int(idx[0]), l + int(idx[-1]) + 1
    ids = np.arange(l + left, r + left)
    bound = [seq.address(pos), seq.address(pos + width - 1)]
    result = _pack(
        seq, bank, sid, start + l, ids, rule, method, attempts, bound, None if x is None else x[l:r]
    )
    if result:
        _prior_parameters(seq, l + left, *result)
    return result


def _probe_starts(y, width, graphics):
    # 固定滑窗与精度突变边缘都可提名，包含首尾。在本阶段不输入任何实验分组答案。
    end = len(y) - width
    if end < 0:
        return []
    starts = {0, end}
    if width >= 24:
        starts.update(range(0, end + 1, width // 2))
    if not graphics and end > 0:
        digits = decimal_steps(y)
        for k in range(5):
            for a, b in runs(digits <= k):
                if b - a >= width:
                    starts.update([a, b - width])
    return sorted(starts)


def _attempts(bank, signals):
    # 统一按整篇计入指纹库位置、数列长度、起点选择和额外模型的搜索代价。
    return bank.size * max(1, sum(len(s.y) for s in signals)) * 256


def _pool_limit(mode):
    return {"quick": 32, "standard": 128, "deep": 512}[mode]


def _search(signals, bank, report, limit):
    attempts = _attempts(bank, signals)
    report["search_units"] = attempts
    counts = report["counts"]
    proposals = defaultdict(list)
    sorted_groups = defaultdict(list)
    coarse_groups = defaultdict(list)
    for idx, seq in enumerate(signals):
        y = seq.y
        if seq.meta.get("ordered", True):
            pairs, missed = bank.lookup(y, limit)
            counts["fingerprints"] += len(y) - WIDTH + 1
            counts["fingerprints_skipped"] += missed
            groups = defaultdict(list)
            for sid, shift, pos in pairs:
                groups[sid, shift].append(pos)
            for (sid, shift), positions in groups.items():
                # 单个六点特征无法形成结论。允许被一处异格分割的短段参与逐格验证。
                for q in range(len(positions)):
                    if q and positions[q] - positions[q - 1] <= 5:
                        continue
                    pos = positions[q]
                    z = bank.series[sid][pos + shift : pos + shift + WIDTH]
                    u = y[pos : pos + WIDTH]
                    if len(positions) == 1:
                        ratio = (u - u.mean()) / (np.ptp(u) or 1)
                        ref = (z - z.mean()) / (np.ptp(z) or 1)
                        if np.min([np.max(abs(ratio - ref)), np.max(abs(ratio + ref))]) > 1e-4:
                            continue
                    proposals[idx].append((sid, shift, pos, WIDTH, "ordered"))
            width = 32 if len(y) >= 32 else 16 if len(y) >= 16 else 12
            for pos in _probe_starts(y, width, bool(seq.precision)):
                coarse_groups[width].append((idx, pos))
        if 12 <= len(y) <= 512:
            sorted_groups[len(y)].append(idx)
        else:
            counts["unordered_out_of_range"] += 1
    # 按数列打散保留搜索预算，未查量单列。候选在原始文件上再独立核算。
    for width, items in sorted(coarse_groups.items(), reverse=True):
        if len(items) > limit:
            counts["coarse_skipped"] += len(items) - limit
            items = [items[i] for i in np.linspace(0, len(items) - 1, limit, dtype=int)]
        counts["coarse_windows"] += len(items)
        windows = [signals[i].y[p : p + width] for i, p in items]
        for j, sid, offset, trend, corr in bank.coarse(windows, width):
            idx, pos = items[j]
            mode = "trend" if trend else "ordered"
            proposals[idx].append((sid, offset - pos, pos, width, mode))
            if width >= 24 and not trend and corr < 0.99997:
                proposals[idx].append((sid, offset - pos, pos, width, "two_stream"))
    for idx, seq in enumerate(signals):
        if seq.other is not None and seq.meta.get("ordered") and len(seq.y) >= 16:
            proposals[idx].extend(_paired(seq, bank))
    for idx, items in proposals.items():
        seen = defaultdict(list)
        if len(items) > limit:
            counts["proposal_skipped"] += len(items) - limit
        for sid, shift, pos, width, method in items[:limit]:
            existing = seen[sid, shift, method]
            if any(a <= pos and pos + width <= b for a, b in existing):
                continue
            counts["rules_checked"] += 1
            item = _candidate(signals[idx], bank, sid, shift, pos, width, method, attempts)
            if item:
                hit, _ = item
                existing.append((hit["start"] - 1 - shift, hit["end"] - shift))
                yield idx, item
    for n, ids in sorted(sorted_groups.items()):
        counts["unordered_checked"] += len(ids)
        for j, sid, start, reverse in bank.unordered([signals[i].y for i in ids]):
            seq = signals[ids[j]]
            y = seq.y
            ordered = np.argsort(y, kind="stable")
            if reverse:
                ordered = ordered[::-1]
            z = bank.series[sid][start : start + n]
            mapping = ordered[np.argsort(np.argsort(z, kind="stable"), kind="stable")]
            fit = affine_fit(y[mapping], z, 0, n, seq.precision, whole=True)
            if fit:
                item = _pack(seq, bank, sid, start, mapping, fit[2], "unordered", attempts, [])
                if item:
                    yield ids[j], item


def _paired(seq, bank):
    # 连续横坐标与响应图的配对趋势。保留绘制顺序，不允许图像排序后冒充源次序。
    n = min(len(seq.y), 32)
    x, y = seq.other[:n], seq.y[:n]
    if len(np.unique(x)) < 8 or np.std(x) == 0:
        return
    q = np.linalg.qr(np.vander((x - x.mean()) / x.std(), 4))[0]
    r = y - q @ (q.T @ y)
    if np.linalg.norm(r) < np.std(y) * 1e-7:
        return
    r = r / np.linalg.norm(r)
    for i in bank.common:
        if len(bank.series[i]) < n:
            continue
        z = np.lib.stride_tricks.sliding_window_view(bank.series[i][: n + 63], n)
        residual = z - (z @ q) @ q.T
        corr = abs(residual @ r) / np.maximum(np.linalg.norm(residual, axis=1), 1e-20)
        if np.max(corr) > 0.999:
            yield (i, int(np.argmax(corr)), 0, n, "paired_trend")


def _select(proposed):
    # 原序优先于无序，长段优先于同源子段。同一片段的多种等价解释不累加。
    by_signal = defaultdict(list)
    for idx, (hit, rows) in proposed:
        by_signal[idx].append((hit, rows))
    output = []
    for group in by_signal.values():
        group.sort(
            key=lambda item: (
                item[0]["method"] == "unordered",
                -item[0]["hits"],
                len(item[0]["rule"]),
                -item[0]["score"],
                item[0]["id"],
            )
        )
        accepted = []
        for hit, rows in group:
            coords = {r[0] for r in rows}
            if any(len(coords & prev) >= 0.75 * min(len(coords), len(prev)) for prev in accepted):
                continue
            accepted.append(coords)
            output.append((hit, rows))
    return output


def _preference(h):
    return (h["category"] == "review", h["method"] == "ordered", h["hits"], h["score"])


def _associate(hits):
    # 表格的趋势残差、图上点位与另一列同起点时须一起复核。只标联系，不推断因果。
    direct = defaultdict(list)
    for h in hits:
        if h["source"]["source"] == "table" and h["method"] == "ordered":
            direct[h["stream"], h["seed"]].append(h)
    for h in hits:
        if h["method"] not in ("trend", "paired_trend") and h["source"]["source"] == "table":
            continue
        spans = direct[h["stream"], h["seed"]]
        refs = [a for a in spans if a["start"] <= h["start"] <= h["end"] <= a["end"]]
        if refs:
            h["linked"] = [a["id"] for a in sorted(refs, key=_preference, reverse=True)]
            if h["category"] == "review":
                h["category"] = "linked_trend"


def _chains(hits):
    # 按参考流的位置排序，因此能识别同一串数分配给多列后再交换列的情况。
    grouped = defaultdict(list)
    for h in hits:
        if h["source"]["source"] == "table" and h["method"] != "unordered":
            grouped[h["stream"], h["seed"]].append(h)
    chains = []
    for (kind, seed), items in grouped.items():
        bypos = defaultdict(list)
        for h in items:
            bypos[h["start"]].append(h)
        for i in sorted(bypos):
            group = bypos[i]
            if len(group) > 1:
                chains.append(dict(type="same_position", kind=kind, seed=seed, ids=[h["id"] for h in group]))
        # 每个位置先选最长段作代表，保留所有分支的独立命中记录。
        representatives = {
            i: max(group, key=lambda h: (h["valid"], _preference(h))) for i, group in bypos.items()
        }
        nexts = {h["end"] + 1 for h in representatives.values()}
        for i in sorted(set(representatives) - nexts):
            chain = []
            while i in representatives:
                h = representatives[i]
                chain.append(h["id"])
                i = h["end"] + 1
            if len(chain) > 1:
                chains.append(dict(type="continuous", kind=kind, seed=seed, ids=chain))
    return chains


def screen(areas, figures, opt, emit, *, control_bank=None):
    mode = opt["rng_mode"]
    report = dict(
        mode=mode,
        areas=[],
        figures=[],
        gaps=[],
        counts=Counter(),
        notes=NOTES,
        hits=0,
        chains=[],
        formulas=0,
        retry=False,
        families=[],
    )
    if mode == "off":
        report["gaps"].append("本轮明确关闭随机数专项")
        return report
    signals = []
    nsignals = 0

    def collect(source, note):
        nonlocal nsignals
        counts = note["search"] = Counter()
        for seq in source:
            nsignals += 1
            counts["extracted"] += 1
            # 无次序且不在无序长度范围的轴没有任何入口，也不能占用其它轴的预算。
            ordered = seq.meta.get("ordered", True)
            unordered = 12 <= len(seq.y) <= 512
            if not (ordered or unordered):
                why = "unordered_short" if len(seq.y) < 12 else "unordered_long"
            elif len(signals) >= opt["rng_max_vectors"]:
                why = "budget"
            else:
                counts["searched"] += 1
                counts["ordered"] += int(ordered)
                counts["unordered"] += int(unordered)
                signals.append(seq)
                continue
            counts[why] += 1
            report["counts"][why] += 1
            if len(note.setdefault("skipped", [])) < 1024:
                info = seq.info()
                note["skipped"].append(dict(reason=why, **{k: info[k] for k in
                    ("sheet", "axis", "vector", "size", "family", "scope") if k in info}))
            else:
                counts["omitted_locations"] += 1

    for area in areas:
        note = area_report(area)
        report["areas"].append(note)
        try:
            collect(table_signals(area, opt["axes"], note, opt["rng_budget"]), note)
        except Exception as exc:
            note["gaps"].append(f"提取失败 {type(exc).__name__} {exc}")
            report["retry"] = True
        report["formulas"] += len(note["formulas"])
        report["gaps"].extend(f"{area.source['sheet']} {msg}" for msg in note["gaps"])
    if figures:
        from rng_figures import figure_signals

        for f in figures:
            note = dict(file=f, gaps=[], axes=0)
            report["figures"].append(note)
            try:
                if "error" in f:
                    raise ValueError(f["error"])
                collect(figure_signals(f, note), note)
            except Exception as exc:
                note["gaps"].append(f"提取失败 {type(exc).__name__} {exc}")
                report["retry"] = True
            report["gaps"].extend(f"{f['path']} {msg}" for msg in note["gaps"])
    report["counts"]["signals"] = nsignals
    report["counts"]["searched"] = len(signals)
    c = report["counts"]
    if c["unordered_short"] or c["unordered_long"]:
        report["gaps"].append(f"未进入任何检索的无序轴，少于 12 点 {c['unordered_short']} 条，"
                              f"多于 512 点 {c['unordered_long']} 条。核对图形及原表")
    if c["budget"]:
        report["gaps"].append(f"待检向量 {nsignals}，超出本轮上限 {opt['rng_max_vectors']} "
                              f"的有 {c['budget']} 条，请分区补查")
    if not signals:
        return report
    bank = control_bank if control_bank is not None else get_index(mode, dump(opt.get("rng_references", [])))
    report.update(
        families=bank.families,
        stream_count=len(bank.series),
        draws=bank.size,
        common=list(COMMON),
        unordered_depth=_pool_limit(mode),
        fingerprint_count=len(bank.keys),
    )
    try:
        from threadpoolctl import threadpool_limits

        ctx = threadpool_limits(limits=3, user_api="blas")
    except ImportError:
        ctx = nullcontext()
    with ctx:
        selected = _select(_search(signals, bank, report, opt["rng_budget"]))
    for key, count in report["counts"].items():
        if key.endswith("_skipped") and count:
            report["gaps"].append(f"{key} 有 {count} 项触限，分区或提高 rng_budget")
    hits = [h for h, _ in selected]
    _associate(hits)
    for h, rows in selected:
        emit(h, rows)
    report.update(hits=len(hits), chains=_chains(hits), categories=Counter(h["category"] for h in hits))
    return report
