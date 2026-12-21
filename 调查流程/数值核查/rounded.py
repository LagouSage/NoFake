"""已对齐的原值 X 与按固定步长舍入的 Y，核查共同加数或倍数。"""
import argparse
import hashlib
import json
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

from verify import _coord, _decimal, _dump, _end, _intersects, _read, _sha, _unique, _value


def interval(kind, x, y, step):
    """输入有理数。缺失和共同零不定参。倍数关系中零源值也无法定参。"""
    if x is None or y is None or x == y == 0:
        return None
    half = step / 2
    if kind == "shift":
        return y - x - half, y - x + half
    if x != 0:
        # 负数作除数时区间方向翻转。
        return tuple(sorted(((y - half) / x, (y + half) / x)))
    return None


def solve(bounds):
    """按端点次序求开区间最大覆盖。两侧端点同时算入只给出上界。"""
    starts, ends = Counter(), Counter()
    for bound in bounds:
        if bound is not None:
            starts[bound[0]] += 1
            ends[bound[1]] += 1
    if not starts:
        raise ValueError("没有可定参的实值对")
    points = sorted(starts.keys() | ends.keys())
    active = best = upper = 0
    regions, ties = [], []
    for i, t in enumerate(points):
        # 在端点 t 上同时纳入恰好开始、恰好结束的区间。
        closed = active + starts[t]
        if closed > upper:
            upper, ties = closed, []
        if closed == upper:
            ties.append(t)
        # 在 t 右侧的开区间内，恰好结束的区间已不再支持。
        active = closed - ends[t]
        if active > best:
            best, regions = active, []
        if active == best:
            regions.append((t, points[i + 1]))
    # 并列时固定取最宽区间。若宽度也一样，按端点升序取首个。
    lo, hi = max(regions, key=lambda span: span[1] - span[0])
    return dict(votes=sum(starts.values()), max_open=best, open_intervals=regions,
                closed_upper=upper, boundary_optima=ties if upper > best else [],
                selected=(lo, hi), coefficient=(lo + hi) / 2)


def _preview(value):
    # 仅便于阅读，区间判定始终使用精确分数。
    with localcontext(prec=18):
        return str(Decimal(value.numerator) / Decimal(value.denominator))


def _read_pair(rule, pair, base, hashes, discovery):
    if set(pair) - {"role", "path", "sheet", "sha256", "x", "y", "note"}:
        raise ValueError("配对字段不明，kind 与 step 仅在规则层给定")
    if pair["role"] not in {"discovery", "holdout", "control", "external"}:
        raise ValueError("未知配对角色")
    sx, xs = _end(pair["x"], rule | pair, base, hashes)
    sy, ys = _end(pair["y"], rule | pair, base, hashes)
    if len(xs) != len(ys):
        raise ValueError("配对长度不等")

    def identity(src):
        # 同一文本文件另存后表名可能变化，按文件哈希和坐标识别重复取格。
        if Path(src["path"]).suffix.lower() == ".xls":
            raise ValueError("xls 底层十进制字串不可得")
        if Path(src["path"]).suffix.lower() in {".xlsx", ".xlsm"}:
            return src
        return src | {"sheet": ""}

    overlap = _intersects(identity(sx), identity(sy))
    if any(_intersects(identity(s), identity(t)) for s in (sx, sy) for t in discovery):
        raise ValueError("核对组与定参组重用原格")
    same = (sx["path"], sx["sheet"]) == (sy["path"], sy["sheet"])
    left = _read(sx, set(xs + ys if same else xs))
    right = left if same else _read(sy, set(ys))

    def cell(data, pos):
        cells, height, width = data
        if pos[0] > height or pos[1] > width:
            raise ValueError(f"{_coord(pos)} 超出原表")
        return cells.get(pos, (None, "blank", None))

    rows = []
    for p, q in zip(xs, ys):
        cx, cy = cell(left, p), cell(right, q)
        rows.append(dict(x_cell=_coord(p), y_cell=_coord(q), x_raw=cx[0], y_raw=cy[0],
                         x_type=cx[1], y_type=cy[1], x_formula=cx[2], y_formula=cy[2],
                         x=_value(cx), y=_value(cy)))
    return sx, sy, rows, overlap


def _check(rule, pair, base, hashes, fit, discovery, tag, file):
    try:
        sx, sy, rows, overlap = _read_pair(rule, pair, base, hashes, discovery)
    except OSError as exc:
        raise ValueError(f"原件读取失败 {exc}") from exc
    kind, step = rule["kind"], Fraction(_decimal(rule["step"]))
    if kind not in {"shift", "scale"} or step <= 0:
        raise ValueError("kind 填 shift 或 scale，step 需为正数")
    result = dict(x=sx, y=sy, kind=kind, step=step, length=len(rows),
                  overlap_xy=overlap, note=pair.get("note", ""))
    values = [(None if r["x"] is None else Fraction(r["x"]),
               None if r["y"] is None else Fraction(r["y"])) for r in rows]
    # 假定目标存值本身已量化。不替原表再舍入一次或挑掉不合步长的行。
    off_grid = [r["y_cell"] for r, (_, y) in zip(rows, values) if y is not None and y % step]
    if off_grid:
        result.update(error="目标存值非步长整数倍，未采用此配对", off_grid=off_grid)
    elif pair["role"] == "discovery":
        bounds = [interval(kind, x, y, step) for x, y in values]
        for row, bound in zip(rows, bounds):
            row["open_interval"] = bound
        if any(bounds):
            fit.update(solve(bounds))
            fit.update(kind=kind, step=step, decimal=_preview(fit["coefficient"]))
            discovery.extend((sx, sy))
        else:
            result["error"] = "没有可定参的实值对"

    coefficient = None if "error" in result else fit["coefficient"]
    counts = Counter()
    hit_x, hit_y = set(), set()
    for i, (row, (x, y)) in enumerate(zip(rows, values), 1):
        if y is not None and y % step:
            state = "off_grid"
        elif x is None or y is None:
            state = "non_numeric"
        elif x == y == 0:
            state = "shared_zero"
        elif coefficient is None:
            state = "not_checked"
        else:
            predicted = x + coefficient if kind == "shift" else x * coefficient
            error = y - predicted
            if not error:
                state = "exact"
            elif abs(error) * 2 < step:
                state = "rounded"
            elif abs(error) * 2 == step:
                state = "boundary"
            else:
                state = "mismatch"
            if state in ("exact", "rounded"):
                hit_x.add(x)
                hit_y.add(y)
            row.update(predicted=predicted, error=error, predicted_decimal=_preview(predicted))
        counts[state] += 1
        counts["zero_x"] += x == 0
        counts["zero_y"] += y == 0
        counts["uncached_pairs"] += any(row[s + "_formula"] and row[s] is None for s in ("x", "y"))
        file.write(_dump(tag | row | dict(index=i, status=state)) + "\n")
    hits = counts["exact"] + counts["rounded"]
    valid = hits + counts["boundary"] + counts["mismatch"]
    result.update(valid=valid, hits=hits, coefficient=coefficient, distinct_hit_x=len(hit_x),
                  distinct_hit_y=len(hit_y),
                  **{s: counts[s] for s in ("exact", "rounded", "mismatch", "boundary", "non_numeric",
                                            "shared_zero", "zero_x", "zero_y", "uncached_pairs")})
    if not valid and "error" not in result:
        result["error"] = "没有可核对的实值对"
    return result


def run(plan, out):
    plan, out = Path(plan).resolve(), Path(out)
    original = plan.read_bytes()
    cfg = json.loads(original.decode("utf-8-sig"), object_pairs_hook=_unique, parse_float=Decimal)
    if set(cfg) != {"rules"} or not cfg["rules"]:
        raise ValueError("顶层要求非空 rules")
    rules = cfg["rules"]
    if len({r["id"] for r in rules}) != len(rules):
        raise ValueError("规则 id 重复")
    for r in rules:
        if set(r) - {"id", "kind", "step", "pairs", "path", "sheet", "sha256"}:
            raise ValueError("未知规则字段")
        if not isinstance(r["id"], str) or not r["id"] or sum(p["role"] == "discovery" for p in r["pairs"]) != 1:
            raise ValueError("每条规则要求非空文本 id 和一个 discovery 配对")
    out.mkdir(parents=True, exist_ok=False)
    hashes = {plan: hashlib.sha256(original).hexdigest()}
    report = dict(plan=str(plan), sha256=hashes[plan], fits={}, results=[], errors=0,
                  scripts={s: _sha(Path(__file__).with_name(s)) for s in ("rounded.py", "verify.py", "readers.py")},
                  note="探索性舍入可行区间。独立性、精度依据及形成方向须另核。")
    with (out / "cells.jsonl").open("x", encoding="utf-8") as file, localcontext(prec=250):
        for rule in rules:
            fit, discovery = {}, []
            # 即使清单把核对组写在前面，程序也只用定参范围选系数。
            pairs = sorted(enumerate(rule["pairs"], 1), key=lambda p: p[1]["role"] != "discovery")
            for number, pair in pairs:
                tag = dict(id=rule["id"], pair=number, role=pair["role"])
                try:
                    if pair["role"] != "discovery" and not fit:
                        raise ValueError("定参未完成，核对组未运行")
                    result = _check(rule, pair, plan.parent, hashes, fit, discovery, tag, file)
                except OSError:
                    raise
                except Exception as exc:
                    result = {"error": str(exc)}
                report["results"].append(tag | result)
                if "error" in result:
                    report["errors"] += 1
                    if pair["role"] == "discovery":
                        fit.clear()
                elif pair["role"] == "discovery":
                    report["fits"][rule["id"]] = fit
    report["changed"] = [str(p) for p, digest in hashes.items() if not p.is_file() or _sha(p) != digest]
    if report["changed"]:
        report["errors"] += 1
        report["error"] = "复算期间文件变化，本轮结果全部作废"
    report["cells_sha256"] = _sha(out / "cells.jsonl")
    (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, default=str, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("plan", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    summary = run(args.plan, args.out)
    print(f"定参 {len(summary['fits'])} 项，错误 {summary['errors']} 项")
    raise SystemExit(2 if summary["errors"] else 0)
