"""从原件按预先给定的 y=a*x+b 复算，不搜索、不重新估计参数。"""
import argparse
import hashlib
import json
from collections import Counter
from decimal import Decimal, Inexact, localcontext
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.utils import coordinate_to_tuple, get_column_letter
from openpyxl.worksheet._reader import VALUE_TAG

from readers import _CachedParser, _MISSING, _NUMBER, read_tables


def _dump(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, default=str)


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _coord(pos):
    return get_column_letter(pos[1]) + str(pos[0])


def _line(text):
    # 坐标从 1 起，保留输入顺序和方向。
    start, _, stop = text.upper().partition(":")
    if text.endswith(":"):
        raise ValueError(f"范围缺末格 {text}")
    i, j = coordinate_to_tuple(start)
    m, n = coordinate_to_tuple(stop or start)
    if min(i, j, m, n) < 1 or max(i, m) > 1048576 or (i != m and j != n):
        raise ValueError(f"要求一维连续范围 {text}")
    dr, dc = (m > i) - (m < i), (n > j) - (n < j)
    return [(i + dr * k, j + dc * k) for k in range(abs(m - i) + abs(n - j) + 1)]


def _end(spec, defaults, base, hashes):
    obj = {"range": spec} if isinstance(spec, str) else spec
    unknown = set(obj) - {"path", "sheet", "sha256", "range", "reverse"}
    if unknown or type(obj.get("reverse", False)) is not bool:
        raise ValueError("端点字段或 reverse 标志无效")
    path = (base / obj.get("path", defaults.get("path", ""))).resolve()
    sheet = obj.get("sheet", defaults.get("sheet", path.name))
    if path not in hashes:
        hashes[path] = _sha(path)
    expected = obj.get("sha256", defaults.get("sha256"))
    if expected and expected.lower() != hashes[path]:
        raise ValueError(f"原件 SHA-256 不符 {path}")
    coords = _line(obj["range"])
    if obj.get("reverse"):
        coords.reverse()
    source = dict(path=str(path), sha256=hashes[path], sheet=sheet,
                  range=f"{_coord(coords[0])}:{_coord(coords[-1])}")
    return source, coords


class _LexicalParser(_CachedParser):
    # Excel 数值直接取 XML 中的十进制字符串，避免先转浮点再判断精确相等。
    def parse_cell(self, node):
        item = super().parse_cell(node)
        if item["data_type"] == "n":
            item["value"] = node.findtext(VALUE_TAG) or None
        return item


def _read(source, wanted):
    path, sheet = Path(source["path"]), source["sheet"]
    cells = {}
    if path.suffix.lower() not in {".xlsx", ".xlsm"}:
        table, = read_tables(path, sheets=sheet)
        if table.error:
            raise ValueError(table.error)
        h, w = table.values.shape
        for r, c in wanted:
            if 1 <= r <= h and 1 <= c <= w:
                v = table.raw[r - 1][c - 1]
                cells[r, c] = (v, type(v).__name__, None)
        return cells, h, w
    book = load_workbook(path, read_only=True, keep_links=False, data_only=True)
    h = w = 0
    try:
        ws = book[sheet]
        with ws._get_source() as stream:
            parser = _LexicalParser(stream, ws._shared_strings, data_only=True, epoch=book.epoch,
                                    date_formats=book._date_formats, timedelta_formats=book._timedelta_formats)
            for row, data in parser.parse():
                for item in data:
                    col = item["column"]
                    h, w = max(h, row), max(w, col)
                    if (row, col) not in wanted:
                        continue
                    if item["row"] != row or (row, col) in cells:
                        raise ValueError(f"{sheet} 有重复或错位坐标")
                    cells[row, col] = (item["value"], item["data_type"], item.get("formula"))
    finally:
        book.close()
    return cells, h, w


def _decimal(value):
    number = Decimal(str(value))
    if not number.is_finite() or len(number.as_tuple().digits) > 100 or abs(number.adjusted()) > 400:
        raise ValueError(f"非常规数值需另核 {value}")
    return number


def _value(cell):
    raw, kind, formula = cell
    if kind in {"b", "e", "d", "bool"} or raw is None:
        return None
    text = str(raw).strip().replace("−", "-")
    if not _NUMBER.fullmatch(text):
        return None
    # 纯整数文本前导零按编码处理，避免样本键进入实值对照。
    body = text.lstrip("+-")
    if kind not in {"n", "float", "int"} and body.isdigit() and len(body) > 1 and body.startswith("0"):
        return None
    return _decimal(text[:-1]) / 100 if text.endswith("%") else _decimal(text)


def _check(x, y, params):
    if x is None or y is None:
        return "non_numeric", {}
    a, b, atol, rtol = params
    predicted = a * x + b
    error = y - predicted
    limit = atol + rtol * abs(y)
    if x == y == 0:
        state = "shared_zero"
    elif not error:
        state = "exact"
    else:
        state = "within" if abs(error) <= limit else "mismatch"
    return state, dict(predicted=predicted, error=error, limit=limit)


def _controls(text, xs, ys, cells, params):
    # 保持原方向、长度与行距，排除任何一端覆盖目标的窗口。前缀和避免反复计算。
    line = _line(text)
    size = len(xs)
    i, j = line.index(xs[0]), line.index(ys[0])
    lag = j - i
    if lag < size or line[i:i + size] != xs or line[j:j + size] != ys:
        raise ValueError("对照范围需按同方向覆盖两段，源段在前且不交叠")
    valid, hits = [0], [0]
    for left, right in zip(line, line[lag:]):
        state, _ = _check(_value(cells[left]), _value(cells[right]), params)
        valid.append(valid[-1] + (state not in {"non_numeric", "shared_zero"}))
        hits.append(hits[-1] + (state in {"exact", "within"}))
    # 同一地点是否在目标内，等价于两段起点距离小于段长。
    eligible = 0
    complete = Counter()
    for start in range(len(line) - size - lag + 1):
        if any(abs(s - t) < size for s in (start, start + lag) for t in (i, j)):
            continue
        eligible += 1
        if valid[start + size] - valid[start] == size:
            complete[hits[start + size] - hits[start]] += 1
    return dict(range=text, lag=lag, eligible=eligible, complete=sum(complete.values()),
                histogram=dict(sorted(complete.items())), max_hits=max(complete, default=None))


def _with_neighbours(coords):
    if len(coords) == 1:
        return coords
    first, second, last = coords[0], coords[1], coords[-1]
    dr, dc = second[0] - first[0], second[1] - first[1]
    return [(first[0] - dr, first[1] - dc)] + coords + [(last[0] + dr, last[1] + dc)]


def _verify(rule, pair, base, hashes, log):
    opts = rule | pair
    role = pair["role"]
    if role not in {"discovery", "control", "holdout", "external"}:
        raise ValueError("请标明 discovery/control/holdout/external")
    if set(pair) - {"x", "y", "role", "note", "path", "sheet", "sha256", "control_range"}:
        raise ValueError("配对字段不明，参数只能在规则层定义")
    params = (_decimal(rule["a"]), _decimal(rule["b"]),
              _decimal(rule.get("atol", 0)), _decimal(rule.get("rtol", 0)))
    if min(params[2:]) < 0:
        raise ValueError("容差不得为负")
    sx, xs = _end(pair["x"], opts, base, hashes)
    sy, ys = _end(pair["y"], opts, base, hashes)
    if len(xs) != len(ys):
        raise ValueError("配对长度不等")
    same = sx["path"] == sy["path"] and sx["sheet"] == sy["sheet"]
    control = pair.get("control_range")
    if control and not same:
        raise ValueError("同距滑窗要求同文件同表")
    u, v = _with_neighbours(xs), _with_neighbours(ys)
    wanted = set(u) | (set(v) if same else set())
    if control:
        wanted.update(_line(control))
    left = _read(sx, wanted)
    right = left if same else _read(sy, set(v))
    for (cells, height, width), positions in ((left, wanted), (right, set(v))):
        for pos in positions:
            if 1 <= pos[0] <= height and 1 <= pos[1] <= width:
                cells.setdefault(pos, (None, "blank", None))
    if not set(xs) <= left[0].keys() or not set(ys) <= right[0].keys():
        raise ValueError("目标范围超出原表")
    result = dict(x=sx, y=sy, role=role, note=pair.get("note", ""), length=len(xs),
                  a=params[0], b=params[1], atol=params[2], rtol=params[3])
    if control:
        result["control"] = _controls(control, xs, ys, left[0], params)
    counts = Counter()
    maximum = maximum_hit = None
    longest = streak = 0
    details = []
    for k, (p, q) in enumerate(zip(u, v), start=int(len(u) == 1)):
        if p not in left[0] or q not in right[0]:
            continue
        lcell, rcell = left[0][p], right[0][q]
        x, y = _value(lcell), _value(rcell)
        state, calculation = _check(x, y, params)
        where = "before" if k == 0 else "after" if k > len(xs) else "target"
        detail = dict(index=k, position=where, x_cell=_coord(p), y_cell=_coord(q),
                      x_raw=lcell[0], y_raw=rcell[0], x_type=lcell[1], y_type=rcell[1],
                      x_formula=lcell[2], y_formula=rcell[2], x=x, y=y, status=state, **calculation)
        details.append(detail)
        if where != "target":
            continue
        counts[state] += 1
        counts["formula_pairs"] += bool(lcell[2] or rcell[2])
        counts["uncached_pairs"] += any(z[2] and z[0] is None for z in (lcell, rcell))
        streak = streak + 1 if state in {"exact", "within"} else 0
        longest = max(longest, streak)
        if state == "non_numeric":
            counts["both_missing"] += all(not z[2] and (z[0] is None or
                str(z[0]).strip().casefold() in _MISSING | {""}) for z in (lcell, rcell))
        elif state != "shared_zero":
            magnitude = abs(calculation["error"])
            maximum = max(maximum or Decimal(0), magnitude)
            if state != "mismatch":
                maximum_hit = max(maximum_hit or Decimal(0), magnitude)
    hits = counts["exact"] + counts["within"]
    result.update(valid=hits + counts["mismatch"], hits=hits, exact=counts["exact"],
                  within=counts["within"], mismatch=counts["mismatch"], longest=longest,
                  shared_zero=counts["shared_zero"], non_numeric=counts["non_numeric"],
                  both_missing=counts["both_missing"], max_abs_error=maximum, max_hit_error=maximum_hit,
                  formula_pairs=counts["formula_pairs"], uncached_pairs=counts["uncached_pairs"])
    for detail in details:
        log(detail)
    return result


def _intersects(s, t):
    # 只有两个文件哈希和表名都相同，才可仅凭坐标判定原格重用。
    if (s["sha256"], s["sheet"]) != (t["sha256"], t["sheet"]):
        return False
    p, q, m, n = [coordinate_to_tuple(x) for src in (s, t) for x in src["range"].split(":")]
    return all(max(min(i, j), min(u, v)) <= min(max(i, j), max(u, v))
               for i, j, u, v in zip(p, q, m, n))


def _mark_overlap(results):
    for row in results:
        if "error" in row:
            continue
        row["overlap_xy"] = _intersects(row["x"], row["y"])
        if row["role"] != "discovery":
            # 即使留出表列在发现表之前，仍按整个清单复查重复取格。
            row["overlap_discovery"] = [ref["pair"] for ref in results
                if ref["id"] == row["id"] and ref.get("role") == "discovery"
                and any(_intersects(row[a], ref[b]) for a in ("x", "y") for b in ("x", "y"))]


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("锁定清单字段重复")
    return obj


def run(plan, out):
    plan, out = Path(plan).resolve(), Path(out)
    original = plan.read_bytes()
    config = json.loads(original.decode("utf-8-sig"), parse_float=Decimal, object_pairs_hook=_unique)
    if set(config) != {"rules"}:
        raise ValueError("顶层字段应为 rules")
    rules = config["rules"]
    if not rules or any(not r.get("pairs") or not r.get("id") for r in rules):
        raise ValueError("每条规则要求 id 和非空 pairs")
    if len({r["id"] for r in rules}) != len(rules):
        raise ValueError("规则 id 重复")
    out.mkdir(parents=True, exist_ok=False)
    hashes = {}
    report = dict(plan=str(plan), sha256=hashlib.sha256(original).hexdigest(), script_sha256=_sha(Path(__file__)),
                  readers_sha256=_sha(Path(__file__).with_name("readers.py")),
                  note="角色由清单声明，独立性须另核。原格复算不检验形成方向或意图。", results=[], errors=0)
    with (out / "cells.jsonl").open("x", encoding="utf-8") as file, localcontext() as ctx:
        ctx.prec = 2200
        ctx.traps[Inexact] = True
        for rule in rules:
            for number, pair in enumerate(rule["pairs"], 1):
                tag = dict(id=rule["id"], pair=number)
                try:
                    if set(rule) - {"id", "path", "sheet", "sha256", "a", "b", "atol", "rtol", "pairs"}:
                        raise ValueError("规则有未知字段")
                    result = _verify(rule, pair, plan.parent, hashes,
                                     lambda row: file.write(_dump(tag | row) + "\n"))
                except Exception as exc:
                    result = {"error": str(exc)}
                    report["errors"] += 1
                report["results"].append(tag | result)
    # 复算期间若更换清单或源文件，已有明细也只能作未完成底稿。
    changed = set()
    for path, digest in {**hashes, plan: report["sha256"]}.items():
        try:
            if _sha(path) != digest:
                changed.add(str(path))
        except OSError:
            changed.add(str(path))
    for row in report["results"]:
        if "error" not in row and changed.intersection({str(plan), row["x"]["path"], row["y"]["path"]}):
            row["error"] = "复算期间原件或清单变动，请核版后重跑"
            report["errors"] += 1
    report["cells_sha256"] = _sha(out / "cells.jsonl")
    _mark_overlap(report["results"])
    (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("plan", type=Path)
    cli.add_argument("--out", type=Path, required=True, help="新建结果目录")
    args = cli.parse_args()
    result = run(args.plan, args.out)
    print(f"配对 {len(result['results'])} 项，未完成 {result['errors']} 项")
    raise SystemExit(2 if result["errors"] else 0)
