"""只在静态原值工作簿的副本中标候选。恢复 XML 原数并缓存新增公式，不运行外部内容。"""

from __future__ import annotations

import io
import json
import math
import re
import zipfile
from collections import defaultdict
from pathlib import Path

from lxml import etree
from openpyxl import load_workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter as letter

from inputs import sha
from rng_review import equation

TAG = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
INK = "183750"
PALE = "E4F3F0"
WARN = "FFDED1"
HEADING = "D8E7F0"


def _color(code):
    return PatternFill("solid", fgColor=code)


def _comment(text):
    obj = Comment(text, "数值核查")
    obj.width = 360
    obj.height = 122
    return obj


def _formula(rule, z, w, x):
    raw = f"({rule['a']:.17g})+({rule['b']:.17g})*{z}"
    if "g" in rule:
        raw = f"({raw})*(1+({rule['g']:.17g})*{w})"
    for k, c in enumerate(rule.get("poly", []), 1):
        if c:
            raw += f"+({c:.17g})*{x}^{k}"
    if rule["step"]:
        raw = f"ROUND({raw},{-int(round(math.log10(rule['step'])))})"
    return "=" + raw


def _mark(sheet, records):
    # 横向窄表在原数右边加复算区，宽表在下方。保留原行号、列号和未命中区。
    rows, cols = sheet.max_row, sheet.max_column
    if any(cell.data_type == "f" or cell.hyperlink is not None for cell in sheet._cells.values()):
        raise ValueError("涉及公式或链接，仅输出逐格 TSV，避免改变缓存和外部引用")
    if rows * cols > 2_000_000:
        raise ValueError("原始区过大，请使用逐格 TSV")
    for cell in list(sheet._cells.values()):
        if cell.data_type == "n" and cell.value is not None:
            key = letter(cell.column)
            dimension = sheet.column_dimensions[key]
            if dimension.width and dimension.width < 13:
                dimension.width = 13
    rowsorted = sorted(
        records, key=lambda item: (sheet[item["hit"]["first"]].row, sheet[item["hit"]["first"]].column)
    )
    first = sheet[rowsorted[0]["hit"]["first"]]
    parallel = (
        cols <= 9
        and len(records) <= 4
        and all(r["hit"]["source"]["axis"] == "col" and r["hit"]["method"] != "unordered" for r in records)
    )
    start = cols + 2 if cols <= 9 else 1
    cursor = 1 if cols <= 9 else rows + 3
    if (not parallel and cursor + sum(h["valid"] + 4 for h in records) > 1_048_576) or rows + 3 > 1_048_576:
        raise ValueError("复算区过长，改用逐格 TSV")
    if cols <= 9:
        sheet.column_dimensions[letter(cols + 1)].width = 3
    cache = {}
    for idx, record in enumerate(rowsorted):
        hit = record["hit"]
        if parallel:
            cursor = max(1, sheet[hit["first"]].row - 3)
            start = cols + 2 + 10 * idx
            sheet.column_dimensions[letter(start - 1)].width = 3
        for j, width in enumerate((12, 13, 18, 18, 16, 18, 18, 17, 12)):
            dim = sheet.column_dimensions[letter(start + j)]
            dim.width = max(width, dim.width or 0)
        legend = f"{hit['first']}–{hit['last']}   {hit['hits']}/{hit['valid']}   {hit['stream']}   种子 {hit['seed']}   {hit['id']}"
        for j, (text, bg) in enumerate(
            [
                (legend, INK),
                ("候选复算    " + equation(hit["rule"]) + "    ·    浅青吻合    浅橙例外", HEADING),
            ]
        ):
            sheet.merge_cells(
                start_row=cursor + j, end_row=cursor + j, start_column=start, end_column=start + 8
            )
            c = sheet.cell(cursor + j, start, text)
            c.font = Font(name="Microsoft YaHei", size=10, bold=not j, color="FFFFFF" if not j else INK)
            c.fill = _color(bg)
            c.alignment = Alignment(vertical="center", wrap_text=True, indent=1)
            sheet.row_dimensions[c.row].height = 24 if not j else 34
        for j, title in enumerate(
            ("原格", "抽取序号", "参考 Z", "第二段 W", "趋势 X", "原值", "预测值", "原值减预测", "状态")
        ):
            c = sheet.cell(cursor + 2, start + j, title)
            c.fill = _color("EAF0F5")
            c.font = Font(name="Microsoft YaHei", bold=True, color=INK, size=10)
        cursor += 3
        for values in record["rows"]:
            coord, y, rank, z, raw, pred, err, status, w, x, other, token = values
            match = status == "match"
            shade = PALE if match else WARN
            state = "吻合" if match else "例外"
            src = sheet[coord]
            src.fill = _color(shade)
            note = (
                f"{hit['id']}　{state}。种子 {hit['seed']}，第 {rank} 项"
                + (f"，W 第 {rank + hit['rule']['gap']} 项" if w is not None else "")
                + f"，预测 {pred:.13g}，差 {err:.4g}。\n{equation(hit['rule'])}\n复算见 {letter(start)}{cursor}。"
            )
            if src.comment:
                note += "\n" + src.comment.text
            src.comment = _comment(note[:32000])
            a, b, c, d, e, f, g, h, i = [letter(start + j) + str(cursor) for j in range(9)]
            for addr, value in ((a, coord), (b, rank), (c, z), (d, w), (e, x)):
                if value is not None:
                    sheet[addr] = value
            status_formula = f'=IF(ABS({h})<={hit["tol"]:.17g},"吻合","例外")'
            for addr, expr, val in (
                (f, "=" + coord, y),
                (g, _formula(hit["rule"], c, d, e), pred),
                (h, f"={f}-{g}", err),
                (i, status_formula, state),
            ):
                sheet[addr] = expr
                cache[addr] = str(val)
            for addr in (a, b, c, d, e, f, g, h, i):
                cell = sheet[addr]
                cell.font = Font(name="Arial", size=10, color=INK, bold=addr == i)
                cell.fill = _color(
                    shade if addr in (a, i) or not match else ("F5F8FA" if cursor % 2 else "FFFFFF")
                )
                if addr in (c, d, e, f, g):
                    cell.number_format = "0.0000000000"
                elif addr == h:
                    cell.number_format = "0.000E+00"
            cursor += 1
        cursor += 1
    sheet.sheet_view.zoomScale = 75
    sheet.sheet_view.topLeftCell = letter(max(1, first.column - 3) if cols > 9 else 1) + str(
        max(1, first.row - 3) if parallel else 1
    )
    sheet.sheet_state = "visible"
    if sheet.sheet_view.selection:
        sel = sheet.sheet_view.selection[-1]
        sel.activeCell = first.coordinate
        sel.sqref = first.coordinate
    return cache


def _stored_values(path):
    """Excel XML 直接保留原数值字符串，避免重新序列化导致小数末位变化。"""
    with load_stream(path) as book, zipfile.ZipFile(path) as source:
        for sheet in book.worksheets:
            yield sheet.title, source.read(sheet._worksheet_path)


def load_stream(path):
    from contextlib import closing

    return closing(load_workbook(path, read_only=True, data_only=True, keep_links=False))


def _preserve(path, tmp, dst, cache):
    original = {name: data for name, data in _stored_values(path) if name in cache}
    names = list(cache)
    with zipfile.ZipFile(tmp) as src, zipfile.ZipFile(dst, "x", compression=zipfile.ZIP_DEFLATED) as target:
        for item in src.infolist():
            data = src.read(item)
            match = re.fullmatch(r"xl/worksheets/sheet(\d+).xml", item.filename)
            if match:
                name = names[int(match[1]) - 1]
                root = etree.fromstring(data)
                parsed = etree.fromstring(
                    original[name], etree.XMLParser(resolve_entities=False, no_network=True)
                )
                orig = {
                    c.get("r"): c.findtext(TAG + "v")
                    for c in parsed.iter(TAG + "c")
                    if c.get("t", "n") == "n" and c.findtext(TAG + "v") is not None
                }
                for c in root.iter(TAG + "c"):
                    key = c.get("r")
                    value = cache[name].get(key, orig.get(key))
                    if value is not None:
                        if key in cache[name] and value in ("吻合", "例外"):
                            c.set("t", "str")
                        tag = c.find(TAG + "v")
                        if tag is None:
                            tag = etree.SubElement(c, TAG + "v")
                        tag.text = value
                data = etree.tostring(root, encoding="utf-8")
            target.writestr(item, data)


def annotate_files(verified, directory):
    groups = defaultdict(lambda: defaultdict(list))
    for record in verified:
        src = record["hit"]["source"]
        if src["source"] == "table" and record["agreement"]:
            groups[src["path"]][src["sheet"]].append(record)
    log = []
    for number, (path, group) in enumerate(groups.items(), 1):
        source = next(iter(group.values()))[0]["hit"]["source"]
        if sha(path) != source["sha256"]:
            raise ValueError("原表版本已变")
        if Path(path).suffix.lower() != ".xlsx":
            log.append(dict(source=path, reason="非静态 xlsx，保留逐格 TSV"))
            continue
        name = re.sub(r'[\\/:*?"<>|]', "_", source["paper"])[:32]
        dest = directory / f"{number:02}_{name}_原格核对.xlsx"
        book = None
        try:
            book = load_workbook(path, keep_links=True)
            if book._external_links:
                raise ValueError("含外部链接，仅交逐格 TSV")
            cache = {}
            for ws in list(book):
                if ws.title not in group:
                    book.remove(ws)
                    continue
                cache[ws.title] = _mark(ws, group[ws.title])
            book.active = 0
            for idx, ws in enumerate(book.worksheets):
                ws.sheet_view.tabSelected = idx == 0
            if book.views:
                book.views[0].firstSheet = 0
            book.calculation.fullCalcOnLoad = False
            tmp = io.BytesIO()
            book.save(tmp)
            _preserve(path, tmp, dest, cache)
            log.append(
                dict(
                    source=path,
                    sha256=sha(path),
                    output=dest.name,
                    output_sha256=sha(dest),
                    sheets=list(cache),
                )
            )
        except (ValueError, TypeError, OSError, KeyError, AttributeError, zipfile.BadZipFile) as err:
            log.append(dict(source=path, reason=str(err)))
        finally:
            if book is not None:
                book.close()
    (directory / "标注清单.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf8")
