"""本地只读表格入口。原值、坐标、公式与用于搜索的浮点数组分开保留。"""
from __future__ import annotations

import csv
import gzip
import io
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, time, timedelta
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from openpyxl.cell.read_only import ReadOnlyCell
from openpyxl.formula.tokenizer import TokenizerError
from openpyxl.formula.translate import Translator, TranslatorError
from openpyxl.utils import get_column_letter
from openpyxl.worksheet._reader import FORMULA_TAG, WorkSheetParser


@dataclass
class Table:
    name: str
    values: np.ndarray
    raw: list[list]
    formulas: dict[tuple[int, int], str]
    info: dict
    error: str = ""


def _a1(row, col):
    return f"{get_column_letter(col + 1)}{row + 1}"


def _error(name, error, **info):
    # 失败表与确实没有单元格的空表分别登记。
    return Table(name, np.empty((0, 0), dtype=float), [], {}, info, str(error) or type(error).__name__)


def _check_size(height, width, limit):
    # 大小按保留坐标后的矩形计算，防止稀疏远端格触发巨额分配。
    if height * max(width, 1) > limit:
        raise ValueError(f"{height} 行 × {width} 列超出 {limit} 格上限，需分块复查")


_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?%?")
_MISSING = {"na", "n/a", "nan", "none", "null", "unknown", "nd", "n.d.", "-", ".", "未检出", "缺失"}


def _parse_text(text):
    # 只接纳明确十进制和科学计数，逗号分隔、比较符与单位不自行猜测。
    stripped = text.strip().replace("−", "-")
    if not stripped:
        return "blank", None
    if stripped.casefold() in _MISSING:
        return "missing_codes", None
    if not _NUMBER.fullmatch(stripped):
        return "text", None
    if re.fullmatch(r"[+-]?0[0-9]+", stripped):
        return "padded_ids", None
    value = float(stripped.removesuffix("%"))
    # 极小实值若转浮点后下溢为零，不能拿零参与复制或缺失模式比对。
    if value == 0 and re.search("[1-9]", stripped.lower().partition("e")[0]):
        return "precision_excluded", None
    if not math.isfinite(value) or abs(value) >= 2**53:
        return "precision_excluded", None
    if stripped.endswith("%"):
        if value and value / 100 == 0:
            return "precision_excluded", None
        return "percent_text", value / 100
    return "text_numbers", value


def _finish(name, raw, formulas, info, limit):
    """留住原行列，数值投影中缺失、布尔、日期、编码和不明文本均置 NaN。"""
    height = len(raw)
    width = max(map(len, raw), default=0)
    _check_size(height, width, limit)
    values = np.full((height, width), np.nan, dtype=float)
    counts = Counter()
    examples = {}
    for r, row in enumerate(raw):
        row.extend([None] * (width - len(row)))
        for c, item in enumerate(row):
            if item is None:
                counts["blank"] += 1
                continue
            if isinstance(item, bool):
                kind = "boolean"
            elif isinstance(item, (int, float)):
                if abs(item) < 2**53:
                    values[r, c] = item
                    counts["numbers"] += 1
                    continue
                kind = "precision_excluded"
            elif isinstance(item, (date, time, timedelta)):
                # 日期保留为可读键，不让 Excel 序列号冒充实验值。
                row[c] = str(item)
                kind = "date"
            else:
                kind, number = _parse_text(item)
                if number is not None:
                    values[r, c] = number
            counts[kind] += 1
            if counts[kind] <= 5:
                examples.setdefault(kind, []).append(_a1(r, c))
    uncached = [(r, c) for r, c in formulas if raw[r][c] is None]
    info.update(rows=height, cols=width, counts=dict(counts), examples=examples,
                numeric=int(np.isfinite(values).sum()), formulas=len(formulas),
                uncached_formulas=len(uncached), uncached_examples=[_a1(*k) for k in uncached[:5]])
    return Table(name, values, raw, formulas, info)


def _text_table(path, limit, compressed):
    # 以 CSV 逻辑记录编号，包括表头和空行。保留带引号的换行和原始空白。
    opener = gzip.open if compressed else open
    with opener(path, "rb") as stream:
        prefix = stream.read(4)
    encodings = ["utf-16"] if prefix.startswith((b"\xff\xfe", b"\xfe\xff")) else ["utf-8-sig", "gb18030"]
    ext = Path(path.stem).suffix if compressed else path.suffix
    delimiter = "\t" if ext.lower() == ".tsv" else ","
    for encoding in encodings:
        raw = []
        width = 0
        try:
            with opener(path, "rt", encoding=encoding, newline="") as stream:
                for row in csv.reader(stream, delimiter=delimiter, strict=True):
                    if any("\0" in field for field in row):
                        raise ValueError("包含 NUL，需核对文本编码和文件格式")
                    width = max(width, len(row))
                    _check_size(len(raw) + 1, width, limit)
                    raw.append(row)
        except UnicodeDecodeError:
            if encoding == encodings[-1]:
                raise
            continue
        info = dict(encoding=encoding, delimiter=delimiter, compressed=compressed, sheets=[path.name],
                    ragged_rows=sum(len(row) < width for row in raw))
        return _finish(path.name, raw, {}, info, limit)


class _CachedParser(WorkSheetParser):
    """在 openpyxl 3.1 的只读解析器上同时取公式和存档缓存，避免两个视图错行。"""

    def parse_cell(self, element):
        cell = super().parse_cell(element)
        if element.find(FORMULA_TAG) is not None:
            formula = self.parse_formula(element)
            # 数组公式有 text，模拟运算表等特殊公式仅标明类型。
            cell["formula"] = (formula if isinstance(formula, str)
                               else getattr(formula, "text", None) or f"<{type(formula).__name__}>")
        return cell


def _xlsx_table(sheet, limit, info):
    book = sheet.parent
    declared = (sheet.max_row or 0, sheet.max_column or 0)
    info.update(state=sheet.sheet_state, hidden=sheet.sheet_state != "visible",
                declared_shape=list(declared), cache_note="公式仅读存档缓存，未执行或重算")
    # 忽略错误的 dimension 边界，逐行校验实存坐标。明显超大的工作表先分流。
    xml_bytes = book._archive.getinfo(sheet._worksheet_path).file_size
    if xml_bytes > 16 * limit and declared[0] * declared[1] > limit:
        _check_size(*declared, limit)
    raw, formulas, formats = [], {}, {}
    width = 0
    errors = 0
    with sheet._get_source() as source:
        parser = _CachedParser(source, sheet._shared_strings, data_only=True, epoch=book.epoch,
                               date_formats=book._date_formats, timedelta_formats=book._timedelta_formats)
        for row_number, cells in parser.parse():
            if not cells:
                continue
            if row_number <= len(raw):
                raise ValueError(f"第 {row_number} 行重复或失序")
            last = max(cell["column"] for cell in cells)
            width = max(width, last)
            _check_size(row_number, width, limit)
            raw.extend([] for _ in range(len(raw), row_number - 1))
            row = [None] * last
            seen = set()
            for cell in cells:
                col = cell["column"]
                if col in seen or col < 1 or cell["row"] != row_number:
                    raise ValueError(f"第 {row_number} 行有重复或错位坐标")
                seen.add(col)
                row[col - 1] = cell["value"]
                if cell["data_type"] == "e":
                    errors += 1
                if "formula" in cell:
                    formulas[row_number - 1, col - 1] = cell["formula"]
                style = cell["style_id"]
                if style not in formats:
                    ref = ReadOnlyCell(sheet, row_number, col, None, style_id=style)
                    formats[style] = {"example": ref.coordinate, "format": ref.number_format}
            raw.append(row)
    hidden = ("1", "true", "True")
    info.update(cell_errors=errors, formats=list(formats.values()),
                hidden_rows=sum(row.get("hidden") in hidden for row in parser.row_dimensions.values()),
                hidden_columns=sum(int(col["max"]) - int(col["min"]) + 1
                                   for col in parser.column_dimensions.values() if col.get("hidden") in hidden))
    return _finish(sheet.title, raw, formulas, info, limit)


def _xls_table(book, index, limit, info):
    import xlrd

    sheet = book.sheet_by_index(index)
    _check_size(sheet.nrows, sheet.ncols, limit)
    info.update(hidden=bool(sheet.visibility), cache_note="xls 只可读缓存，公式位置、公式文本及缺缓存数未知",
                hidden_rows=sum(bool(row.hidden) for row in sheet.rowinfo_map.values()),
                hidden_columns=sum(bool(col.hidden) for col in sheet.colinfo_map.values()))
    raw = []
    for r in range(sheet.nrows):
        row = []
        for cell in sheet.row(r):
            value = cell.value
            if cell.ctype in (xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_BLANK):
                value = None
            elif cell.ctype == xlrd.XL_CELL_BOOLEAN:
                value = bool(value)
            elif cell.ctype == xlrd.XL_CELL_DATE:
                value = xlrd.xldate_as_datetime(value, book.datemode)
            elif cell.ctype == xlrd.XL_CELL_ERROR:
                value = xlrd.error_text_from_code.get(value, "#ERROR")
            row.append(value)
        raw.append(row)
    table = _finish(sheet.name, raw, {}, info, limit)
    info.update(formulas=None, uncached_formulas=None)
    return table


def read_tables(path, *, max_cells=2_000_000, sheets=None):
    """按源顺序逐表读取，sheets 精确匹配名称。每一处未读取均返回带 error 的空表。"""
    path = Path(path)
    ext = path.suffix.lower()
    selected = None if sheets is None else ({sheets} if isinstance(sheets, str) else set(sheets))
    found = set()
    names = []
    try:
        if max_cells < 1:
            raise ValueError("max_cells 必须是正整数")
        if selected == set():
            raise ValueError("筛选表名不能为空列表")
        if ext in {".xlsx", ".xlsm", ".xls"}:
            legacy = ext == ".xls"
            if legacy:
                import xlrd
                legacy_log = io.StringIO()
                book = xlrd.open_workbook(str(path), on_demand=True, ragged_rows=True,
                                          formatting_info=True, logfile=legacy_log)
            else:
                book = load_workbook(path, read_only=True, data_only=True, keep_links=False)
            try:
                names = book.sheet_names() if legacy else [ws.title for ws in book.worksheets]
                if not names:
                    yield _error(path.name, "工作簿不含数据工作表")
                for index, name in enumerate(names):
                    if selected is not None and name not in selected:
                        continue
                    found.add(name)
                    info = {"format": ext[1:], "sheets": names}
                    try:
                        if legacy:
                            table = _xls_table(book, index, max_cells, info)
                            if legacy_log.tell():
                                info["xls_notes"] = legacy_log.getvalue().splitlines()[:5]
                            yield table
                        else:
                            yield _xlsx_table(book[name], max_cells, info)
                    except Exception as exc:
                        # 单表失败仍要继续其余工作表。
                        yield _error(name, exc, **info)
                    finally:
                        if legacy and book.sheet_loaded(index):
                            book.unload_sheet(index)
            finally:
                if legacy:
                    book.release_resources()
                else:
                    book.close()
        elif path.name.lower().endswith((".csv", ".tsv", ".csv.gz", ".tsv.gz")):
            names = [path.name]
            if selected is None or path.name in selected:
                found.add(path.name)
                yield _text_table(path, max_cells, ext == ".gz")
        else:
            raise ValueError("不支持此文件格式，请核原件后另行解析")
        for name in sorted((selected or set()) - found):
            yield _error(name, "指定工作表不存在", sheets=names)
    except Exception as exc:
        yield _error(path.name, exc, sheets=names)


def _formula_gaps(table):
    # 查相邻同类公式间 1 至 8 个连续常量，兼顾整段粘贴及绝对引用。
    tested = 0
    gaps = []
    height, width = table.values.shape
    for (r, c), formula in table.formulas.items():
        for dr, dc in ((1, 0), (0, 1)):
            run = []
            i, j = r + dr, c + dc
            while i < height and j < width and (i, j) not in table.formulas:
                if len(run) == 8 or not np.isfinite(table.values[i, j]):
                    break
                run.append((i, j))
                i, j = i + dr, j + dc
            if not run or (i, j) not in table.formulas:
                continue
            tested += len(run)
            other = table.formulas[i, j]
            if not formula.startswith("=") or not other.startswith("="):
                continue
            for mid in run:
                where = _a1(*mid)
                try:
                    left = Translator(formula, origin=_a1(r, c)).translate_formula(where)
                    right = Translator(other, origin=_a1(i, j)).translate_formula(where)
                except (ValueError, IndexError, TypeError, TranslatorError, TokenizerError):
                    continue
                if left == right and left != "=":
                    gaps.append(dict(kind="formula_gap", location=where, expected=left,
                                     neighbours=[_a1(r, c), _a1(i, j)], value=table.raw[mid[0]][mid[1]],
                                     run_length=len(run),
                                     reason="两侧公式平移后一致，中间为数值常量。核对原定义与计算结果"))
    for gap in gaps:
        gap["tested"] = tested
    return gaps


def profile(table):
    """低优先级线索，不作显著性检验。末位取底层值可共同表示的最小小数位数。"""
    clues = _formula_gaps(table)
    if table.error or len(table.raw) < 50:
        return clues
    for c, column in enumerate(table.values.T):
        # 排除共同零和低信息分类编码，分母只包括能按同一精度表示的非零实值。
        rows = np.flatnonzero(np.isfinite(column) & (column != 0))
        if len(rows) < 50:
            continue
        data = np.abs(column[rows])
        for digits in range(9):
            scaled = data * 10**digits
            valid = (scaled >= .5) & (scaled < 1e10) & (np.abs(scaled - np.rint(scaled)) <= 1e-6)
            if valid.sum() >= .98 * len(data):
                break
        else:
            continue
        units = np.rint(scaled[valid]).astype(np.int64)
        if len(units) < 50 or len(np.unique(units)) < 20:
            continue
        counts = np.bincount(units % 10, minlength=10)
        digit = int(np.argmax(counts))
        if counts[digit] < .35 * len(units):
            continue
        matched = rows[valid][units % 10 == digit]
        clues.append(dict(kind="digit_heap", location=f"{_a1(rows[0], c)}:{_a1(rows[-1], c)}",
                          n=len(units), nonzero=len(rows), digits=digits, digit=digit,
                          hits=int(counts[digit]), counts=counts.tolist(),
                          examples=[_a1(i, c) for i in matched[:5]],
                          reason="同一精度下末位集中，先核字段含义、仪器步长、舍入和填补"))
    return clues
