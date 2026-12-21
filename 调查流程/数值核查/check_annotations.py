"""复核 NoFake 生成的原格标注副本。可选用独立、只读 Excel 实例核算缓存和显示状态。"""

import argparse
import json
import math
import re
import zipfile
from pathlib import Path

from lxml import etree
from openpyxl import load_workbook

from inputs import sha
from rng_workbook import PALE, TAG, WARN, _stored_values


def _number_map(content):
    parsed = etree.fromstring(content, etree.XMLParser(resolve_entities=False, no_network=True))
    return {
        c.get("r"): c.findtext(TAG + "v")
        for c in parsed.iter(TAG + "c")
        if c.get("t", "n") == "n" and c.findtext(TAG + "v") is not None
    }


def check_files(directory, excel=None):
    if not __debug__:
        raise RuntimeError("核对工作簿时请使用未启用 -O 的 Python 解释器")
    data = json.loads((directory / "标注清单.json").read_text(encoding="utf8"))
    summary = json.loads((directory / "原件复算.json").read_text(encoding="utf8"))
    results = []
    for item in data:
        if "output" not in item:
            continue
        path = directory / item["output"]
        source = Path(item["source"])
        assert sha(source) == item["sha256"] and sha(path) == item["output_sha256"]
        expected = {s: _number_map(c) for s, c in _stored_values(source) if s in item["sheets"]}
        observed = {s: _number_map(c) for s, c in _stored_values(path)}
        assert set(expected) == set(observed)
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
        book = load_workbook(path)
        cached = load_workbook(path, data_only=True)
        assert book.sheetnames == item["sheets"]
        assert not book._external_links
        # 只允许本工具新建的引用、算术、ROUND、ABS 和 IF，避免调用外部函数。
        for ws in book.worksheets:
            for cell in ws._cells.values():
                if cell.data_type == "f":
                    assert not re.search(r"[\[\]!:;|@]", cell.value)
                    assert all(f in {"ROUND", "ABS", "IF"} for f in re.findall(r"([A-Z]+)\(", cell.value))
        opened = None
        try:
            if excel is not None:
                opened = excel.Workbooks.Open(
                    str(path.resolve()),
                    UpdateLinks=0,
                    ReadOnly=True,
                    IgnoreReadOnlyRecommended=True,
                    AddToMru=False,
                    Notify=False,
                )
                excel.CalculateFull()
            for ws in book.worksheets:
                name = ws.title
                nums = expected[name]
                assert all(observed[name].get(c) == v for c, v in nums.items())
                check = cached[name]
                refs = [
                    i
                    for i in summary
                    if i["hit"]["source"]["path"] == str(source) and i["hit"]["source"]["sheet"] == name
                ]
                count = sum(i["valid"] for i in refs)
                exceptions = {c for i in refs for c in i["exceptions"]}
                marked = [c for c in ws._cells.values() if c.comment and c.comment.text.startswith("RNG-")]
                assert len(marked) == count
                assert {c.coordinate for c in marked if c.fill.fgColor.rgb[-6:] == WARN} == exceptions
                assert all(c.fill.fgColor.rgb[-6:] in (PALE, WARN) for c in marked)
                formulas = [c for c in ws._cells.values() if c.data_type == "f"]
                assert len(formulas) == count * 4
                assert all(
                    check[c.coordinate].value is not None and check[c.coordinate].data_type != "e"
                    for c in formulas
                )
                active = ws.sheet_view.selection[-1].activeCell
                assert ws[active].comment
                report = dict(
                    sheet=name,
                    file=item["output"],
                    numeric_tokens=len(nums),
                    marked=len(marked),
                    exceptions=len(exceptions),
                    cached_formulas=len(formulas),
                    active=active,
                    top_left=ws.sheet_view.topLeftCell,
                )
                if opened is not None:
                    sh = opened.Worksheets(name)
                    sh.Activate()
                    calc = sh.Range(sh.Cells(1, 1), sh.Cells(ws.max_row, ws.max_column)).Value2
                    bad = []
                    for c in formulas:
                        stored = check[c.coordinate].value
                        actual = calc[c.row - 1][c.column - 1]
                        if actual == stored:
                            continue
                        if (
                            isinstance(actual, (int, float))
                            and isinstance(stored, (int, float))
                            and math.isclose(actual, stored, abs_tol=2e-10, rel_tol=2e-12)
                        ):
                            continue
                        bad.append((c.coordinate, stored, actual))
                    report.update(
                        excel=excel.Version,
                        calculated=len(formulas),
                        disagreements=len(bad),
                        active_cell=excel.ActiveCell.Address,
                        scroll_row=excel.ActiveWindow.ScrollRow,
                        scroll_col=excel.ActiveWindow.ScrollColumn,
                    )
                    if bad:
                        raise AssertionError((name, bad[:10]))
                results.append(report)
        finally:
            if opened is not None:
                opened.Close(False)
            book.close()
            cached.close()
        assert sha(path) == item["output_sha256"]
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--excel", action="store_true")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    excel = None
    try:
        if args.excel:
            from win32com.client import DispatchEx

            excel = DispatchEx("Excel.Application")
            excel.Visible = False
            excel.AutomationSecurity = 3
            excel.EnableEvents = False
            excel.DisplayAlerts = False
            excel.AskToUpdateLinks = False
        result = check_files(args.folder, excel)
        if not result:
            raise ValueError("没有可检副本")
        text = json.dumps(result, ensure_ascii=False, indent=2)
        print(text)
        if args.out:
            with args.out.open("x", encoding="utf8") as fp:
                fp.write(text)
    finally:
        if excel is not None:
            excel.Quit()


if __name__ == "__main__":
    main()
