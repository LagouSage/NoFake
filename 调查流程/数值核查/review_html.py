"""从原件复算目录生成本地逐点浏览页，无网络和第三方前端依赖。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

from inputs import sha
from rng_library import describe
from rng_review import CATEGORIES, METHODS


def _validate_number(text):
    if not text:
        return None
    if text.startswith("'"):
        text = text[1:]
    if not math.isfinite(float(text)):
        raise ValueError("复算值不是有限数")
    return text


def package(directory):
    summary = json.loads((directory / "原件复算.json").read_text(encoding="utf8"))
    workbooks = {}
    marks = directory / "标注清单.json"
    if marks.exists():
        for book in json.loads(marks.read_text(encoding="utf8")):
            name = book.get("output", "")
            if (
                name
                and Path(name).name == name
                and name.endswith(".xlsx")
                and sha(directory / name) == book["output_sha256"]
            ):
                workbooks[book["source"]] = name
    data = []
    for item in summary:
        h = item["hit"]
        uid = h["id"]
        if not re.fullmatch(r"RNG-[a-f0-9]{16}", uid):
            raise ValueError("编号无效")
        if not item["agreement"]:
            raise ValueError(f"{uid} 原件复算不一致，先查逐格文件")
        src = h["source"]
        rows = []
        with (directory / (uid + ".tsv")).open(encoding="utf-8-sig", newline="") as fp:
            rd = csv.reader(fp, delimiter="\t")
            next(rd)
            for row in rd:
                coord, y, k, z, raw, pred, error, status, w, x, other, token = row
                if status not in ("match", "exception") or int(k) != h["start"] + len(rows):
                    raise ValueError("异常状态或抽取次序")
                for field in (y, z, raw, pred, error, w, x, other, token):
                    _validate_number(field)
                # TSV 可能在独立复算后被手工编辑。按已封存的规则再核算，不从表内倒推参数。
                rule = h["rule"]
                value = rule["a"] + rule["b"] * float(z)
                if "g" in rule:
                    value *= 1 + rule["g"] * float(w)
                for degree, coefficient in enumerate(rule.get("poly", []), 1):
                    value += coefficient * float(x) ** degree
                if not math.isclose(value, float(raw), rel_tol=1e-12, abs_tol=1e-14):
                    raise ValueError("舍入前预测超出复算容差")
                rounded = float(raw)
                if rule["step"]:
                    rounded = round(rounded, -int(round(math.log10(rule["step"]))))
                if rounded != float(pred):
                    raise ValueError("舍入结果已改变")
                if (abs(float(y) - float(pred)) <= h["tol"]) != (status == "match"):
                    raise ValueError("复算表状态与容差不同")
                if (
                    float(token.lstrip("'")) != float(y)
                    or abs((float(y) - float(pred)) - float(error)) > h["tol"]
                ):
                    raise ValueError("原值或差值有变化")
                rows.append(
                    [coord, token.lstrip("'"), int(k), z, pred, error, status == "match", w, x, other, raw]
                )
        if (
            len(rows) != h["valid"]
            or sum(r[6] for r in rows) != item["hits"]
            or [r[0] for r in rows if not r[6]] != item["exceptions"]
        ):
            raise ValueError("逐格表版本与复算清单不符")
        name = src["sheet"]
        if src["source"] != "table":
            name += " / " + src["family"] + " " + src["scope"]
        data.append(
            dict(
                id=uid,
                paper=src["paper"],
                file=Path(src["path"]).name,
                sheet=name,
                where=h["first"] + " – " + h["last"],
                stream=describe(h["stream"]),
                seed=h["seed"],
                start=h["start"],
                end=h["end"],
                second=h.get("second_start"),
                category=CATEGORIES[h["category"]],
                method=METHODS[h["method"]],
                table=src["source"] == "table",
                kind=h["category"],
                hits=item["hits"],
                valid=item["valid"],
                exact=item["exact"],
                tol=h["tol"],
                equation=item["equation"],
                rows=rows,
                book=workbooks.get(src["path"]),
                source_hash=src["sha256"],
                links=h.get("linked", []),
                previous=item.get("preceding", []),
                partial=h.get("partial_job", False),
            )
        )
    priority = ["review", "order_unknown", "linked_trend", "figure", "plot_jitter", "disclosed"]
    return sorted(
        data, key=lambda d: (d["paper"], priority.index(d["kind"]), d["start"], d["sheet"], d["where"])
    )


def render(directory):
    data = package(directory)
    if not data:
        raise ValueError("没有可浏览候选")
    # 原表标签一律作为纯文本。JSON 不能退出非执行数据块。浏览器只访问本目录的相对链接。
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    html = Path(__file__).with_name("review_template.html").read_text(encoding="utf8")
    out = directory / "逐点核对.html"
    with out.open("x", encoding="utf8") as fp:
        fp.write(html.replace("<!-- CASE_DATA -->", payload))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="rng_verify.py 输出的目录")
    print(render(parser.parse_args().folder))
