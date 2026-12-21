"""Generate two synthetic workbooks and verify the results of a NoFake scan."""

from __future__ import annotations

import json
from pathlib import Path
import random
import tempfile


def write_json(path, data):
    with path.open("x", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, indent=2)
        fp.write("\n")


def generate(folder: Path):
    import numpy as np
    from openpyxl import Workbook
    from inputs import sha

    # 选择二进制可精确表示的小数，让例外和舍入误差容易区分。
    rand = random.Random(724593)
    x = [k / 8 for k in rand.sample(range(80, 880), 32)]
    shift = [v + 0.375 for v in x]
    shift[11] += 1
    shift[25] -= 0.5
    stream = np.random.RandomState(42).normal(18, 2, 32).round(6).tolist()
    scale = [v * 1.25 for v in x]
    background = [k / 8 for k in rand.sample(range(1100, 2100), 32)]
    reverse = x[::-1]
    for j in (4, 14, 23):
        reverse[j] += 3

    papers = []
    for label, columns in (("P01", (x, shift, stream)), ("P02", (scale, background, reverse))):
        path = folder / label / "data.xlsx"
        path.parent.mkdir()
        book = Workbook()
        book.properties.creator = "NoFake synthetic example"
        sheet = book.active
        sheet.title = "Data"
        sheet.append(["ID", "Reading 1", "Reading 2", "Reading 3"])
        for j, row in enumerate(zip(*columns, strict=True), 1):
            sheet.append([f"{label}-{j:02}", *row])
        sheet.freeze_panes = "B2"
        for col in "ABCD":
            sheet.column_dimensions[col].width = 16
        book.save(path)
        book.close()
        # 两篇使用不同编号体系，跨篇比较只按原序，不把序号当受试者身份。
        sheet_info = dict(name="Data", range="B2:D33", key="A", key_space=label,
                          use="simulation", note="Synthetic data / 模拟示例")
        papers.append(dict(id=label, files=[dict(path=f"{label}/data.xlsx",
                            sha256=sha(path), sheets=[sheet_info])]))

    # 模拟已从图上独立读出的八对点，图示标签故意颠倒。
    series = [dict(label=col, stat="raw", source=dict(sheet="Data", range=f"{col}2:{col}9"),
                   observed=dict(values=values[:8], where="Synthetic panel A", error=0.001))
              for col, values in (("B", background), ("C", scale))]
    panel = dict(id="Panel-A", claim="Synthetic legend check", unit="a.u.", series=series)
    papers[1]["audit"] = dict(panels=[panel])
    write_json(folder / "manifest.json", dict(papers=papers, options=dict(rng_mode="quick")))

    # 预设规则只交给独立复算器。常规筛查不接收预设加数、倍数或例外坐标。
    def endpoint(index, col, reverse=False):
        file = papers[index]["files"][0]
        return dict(path=file["path"], sha256=file["sha256"], sheet="Data",
                    range=f"{col}2:{col}33", reverse=reverse)

    def rule(name, a, b, y, role="discovery"):
        return dict(id=name, a=str(a), b=str(b),
                    pairs=[dict(role=role, x=endpoint(0, "B"), y=y)])

    rules = [rule("shift", 1, 0.375, endpoint(0, "C")),
             rule("scale", 1.25, 0, endpoint(1, "B")),
             rule("reverse", 1, 0, endpoint(1, "D", True)),
             rule("control", 1.25, 0, endpoint(1, "C"), "control")]
    write_json(folder / "rules.json", dict(rules=rules))


def check_result(condition, problem):
    if not condition:
        raise RuntimeError("Synthetic exercise: " + problem)


def verify_results(folder, run, jobs):
    from audit_review import replay
    import review_html
    import rng_verify
    import verify

    check_result([j["papers"] for j in jobs] == [["P01"], ["P02"], ["P01", "P02"]],
                 "expected two single jobs and one cross-paper job")
    check_result(not any(j["gaps"] for j in jobs), "read coverage.json before interpreting findings")
    check_result(all(j["kinds"] for j in (jobs[0], jobs[2])), "missing numerical candidates")
    panel_path = folder / "results" / "jobs" / jobs[1]["folder"] / "audit.jsonl"
    with panel_path.open(encoding="utf-8") as fp:
        panels = [item for item in map(json.loads, fp) if item["kind"] == "panel"]
    check_result(len(panels) == 1, "missing panel")
    mapping = panels[0]["data"]["mapping"]
    check_result(mapping["order"] == [1, 0] and not mapping["ambiguous"], "legend swap")
    check_result(replay(run, panels[0]["id"])["reproduced"], "audit replay")

    # 从输入文件重读固定范围，同时检验负对照。
    review = folder / "verified"
    report = verify.run(folder / "rules.json", review)
    check_result(not report["errors"], "verification could not read the original inputs")
    actual = {r["id"]: r["hits"] for r in report["results"]}
    check_result(actual == {"shift": 30, "scale": 32, "reverse": 29, "control": 0},
                 f"unexpected exact matches {actual}")
    check_result(all(r["valid"] == 32 and r["within"] == 0 for r in report["results"]),
                 "denominators or exactness")
    review_rng = folder / "rng"
    ok, candidates = rng_verify.export(run, review_rng, annotate=True)
    check_result(ok and any(r["hits"] == 32 and r["hit"]["seed"] == 42 for r in candidates),
                 "sequence replay")
    page = review_html.render(review_rng)
    check_result(page.is_file() and any(review_rng.rglob("*.xlsx")), "missing review files")
    return report["results"], panels[0]["id"], page


def run_demo(base: Path, *, show_paths: bool = True) -> Path:
    import batch

    # 不覆盖用户可能修改过的示例，重跑使用新目录。
    folder = base / "demo"
    try:
        folder.mkdir()
    except FileExistsError:
        folder = Path(tempfile.mkdtemp(prefix="demo-", dir=base))
    if show_paths:
        print(f"Synthetic exercise / 合成演示 → {folder}", flush=True)
    generate(folder)
    run, jobs = batch.run(folder / "manifest.json", folder / "results")
    results, panel_id, page = verify_results(folder, run, jobs)
    lines = [
        "# NoFake · Synthetic data / 全合成练习",
        "",
        "本例从零生成工作簿，所有数据与图例均为模拟。下面的规则按底层十进制值复算。",
        "",
        "|Rule|x → y|Exact / valid|Exceptions|", "|---|---|---:|---:|",
    ]
    for result in results:
        x, y = result["x"], result["y"]
        path = lambda s: Path(s["path"]).parent.name + "!" + s["range"]
        lines.append(f"|{result['id']}|{path(x)} → {path(y)}|"
                     f"{result['exact']} / {result['valid']}|{result['mismatch']}|")
    lines += [
        "", "The swapped legend was recovered and replayed. 模拟面板两组标签互换，已重跑核对。",
        f"Panel ID: \x60{panel_id}\x60", "",
        f"- [Screening / 核查总览]({run.relative_to(folder).as_posix()}/核查总览.md)",
        f"- [Panels / 图表复核]({run.relative_to(folder).as_posix()}/专项复核.md)",
        f"- [Random sequence / 逐点核对]({page.relative_to(folder).as_posix()})",
        "- [Locked rules / 逐格复算](verified/cells.jsonl)", "",
        "This exercise demonstrates numerical relationships. The simulation is disclosed.",
    ]
    summary = folder / "README.md"
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if show_paths:
        print(f"PASS → {summary}")
        print(f"HTML → {page}")
    return folder
