"""锁定候选后独立重读原件、按原精度逐点复算。不得用本段重新选择参数。"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import statistics
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import numpy as np
from openpyxl.utils.cell import coordinate_to_tuple

from inputs import dump, sha
from review import _text, safe
from rng_library import replay
from rng_review import CATEGORIES, HEAD, _items, _where, equation
from verify import _line, _read, _value


def load(run, uid=None):
    run = Path(run).resolve()
    index = json.loads((run / "run.json").read_text(encoding="utf-8"))
    for job in index["jobs"]:
        if not job["single"] or not job.get("rng"):
            continue
        folder = run.parent / "jobs" / job["folder"]
        partial = not (folder / "done.json").exists()
        checks = json.loads(
            (folder / ("partial.json" if partial else "done.json")).read_text(encoding="utf-8")
        )
        for name in ("rng_hits.jsonl", "rng_cells.jsonl.gz", "coverage.json"):
            if sha(folder / name) != checks["files"][name]:
                raise ValueError(f"{name} 已变化，应从原件重跑")
        hits = {h["id"]: h for h in _items(folder) if uid is None or h["id"] == uid}
        with gzip.open(folder / "rng_cells.jsonl.gz", "rt", encoding="utf8") as f:
            for line in f:
                entry = json.loads(line)
                if entry["id"] in hits:
                    hit = hits.pop(entry["id"])
                    if partial:
                        hit["partial_job"] = True
                    yield hit, entry["cells"], index["options"].get("rng_references", [])
        if hits:
            raise ValueError("候选缺逐格结果")


def _values(src, records):
    if src["source"] == "table":
        wanted = {coordinate_to_tuple(row[0]) for _, rows, _ in records for row in rows}
        for hit, _, _ in records:
            for trial in hit.get("preceding", {}).get("candidates", []):
                wanted.update(_line(trial["first"] + ":" + trial["last"]))
        raw, _, _ = _read(src, wanted)
        for hit, rows, refs in records:
            expected = _line(hit["first"] + ":" + hit["last"])
            observed = [coordinate_to_tuple(row[0]) for row in rows]
            if (sorted(observed) if hit["method"] == "unordered" else observed) != expected:
                raise ValueError("原格跨度与配对不一致")
            vals = [_value(raw[coord]) for coord in observed]
            if None in vals:
                raise ValueError("复算原格含非数值")
            y = np.array(vals, dtype=float)
            x = np.arange(len(y), dtype=float)
            # 只合并文件读取。同一张表的行、列候选须各自回到发现时的局部序号。
            axis = {"col": 0, "row": 1}[hit["source"]["axis"]]
            x += observed[0][axis] - coordinate_to_tuple(hit["source"]["vector"][0])[axis]
            previous = []
            for trial in hit.get("preceding", {}).get("candidates", []):
                coords = _line(trial["first"] + ":" + trial["last"])
                baseline = [float(_value(raw[coord])) for coord in coords]
                sd = statistics.stdev if trial["ddof"] else statistics.pstdev
                prior = dict(
                    a=statistics.mean(baseline),
                    b=math.copysign(sd(baseline), hit["rule"]["b"]),
                    step=hit["rule"]["step"],
                )
                _, _, _, final = calculate(dict(hit, rule=prior), refs, x)
                exceptions = [row[0] for row, err in zip(rows, abs(y - final)) if err > hit["tol"]]
                ok = (
                    len(coords) == trial["n"]
                    and exceptions == trial["exceptions"]
                    and len(y) - len(exceptions) == trial["hits"]
                    and all(
                        math.isclose(prior[k], trial["rule"][k], rel_tol=1e-11, abs_tol=hit["tol"])
                        for k in prior
                    )
                )
                previous.append(
                    dict(
                        first=trial["first"],
                        last=trial["last"],
                        rule=prior,
                        agreement=ok,
                        hits=len(y) - len(exceptions),
                        ddof=trial["ddof"],
                    )
                )
            yield hit, rows, refs, y, x, [str(v) for v in vals], previous, None
    else:
        from rng_figures import figure_signals

        seqs = list(figure_signals({"path": src["path"], "sha256": src["sha256"]}, {"gaps": [], "axes": 0}))
        for hit, rows, refs in records:
            key = hit["source"]
            matching = [
                s
                for s in seqs
                if all(
                    s.meta.get(k) == key.get(k)
                    for k in ("source", "sheet", "family", "scope", "axis", "ordering")
                )
            ]
            if len(matching) != 1:
                raise ValueError("无法重新定位图形")
            seq = matching[0]
            mapping = {seq.address(k): k for k in range(len(seq.y))}
            ids = np.array([mapping[r[0]] for r in rows])
            x = seq.other[ids] if hit["method"] == "paired_trend" else ids
            other = None if seq.other is None else seq.other[ids]
            yield hit, rows, refs, seq.y[ids], x, [str(v) for v in seq.y[ids]], [], other


def calculate(hit, refs, x, seed=None):
    # 独立构造所需的全长流和预测函数，绝不从发现输出使用预测数或原数。
    rule = hit["rule"]
    first, stop = hit["start"] - 1, hit["end"]
    upper = max(stop, hit.get("second_end", 0))
    stream = replay(hit["stream"], hit["seed"] if seed is None else seed, upper, refs)
    z = stream[first:stop]
    w = None
    pred = z * rule["b"] + rule["a"]
    if "g" in rule:
        w = stream[hit["second_start"] - 1 : hit["second_end"]]
        pred *= 1 + w * rule["g"]
    for k, c in enumerate(rule.get("poly", []), 1):
        pred += c * x**k
    final = pred.copy()
    if rule["step"]:
        digits = -int(round(np.log10(rule["step"])))
        final = np.array([float(round(float(v), digits)) for v in pred])
    return z, w, pred, final


def verify_records(records):
    grouped = defaultdict(list)
    for h, rows, refs in records:
        s = h["source"]
        grouped[s["path"], s["sha256"], s["sheet"] if s["source"] == "table" else None].append(
            (h, rows, refs)
        )
    for (path, digest, _), group in grouped.items():
        if sha(path) != digest:
            raise ValueError(f"原件已变化 {path}")
        source = group[0][0]["source"]
        for h, rows, refs, y, x, tokens, previous, other in _values(source, group):
            z, w, raw, final = calculate(h, refs, x)
            err = y - final
            tol = h["tol"]
            match = abs(err) <= tol
            if len(rows) != h["valid"] or len(y) != len(z):
                raise ValueError("分母变化")
            out, exceptions = [], []
            for j, old in enumerate(rows):
                if not match[j]:
                    exceptions.append(old[0])
                out.append(
                    [
                        old[0],
                        float(y[j]),
                        int(h["start"] + j),
                        float(z[j]),
                        float(raw[j]),
                        float(final[j]),
                        float(err[j]),
                        "match" if match[j] else "exception",
                        float(w[j]) if w is not None else None,
                        float(x[j]) if "poly" in h["rule"] else None,
                        float(other[j]) if other is not None else None,
                        tokens[j],
                    ]
                )

            def same(a, b):
                if a is None or b is None:
                    return a is b
                return math.isclose(float(a), float(b), rel_tol=1e-11, abs_tol=1e-13)

            agreement = (
                exceptions == h["exceptions"]
                and int(match.sum()) == h["hits"]
                and all(t["agreement"] for t in previous)
                and all(
                    abs(r[1] - s[1]) <= tol
                    and abs(r[5] - s[5]) <= tol
                    and r[2] == s[2]
                    and r[7] == s[7]
                    and all(same(r[k], s[k]) for k in (3, 4, 8, 9, 10))
                    for r, s in zip(rows, out)
                )
            )
            exact = sum(Decimal(t) == Decimal(str(float(p))) for t, p in zip(tokens, final))
            yield dict(
                hit=h,
                agreement=agreement,
                exact=exact,
                hits=int(match.sum()),
                valid=len(y),
                max_error=float(abs(err).max()),
                exceptions=exceptions,
                preceding=previous,
                rows=out,
            )
        if sha(path) != digest:
            raise ValueError(f"复核期间原件变化 {path}")


def _report(directory, verified):
    lines = [
        "# 原件逐格复核",
        "",
        f"复核 {len(verified)} 个数列候选，计算与发现阶段一致 {sum(r['agreement'] for r in verified)} 个。"
        "每项重读原件并重建参考序列，固定抽取起点、参数和例外口径。吻合按记录容差计算，"
        "十进制相同另计。图形按坐标单位核查。",
        "",
    ]
    if any(r["hit"].get("partial_job") for r in verified):
        lines += [
            "本批含附件缺失或处理失败的任务。这里仅复算能够回到原件的候选，覆盖缺口请查单篇复核页。",
            "",
        ]
    if (directory / "标注清单.json").exists():
        log = json.loads((directory / "标注清单.json").read_text(encoding="utf8"))
        for item in log:
            if "output" in item:
                name = item["output"]
                from urllib.parse import quote

                lines.append(f"- [{safe(name)}]({quote(name)})")
            else:
                lines.append(f"- {safe(Path(item['source']).name)}　{safe(item['reason'])}")
    for record in verified:
        hit = record["hit"]
        uid = hit["id"]
        state = "复算一致" if record["agreement"] else "复算不一致，停止引用"
        lines.extend(
            [
                "",
                f"## {safe(hit['source']['paper'])} · {_where(hit)}",
                "",
                f"{state}，{CATEGORIES[hit['category']]}。[{uid} 逐格表]({uid}.tsv)",
                "",
                f"{hit['stream']} · 种子 {hit['seed']} · 第 {hit['start']}–{hit['end']} 项"
                + (f" · 第二段 {hit['second_start']}–{hit['second_end']}" if "second_start" in hit else "")
                + f"。{equation(hit['rule'])}。",
                "",
                f"容差 {hit['tol']:.4g}，吻合 {record['hits']}/{record['valid']}，"
                f"十进制值相同 {record['exact']}/{record['valid']}。例外 {len(record['exceptions'])} 项。",
                "",
                "|原格或点|抽取序号|原值|预测|原值减预测|",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for j, r in enumerate(record["rows"]):
            if j < 2 or (r[7] == "exception" and r[0] in record["exceptions"][:20]):
                lines.append(f"|{r[0]}|{r[2]}|{r[-1]}|{r[5]:.14g}|{r[6]:.6g}|")
        for trial in record["preceding"][:5]:
            lines.append(
                f"\n前段均值与标准差复算 {trial['first']}–{trial['last']} · ddof={trial['ddof']}"
                f" · {equation(trial['rule'])} · {trial['hits']}/{record['valid']}。"
            )
    (directory / "逐格复核.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def export(run, directory, uid=None, annotate=False):
    verified = list(verify_records(load(run, uid)))
    if uid and not verified:
        raise ValueError("无此编号")
    directory.mkdir(parents=True, exist_ok=False)
    summary = []
    for record in verified:
        h = record["hit"]
        with (directory / (h["id"] + ".tsv")).open("x", encoding="utf-8-sig", newline="") as fp:
            writer = csv.writer(fp, delimiter="\t")
            writer.writerow([*HEAD, "原存值十进制"])
            writer.writerows([_text(x) for x in row] for row in record["rows"])
        summary.append(dict({k: v for k, v in record.items() if k != "rows"}, equation=equation(h["rule"])))
    with (directory / "原件复算.json").open("x", encoding="utf-8") as fp:
        fp.write(dump(summary) + "\n")
    passed = all(i["agreement"] for i in summary)
    if passed and annotate:
        from rng_workbook import annotate_files

        annotate_files(verified, directory)
    _report(directory, verified)
    return passed, summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--id", help="只检查指定候选，默认全核")
    cli.add_argument("--out", required=True, type=Path, help="新的复核目录")
    cli.add_argument("--annotate", action="store_true", help="另存适用的原格标注核对副本")
    args = cli.parse_args()
    passed, summary = export(args.run, args.out, args.id, args.annotate)
    print("复核候选", len(summary), "通过", sum(s["agreement"] for s in summary))
    return 0 if passed and summary else 2


if __name__ == "__main__":
    raise SystemExit(main())
