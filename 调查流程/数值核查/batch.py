"""研究原表批量筛查。只读本地文件，按论文和论文对写出可恢复的工作底稿。"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import tempfile
from collections import Counter
from contextlib import ExitStack
from itertools import combinations, combinations_with_replacement, product
from pathlib import Path

from inputs import canonical_doi, dump, engine, fingerprint, inventory, make_area, plan, sha
from readers import profile, read_tables
from review import page, safe
from screen import compare
from summaries import check_file
from audit_scope import Tracker, selection

BASE_FILES = {"coverage.json", "hits.jsonl", "cells.jsonl.gz", "audit.jsonl"}
RNG_FILES = {"rng_hits.jsonl", "rng_cells.jsonl.gz"}


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        f.write(dump(data) + "\n")


def load_paper(paper, opt):
    areas = []
    issues = list(paper["gaps"])
    logs = []
    summaries = []
    seen = {}
    explained = set()
    retry = False
    for file in paper["files"]:
        path = Path(file["path"])
        if "error" in file:
            issues.append(f"{path.name} {file['error']}")
            retry = True
            continue
        signature = fingerprint([file["sha256"], file.get("sheets", [])])
        if signature in seen:
            issues.append(f"{path.name} 同哈希同范围，已在 {seen[signature]} 计算，核对来源")
            continue
        seen[signature] = path.name
        if sha(path) != file["sha256"]:
            raise ValueError(f"{path} 读取前版本已变")
        selected = file.get("sheets", [])
        names = {s["name"] for s in selected}
        omitted = set()
        for t in read_tables(path, max_cells=opt["max_cells"], sheets=names or None):
            label = f"{path.name} / {t.name}"
            log = dict(path=str(path), sheet=t.name, info=t.info, error=t.error, ranges=[])
            logs.append(log)
            if selected:
                omitted.update(set(t.info.get("sheets", [])) - names)
            if t.error:
                issues.append(f"{label} {t.error}")
                retry = True
                continue
            if t.info.get("uncached_formulas"):
                issues.append(f"{label} 有公式缺缓存，核对输入并单独复算")
            if t.info.get("cell_errors"):
                issues.append(f"{label} 有 Excel 错误格，回查错误类型和公式")
            if t.info.get("counts", {}).get("precision_excluded"):
                issues.append(f"{label} 有因精度排除的值，核对是否编号")
            try:
                log["profile"] = profile(t)
            except Exception as err:
                issues.append(f"{label} 公式与末位检查失败 {err}")
                retry = True
            before = len(areas)
            for spec in (selected or [dict(name=t.name)]):
                if spec["name"] != t.name:
                    continue
                try:
                    area = make_area(paper["id"], file, t, spec)
                except (ValueError, KeyError, TypeError, IndexError, AttributeError) as err:
                    issues.append(f"{label} {spec} 定位失败 {err}")
                    retry = True
                    continue
                log["ranges"].append(area.source)
                keys = area.source.get("key_quality", {})
                if keys.get("missing") or keys.get("repeated_rows"):
                    issues.append(f"{label} 键缺失或重复 {keys}，仅按唯一键对齐")
                areas.append(area)
            try:
                scope = selection(t, areas[before:], paper, path, explained)
                log["selection"] = scope
                if scope["unselected"]:
                    issues.append(f"{label} 有 {scope['unselected']} 个未选数字，"
                                  f"如 {' '.join(scope['examples'])}，核对用途并补查或登记排除理由")
                if scope["key_conflict"]:
                    issues.append(f"{label} 有 {scope['key_conflict']} 个位置同时被指定为键和测量")
            except (ValueError, TypeError, IndexError) as exc:
                retry = True
                issues.append(f"{label} 选区计量失败 {exc}")
        if omitted:
            issues.append(f"{path.name} 本轮未选工作表 {', '.join(sorted(omitted))}")
        if sha(path) != file["sha256"]:
            raise ValueError(f"{path} 读取期间版本已变")
    if len(explained) != len(paper.get("audit", {}).get("exclusions", [])):
        issues.append("有未能定位的区域排除说明，请核文件、表名和范围")
    if not areas:
        issues.append("未读到可扫描的逐例区域。查汇总表与正文，记录缺件或不适用依据")
    if "summary" in paper:
        summary = paper["summary"]
        if "error" in summary:
            issues.append(summary["error"])
            retry = True
        else:
            summaries = check_file(summary["path"])
            for row in summaries:
                if row["paper"] and row["paper"] != paper["id"]:
                    row.update(status="invalid", calculation="汇总表 paper 与本篇 ID 不一致")
                if row["status"] in ("invalid", "unresolved"):
                    issues.append(f"汇总第 {row['line']} 行 {row['calculation']}")
                    retry = True
    model_report = None
    if "model" in paper:
        from model_audit import run_planned
        model_report = run_planned(paper["model"], expected_paper=paper["id"])
        if model_report["status"] == "invalid":
            issues.extend(f"模型核查 {err}" for err in model_report["errors"])
            retry = True
    size = sum(t["info"].get("rows", 0) * t["info"].get("cols", 0) for t in logs)
    info = dict(id=paper["id"], gaps=issues, tables=logs, summaries=summaries, retry=retry, grid_cells=size)
    if model_report is not None:
        info["model"] = model_report
    return areas, info


def _cached(jobs, key):
    # 中断或改动过的底稿不可作为已完成任务，保留原目录以便复核。
    for folder in sorted(jobs.glob(key + "-*"), key=lambda p: p.stat().st_mtime_ns, reverse=True):
        try:
            checks = json.loads((folder / "done.json").read_text(encoding="utf-8"))
            if checks["key"] != key or set(checks["files"]) not in (BASE_FILES, BASE_FILES | RNG_FILES):
                continue
            if all(sha(folder / p) == s for p, s in checks["files"].items()):
                report = json.loads((folder / "coverage.json").read_text(encoding="utf-8"))
                if len(report["papers"])==1 and ("rng" not in report or not RNG_FILES.issubset(checks["files"])):
                    continue
                return folder, report
        except (OSError, KeyError, ValueError, TypeError):
            continue
    return None


def _job(jobs, key, inputs, opt, materials):
    folder = Path(tempfile.mkdtemp(prefix=key + "-", dir=jobs))
    ids = [p["id"] for p in inputs]
    within = len(ids) == 1
    areas, notes = zip(*(materials[pid] for pid in ids))
    tracker = Tracker(a for group in areas for a in group)
    report = dict(papers=ids, checks=[], kinds=Counter(), gaps=[], effective=0, record_checks=0)
    report["retry"] = any(n["retry"] for n in notes)
    if within:
        report["inventory"] = notes[0]
        report["gaps"].extend(notes[0]["gaps"])
        # 每篇独立检查一次，跨篇任务仅比较原有读数。新分支异常时仍完成原流程。
        with (folder/"rng_hits.jsonl").open("x",encoding="utf-8") as rh, \
                gzip.open(folder/"rng_cells.jsonl.gz","xt",encoding="utf-8") as rc:
            def rng_emit(hit, rows):
                rh.write(dump(hit)+"\n")
                rc.write(dump(dict(id=hit["id"],cells=rows))+"\n")
            try:
                from rng_screen import screen
                report["rng"] = screen(areas[0],inputs[0].get("figures",[]),opt,rng_emit)
            except Exception as exc:
                report["rng"] = dict(mode=opt["rng_mode"],retry=True,hits=0,formulas=0,
                                     gaps=[f"随机数专项未完成 {type(exc).__name__} {exc}"])
        report["gaps"].extend(f"随机数专项 {g}" for g in report["rng"]["gaps"])
        report["retry"] |= report["rng"]["retry"]
        checks = combinations_with_replacement(areas[0], 2)
    else:
        checks = product(*areas)
        doi = canonical_doi(inputs[0]["doi"])
        if doi and doi == canonical_doi(inputs[1]["doi"]):
            report["gaps"].append("相同 DOI，核对版本或重复立案，不按独立论文解释")
        report["gaps"].extend(f"{n['id']} 另有单篇缺口" for n in notes if n["gaps"])
        if not all(areas):
            report["gaps"].append("缺至少一端原表，未执行跨篇数值比较")
    with ExitStack() as stack:
        hits = stack.enter_context((folder / "hits.jsonl").open("x", encoding="utf-8"))
        cells = stack.enter_context(gzip.open(folder / "cells.jsonl.gz", "xt", encoding="utf-8"))
        for index, (a, b) in enumerate(checks):
            pair_id = fingerprint([a.source, b.source])[:20]

            def emit(summary, rows):
                # 编号与论文顺序、批次数、其它任务的命中多少无关。
                uid = fingerprint([pair_id, summary])[:20]
                item = dict(summary, id=uid, check=index, pair_id=pair_id)
                hits.write(dump(item) + "\n")
                cells.write(dump(dict(id=uid, cells=rows)) + "\n")
                report["kinds"][item["kind"]] += 1

            item = compare(a, b, opt, emit, tracker=tracker)
            if item.get("retry"):
                report["retry"] = True
            item.update(check=index, pair_id=pair_id)
            report["checks"].append(item)
            report["gaps"].extend(f"表对 {index} {g}" for g in item["gaps"])
            report["effective"] += sum(item.get(axis, {}).get("effective", 0) for axis in opt["axes"])
            if item.get("records", {}).get("fields", 0) >= 2:
                report["record_checks"] += 1
    report["actual"] = list(tracker.results())
    report["searched"] = sum(c.get(k, {}).get("searched", 0) for c in report["checks"] for k in opt["axes"])
    for r in report["actual"]:
        if r["untested"]:
            report["gaps"].append(f"{r['paper']} / {Path(r['path']).name} / {r['sheet']} 有 "
                                  f"{r['untested']}/{r['selected']} 个选中数字未进常规连续规则，核专项及零值")
    if not report["effective"]:
        report["gaps"].append("无达到 min_hits 的数列对齐。短组另算，查是否只有汇总或不可比")
    report["kinds"] = dict(report["kinds"])
    try:
        from audit_schedule import run as audit_run
        report["audit"] = audit_run(folder, inputs, areas, notes, opt, report, tracker)
    except OSError:
        raise
    except Exception as exc:
        # 某一专项依赖不可用时仍可打开主检索与随机数结果，保留重试标记。
        (folder/"audit.jsonl").touch(exist_ok=True)
        report["audit"] = dict(mode=opt["audit_mode"],counts={},tasks=[],notes=[],retry=True,
                               gaps={"未完成":1},errors=[f"{type(exc).__name__} {exc}"])
    audit=report["audit"]
    report["retry"] |= audit["retry"]
    if audit["gaps"]:
        report["gaps"].append("图表与数值专项有未覆盖范围，详见专项复核。"+
                              "、".join(f"{k} {n}" for k,n in audit["gaps"].items()))
    report["gaps"].extend(f"专项失败 {msg}" for msg in audit["errors"])
    save(folder / "coverage.json", report)
    return folder, report


def _worklist(report, folder, reused):
    single = len(report["papers"]) == 1
    inv = report.get("inventory", {})
    summaries = Counter(r["status"] for r in inv.get("summaries", []))
    model_counts = dict(inv["model"]["counts"]) if "model" in inv else {}
    weak = sum(len(t.get("profile", [])) for t in inv.get("tables", []))
    return dict(papers=report["papers"], single=single, folder=folder.name, reused=reused,
                checks=len(report["checks"]), effective=report["effective"], searched=report.get("searched",0),
                 recovered_searches=report.get("recovered_searches",0),
                records=report["record_checks"], gaps=len(report["gaps"]),
                kinds=report["kinds"], summaries=dict(summaries), model=model_counts, profile=weak,
                 audit=report["audit"]["counts"],audit_gaps=sum(report["audit"]["gaps"].values()),
                rng=report.get("rng",{}).get("hits"), formulas=report.get("rng",{}).get("formulas"),
                rng_gaps=len(report.get("rng",{}).get("gaps",[])))


def _write_index(out, manifest, results):
    run_id = fingerprint(manifest)[:20]
    dest = Path(tempfile.mkdtemp(prefix=f"run-{run_id}-", dir=out))
    save(dest / "run.json", dict(manifest, jobs=results))
    n = len(manifest["papers"])
    missing = sum(bool(r["gaps"]) for r in results)
    cross = [r for r in results if not r["single"]]
    comparable = sum(bool(r["checks"]) for r in cross)
    effective = sum(bool(r["effective"]) for r in cross)
    read = sum(r["single"] and bool(r["checks"]) for r in results)
    lines = ["# 本轮原表筛查", "",
             f"{n} 篇，{n * (n - 1) // 2} 个跨篇组合。含单篇在内有 {missing} 项任务需核对覆盖缺口。",
             f"读到表格区域的有 {read}/{n} 篇。跨篇中两端有区域的 {comparable} 对，"
             f"其中有达标数列对齐的 {effective} 对，另有 {len(cross)-comparable} 对缺至少一端区域。",
             f"另按取值种类过滤后，{sum(bool(r['searched']) for r in cross)} 对真正进入连续数值规则。"
             "点论文名看复核页。有效对齐指实值达到数量门槛，字段含义和独立性须另核。",
             "各行均为探索性检查。组合有记录只表示分配了任务。0 候选只针对本轮实际完成的范围。",
             "按每篇及每对分别复核。详表列出缺口、原件、取值范围、键质量、公式及末位提示。",
             "逐格输出含原值和潜在敏感数据，仅作本地底稿。相同的读数可来自同一底层材料，候选数不能当作独立事件数。",
             "", "[清单、参数与版本](run.json)", "",
             "随机数按单篇检查，分列序列候选、直接随机公式格数和专项缺口。图像坐标不作为原始测量值。",
             "[随机数复核与跨篇对照](随机数复核.md)", "",
             "[图表、隐蔽数值模式与自动补查](专项复核.md)　含原法与备选结果、来源、对照和未检范围。", "",
             "|论文或论文对|区域对|连续实查/有效对齐|记录检查|候选分类|汇总复算|弱提示|随机数/公式/缺口|缺口条目|原件与逐格核对|",
             "|---|---:|---:|---:|---|---|---:|---|---:|---|"]
    for number, row in enumerate(results, start=1):
        review = page(dest, out / "jobs" / row["folder"], number)
        label = " × ".join(safe(s) for s in row["papers"])
        folder = "../jobs/" + row["folder"] + "/"
        classes = "、".join(f"{k} {v}" for k, v in sorted(row["kinds"].items())) or "0"
        summary_parts = [f"{k} {v}" for k, v in row["summaries"].items()]
        if row.get("model"):
            summary_parts.extend(f"模型:{k} {v}" for k, v in row["model"].items())
        counts = "、".join(summary_parts) or "—"
        links = (f"[专项](专项-{number:04}.md) · [详表]({folder}coverage.json) · [候选]({folder}hits.jsonl) · "
                 f"[逐格]({folder}cells.jsonl.gz)")
        rg = f"{row['rng']}/{row['formulas']}/{row['rng_gaps']}" if row["single"] else "见单篇"
        lines.append(f"|[{label}]({review})|{row['checks']}|{row['searched']}/{row['effective']}|{row['records']}|{classes}|"
                     f"{counts}|{row['profile']}|{rg}|{row['gaps']}|{links}|")
    from rng_review import overview
    overview(dest,results)
    from audit_review import overview as audit_overview
    audit_overview(dest,results)
    lines.extend(["", "## 合并前核对", "",
                  "1. 逐篇核附件与工作表。清单没列的文件无法被本程序发现。触限、无实值、坏件、缺缓存和未选表逐项回查。",
                  "2. 逐对核字段、独立性、队列披露、图像和前批范围。逐格复读高优先候选及相邻反例，安排独立复算。",
                  "3. 写明补算、排除与仍缺的原件。图像和原表均核完后，再把结果及阴性边界写入最终导航。"])
    (dest / "核查总览.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def run(path, out, *, fresh=False):
    opt, papers = plan(path)
    out = Path(out).resolve()
    marker = out / ".numeric-work"
    if out.exists() and not marker.exists() and any(out.iterdir()):
        raise ValueError("请用新的专用底稿目录，避免与原件或旧成果混放")
    jobs = out / "jobs"
    jobs.mkdir(exist_ok=True, parents=True)
    marker.touch(exist_ok=True)
    env = engine()
    manifest = dict(engine=env, options=opt, papers=papers)
    results, materials = [], {}
    singles = [(paper,) for paper in papers]
    for inputs in singles + list(combinations(papers, 2)):
        key = fingerprint([inputs, opt, env])[:24]
        cached = None if fresh else _cached(jobs, key)
        if cached:
            folder, report = cached
        else:
            for paper in inputs:
                if paper["id"] not in materials:
                    # 小批常驻。大批按近似格数回收非本任务数据，下一次需要时按哈希重读。
                    protected = {p["id"] for p in inputs}
                    for pid in list(materials):
                        if sum(m[1]["grid_cells"] for m in materials.values()) < 6_000_000:
                            break
                        if pid not in protected:
                            del materials[pid]
                    materials[paper["id"]] = load_paper(paper, opt)
            folder, report = _job(jobs, key, inputs, opt, materials)
            # 每完成一项即核定原件、程序和输出哈希，未完成项下次自动重算。
            sources = [f for p in inputs for f in p["files"] + p.get("figures",[]) +
                       ([p["summary"]] if "summary" in p else []) +
                       p.get("model", {}).get("sources", [])] + opt["rng_references"]
            if any(sha(f["path"]) != f["sha256"] for f in sources if "error" not in f) or engine() != env:
                raise ValueError("任务期间输入或程序已变。该任务不发布缓存，请核版重跑")
            if not report["retry"]:
                files = sorted(BASE_FILES | RNG_FILES if len(inputs)==1 else BASE_FILES)
                save(folder / "done.json", dict(key=key, files={f: sha(folder / f) for f in files}))
            else:
                # 其他附件缺失时仍允许核查完整部分。没有 done.json 就不能复用缓存。
                partial=sorted(BASE_FILES | RNG_FILES if len(inputs)==1 else BASE_FILES)
                save(folder/"partial.json",dict(key=key,files={f:sha(folder/f) for f in partial}))
        row = _worklist(report, folder, bool(cached))
        results.append(row)
        print("沿用" if cached else "计算", " × ".join(row["papers"]),
              f"有效对齐 {row['effective']}，候选 {sum(row['kinds'].values())}，缺口 {row['gaps']}",
              f"图表与数值专项 {sum(row['audit'].values())} 条含对照，覆盖缺口 {row['audit_gaps']}",
              f"随机数 {row['rng']}，公式 {row['formulas']}，专项缺口 {row['rng_gaps']}" if row["single"] else "",
              flush=True)
    # 输入运行中被改动时禁止用本轮结果，缓存随后按新文件身份重新计算。
    if (opt, papers) != plan(path) or env != engine():
        raise ValueError("运行中输入或程序发生变更。请核版后使用 --fresh 重跑")
    dest = _write_index(out, manifest, results)
    return dest, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="论文和工作表清单 JSON")
    parser.add_argument("--out", type=Path, help="独立工作区，可复用")
    parser.add_argument("--init", type=Path, help="按一级子目录生成清单草案并退出")
    parser.add_argument("--fresh", action="store_true", help="从原件重新计算")
    args = parser.parse_args()
    if args.init:
        with args.manifest.open("x", encoding="utf-8") as f:
            json.dump(inventory(args.init), f, ensure_ascii=False, indent=2)
        return 0
    if not args.out:
        parser.error("请提供 --out")
    dest, jobs = run(args.manifest, args.out, fresh=args.fresh)
    print(dest / "核查总览.md")
    return 2 if any(j["gaps"] for j in jobs) else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, TypeError, OSError) as exc:
        sys.exit(f"本轮未生成完整总览。{exc}")
