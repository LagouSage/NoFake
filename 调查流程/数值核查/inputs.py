"""清单、文件身份和数据范围。只读取清单明确列出的材料。"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import re
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
from openpyxl.utils import column_index_from_string, get_column_letter, range_boundaries
from readers import _MISSING


DEFAULTS = dict(min_hits=6, rtol=1e-7, atol=1e-10, lag=16, offset=0,
                max_pairs=512, max_cells=2_000_000, axes=["col", "row"],
                 reverse=True, sorted_values=False, extra_lags=12, short_span=15,
                 audit_mode="auto", audit_pairs=512, audit_cells=2000000,
                rng_mode="standard", rng_budget=12000, rng_max_vectors=30000, rng_references=[])
SUFFIXES = (".csv", ".csv.gz", ".tsv", ".tsv.gz", ".xlsx", ".xlsm", ".xls")
FIGURES = (".pdf",".svg",".png",".jpg",".jpeg",".tif",".tiff",".bmp",".webp")
USES = ("unknown","measurement","simulation","imputation","randomization","jitter","bootstrap")
EMPTY_KEYS = _MISSING | {"", "#n/a", "n.a.", "−", "未测", "不详", "未知"}


def canonical_doi(doi):
    text = doi.strip()
    arxiv = re.sub(
        r"^(?:https?://(?:dx\.)?doi\.org/|doi\s*:\s*)?10\.48550/arxiv\.|"
        r"^https?://(?:www\.|export\.)?arxiv\.org/(?:abs|pdf)/|^arxiv\s*:\s*",
        "", text, flags=re.I)
    if arxiv != text:
        arxiv = re.sub(r"\.pdf$", "", arxiv, flags=re.I)
        modern = re.fullmatch(r"(\d{2})(\d{2})\.(\d{4,5})(?:v[1-9]\d*)?", arxiv, flags=re.I)
        legacy = re.fullmatch(r"([a-z-]+(?:\.[a-z]{2})?)/(\d{2})(\d{2})(\d{3})(?:v[1-9]\d*)?",
                              arxiv, flags=re.I)
        if modern and 1 <= int(modern[2]) <= 12 and int(modern[3]) > 0:
            return f"arxiv:{modern[1]}{modern[2]}.{modern[3]}"
        if legacy and 1 <= int(legacy[3]) <= 12 and int(legacy[4]) > 0:
            return f"arxiv:{legacy[1].casefold()}/{legacy[2]}{legacy[3]}{legacy[4]}"
    return re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", text.casefold())


def dump(obj):
    # 固定排序，确保调换论文顺序或重跑时同一检查仍有相同编号。
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      default=lambda x: x.item() if isinstance(x, np.generic) else str(x))


def fingerprint(obj):
    return hashlib.sha256(dump(obj).encode()).hexdigest()


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def engine():
    # 只有代码、运行环境、配置和原件均一致时，才可沿用已完成的任务。
    packages = {}
    for pkg in ("openpyxl", "xlrd", "numpy", "scipy","pymupdf","pillow","lxml",
                "opencv-python","opencv-python-headless","opencv-contrib-python","threadpoolctl","pyreadstat"):
        try:
            packages[pkg] = version(pkg)
        except PackageNotFoundError:
            packages[pkg] = None
    files = ("batch", "inputs", "screen", "readers", "relations", "records", "summaries",
             "suggestions", "matrix", "review", "mosaic", "rounded", "chains", "blocks",
             "repeats", "controls", "sensitivity", "verify")
    hashes = {name: sha(Path(__file__).with_name(name + ".py")) for name in files}
    here = Path(__file__).parent
    for file in sorted([*here.glob("rng_*.py"), *here.glob("audit_*.py"),
                        *here.glob("model_*.py"), *(here/"rng_ref").rglob("*.py")]):
        hashes[file.relative_to(here).as_posix()] = sha(file)
    return dict(python=platform.python_version(), packages=packages, code=hashes)


def _unique(items):
    result = {}
    for key, val in items:
        if key in result:
            raise ValueError(f"配置键重复 {key}")
        result[key] = val
    return result


def _check(obj, keys):
    if not isinstance(obj, dict) or set(obj) - set(keys.split()):
        raise ValueError(f"配置字段不明，请检查 {obj}")


def _file(base, spec):
    obj = {"path": spec} if isinstance(spec, str) else spec.copy()
    _check(obj, "path sheets source version sha256")
    path = (base / obj["path"]).resolve()
    obj["path"] = str(path)
    expected = obj.pop("sha256", "")
    try:
        obj["sha256"] = sha(path)
        if expected and expected.lower() != obj["sha256"]:
            obj["error"] = f"与预期 SHA-256 不符 {expected}，请核版"
    except OSError as err:
        obj["error"] = str(err)
    if "sheets" in obj:
        if not isinstance(obj["sheets"], list) or not obj["sheets"]:
            raise ValueError(f"表清单为空 {path}")
        for sheet in obj["sheets"]:
            _check(sheet, "name range fields key key_space note constraints use")
            if sheet.get("use","unknown") not in USES:
                raise ValueError("区域用途无效")
            if "constraints" in sheet:
                from rng_sources import validate_constraint
                if not isinstance(sheet["constraints"],list):
                    raise ValueError("constraints 须为数组")
                for rule in sheet["constraints"]:
                    validate_constraint(rule)
            if not isinstance(sheet.get("name"), str) or not sheet["name"]:
                raise ValueError("工作表名缺失")
            if bool(sheet.get("key")) != bool(sheet.get("key_space")):
                raise ValueError("样本键须同时给出 key 列与 key_space 编码体系")
        seen = [(s["name"], s.get("range", "").upper()) for s in obj["sheets"]]
        if len(set(seen)) < len(seen):
            raise ValueError(f"{path} 同一工作表范围重复")
    return obj


def plan(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
    _check(config, "papers options")
    custom = config.get("options", {})
    _check(custom, " ".join(DEFAULTS))
    opt = DEFAULTS | custom
    if opt["rng_mode"] not in ("quick","standard","deep","off"):
        raise ValueError("rng_mode 须为 quick / standard / deep / off")
    if not isinstance(opt["rng_references"],list):
        raise ValueError("rng_references 须为列表")
    refs = []
    for ref in opt["rng_references"]:
        _check(ref,"path kind seed sha256")
        if (not re.fullmatch(r"export_[A-Za-z0-9_]+\.(normal|uniform)",ref.get("kind",""))
                or type(ref.get("seed")) is not int or not ref.get("path") or not ref.get("sha256")):
            raise ValueError("外部参考须指定 path、sha256、export_软件名.normal 或 .uniform 及整数 seed")
        obj = _file(path.parent, {"path":ref["path"],"sha256":ref["sha256"]})
        if "error" in obj:
            raise ValueError("外部参考不可用 "+obj["error"])
        refs.append(dict(obj,kind=ref["kind"],seed=ref["seed"]))
    if len({(r["kind"],r["seed"]) for r in refs})<len(refs):
        raise ValueError("重复参考序列")
    opt["rng_references"] = refs
    if opt["audit_mode"] not in ("off", "auto", "deep"):
        raise ValueError("audit_mode 须为 auto / deep / off")
    for name in ("min_hits", "lag", "offset", "max_pairs", "max_cells", "extra_lags","rng_budget",
                 "rng_max_vectors", "short_span", "audit_pairs", "audit_cells"):
        if type(opt[name]) is not int or opt[name] < (0 if name in ("lag", "offset", "extra_lags","short_span") else 1):
            raise ValueError(f"参数 {name} 无效")
    if opt["min_hits"] < 4:
        raise ValueError("min_hits 至少为 4")
    for name in ("atol", "rtol"):
        if type(opt[name]) not in (int, float) or not math.isfinite(opt[name]) or opt[name] < 0:
            raise ValueError(f"参数 {name} 无效")
    if opt["rtol"] >= 1:
        raise ValueError("rtol 须小于1")
    if opt["axes"] not in (["col"], ["row"], ["col", "row"], ["row", "col"]):
        raise ValueError("axes 仅允许 col 和/或 row")
    if any(type(opt[name]) is not bool for name in ("reverse", "sorted_values")):
        raise ValueError("reverse 与 sorted_values 须为布尔值")
    papers = {}
    for entry in config["papers"]:
        _check(entry, "id doi files summary gaps figures audit model")
        pid = entry["id"]
        if not isinstance(pid, str) or not pid.strip() or pid.strip().casefold() in papers:
            raise ValueError(f"论文 ID 为空或重复 {pid}")
        gaps = entry.get("gaps", [])
        files = entry.get("files", [])
        if not isinstance(files, list) or not isinstance(gaps, list) or not all(isinstance(s, str) for s in gaps):
            raise ValueError(f"{pid} 的 files 和 gaps 都应为列表")
        paper = dict(id=pid.strip(), doi=entry.get("doi", ""), gaps=gaps)
        if "audit" in entry:
            audit = entry["audit"]
            _check(audit, "panels checks exclusions figure_note")
            for name in ("panels", "checks", "exclusions"):
                if not isinstance(audit.get(name, []), list) or not all(isinstance(i, dict) for i in audit.get(name, [])):
                    raise ValueError(f"{pid} 的 audit.{name} 须为对象列表")
            if not isinstance(audit.get("figure_note", ""), str):
                raise ValueError("figure_note 须为图表范围说明")
            dump(audit)  # 不接受 NaN、Infinity 等无效参数
            paper["audit"] = audit
        paper["files"] = sorted((_file(path.parent, f) for f in files), key=dump)
        paths = {Path(f["path"]) for f in paper["files"]}
        if len(paths) < len(files):
            raise ValueError(f"{pid} 同一文件重复登记，请合并 sheets")
        if any(f.get("sha256") in {r["sha256"] for r in refs} for f in paper["files"]):
            raise ValueError("不能把待核附件本身作为外部参考")
        if not isinstance(entry.get("figures", []),list):
            raise ValueError("figures 须为文件列表")
        images = []
        for item in entry.get("figures", []):
            spec = dict(path=item) if isinstance(item,str) else item.copy()
            use = spec.pop("use","unknown")
            note = spec.pop("note","")
            if use not in USES or "sheets" in spec or not str(spec.get("path","")).lower().endswith(FIGURES):
                raise ValueError("图像文件类型或用途无效")
            images.append(dict(_file(path.parent,spec),use=use,note=note,paper=paper["id"]))
        if len({Path(i["path"]) for i in images}) < len(images):
            raise ValueError("同一图像文件重复登记")
        if images:
            paper["figures"] = sorted(images,key=dump)
        if entry.get("summary"):
            paper["summary"] = _file(path.parent, entry["summary"])
        if "model" in entry:
            from model_audit import plan_model
            paper["model"] = plan_model(path.parent, entry["model"])
        papers[pid.strip().casefold()] = paper
    if not papers:
        raise ValueError("至少登记一篇论文")
    ids={p["id"] for p in papers.values()}
    for paper in papers.values():
        for task in paper.get("audit",{}).get("checks",[]):
            refs=[task[k] for k in ("source","left","right","alternate_left","alternate_right") if k in task]
            if isinstance(task.get("sources"),list):
                refs.extend(task["sources"])
            target={str(r.get("paper",paper["id"])) for r in refs if isinstance(r,dict)}
            if target and (paper["id"] not in target or len(target)>2 or target-ids):
                raise ValueError(f"登记核查须包含本篇，至多另引一篇在册论文 {paper['id']} {sorted(target)}")
    return opt, [papers[k] for k in sorted(papers)]


def inventory(root):
    # 每个一级子目录对应一篇，连空目录也登记。输出只作草案，须核对 DOI 和文件性质。
    papers = []
    for folder in sorted(Path(root).resolve().iterdir()):
        if not folder.is_dir() or folder.name.startswith(".") or (folder / ".numeric-work").exists():
            continue
        paths, figures = [], []
        for f in sorted(folder.rglob("*")):
            if not f.is_file() or not f.name.lower().endswith(SUFFIXES+FIGURES):
                continue
            if f.name.startswith("~$") or "标注" in f.name or "原格核对" in f.name:
                continue
            if any(part in {"node_modules", ".git", ".venv"} for part in f.relative_to(folder).parts):
                continue
            if any((parent / ".numeric-work").exists() for parent in f.parents if folder in parent.parents):
                continue
            (figures if f.name.lower().endswith(FIGURES) else paths).append(str(f))
        papers.append(dict(id=folder.name, doi="", files=paths, gaps=[], figures=figures))
    return dict(papers=papers)


@dataclass
class Area:
    # 范围以 Excel 行列号存储。数组下标只用于计算，交付和复核仍回到原件。
    source: dict
    values: np.ndarray
    raw: list
    formulas: dict
    first: int
    columns: list
    fields: dict
    keys: dict
    key_space: str

    def cell(self, r, c):
        return get_column_letter(self.columns[c]) + str(self.first + r)

    def value(self, r, c):
        v = self.raw[self.first - 1 + r][self.columns[c] - 1]
        if v is None or isinstance(v, float) and not math.isfinite(v):
            return None
        return v

    def formula(self, r, c):
        return self.formulas.get((self.first - 1 + r, self.columns[c] - 1))


def make_area(pid, file, table, spec):
    h, w = table.values.shape
    if not h or not w:
        raise ValueError("空表")
    region = spec.get("range", f"A1:{get_column_letter(w)}{h}").upper()
    if not re.fullmatch(r"[A-Z]+[1-9]\d*:[A-Z]+[1-9]\d*", region):
        raise ValueError(f"范围应为 A1:D20 形式 {region}")
    a, r, b, s = range_boundaries(region)
    if not (1 <= a <= b <= w and 1 <= r <= s <= h):
        raise ValueError(f"{region} 超出已读区域 A1:{get_column_letter(w)}{h}")
    cols = list(range(a, b + 1))
    fields = {}
    keys = {}
    source = dict(paper=pid, path=file["path"], sha256=file["sha256"],
                  sheet=table.name, range=region, spec=spec)
    if spec.get("key"):
        key = column_index_from_string(spec["key"])
        if key in cols:
            cols.remove(key)
        # 只去除首尾空格。重复键不做笛卡尔连接，也不把不同人的缺失码连在一起。
        ids = [str(row[key - 1]).strip() for row in table.raw[r - 1:s]]
        counts = Counter(k for k in ids if k.casefold() not in EMPTY_KEYS)
        keys = {k: i for i, k in enumerate(ids) if counts[k] == 1}
        source["key_quality"] = dict(unique=len(keys), missing=len(ids) - sum(counts.values()),
                                     repeated_rows=sum(n for n in counts.values() if n > 1))
    if not cols:
        raise ValueError("区域中只有键列")
    if "fields" in spec:
        # 字段映射只用于记录比对，单列数列仍覆盖范围内所有非键列。
        fields = {k: cols.index(column_index_from_string(v)) for k, v in spec["fields"].items()}
        if not fields or len(set(fields.values())) != len(fields):
            raise ValueError("fields 要求名称和原列一一对应")
    arr = table.values[r - 1:s, np.array(cols) - 1]
    return Area(source, arr, table.raw, table.formulas, r, cols, fields, keys, spec.get("key_space", ""))
