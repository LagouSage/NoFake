"""AI 与计算研究本地确定性取证：数据划分泄漏、逐例与折外指标复算、评测分母、归档代码与权重核查。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image, UnidentifiedImageError

from model_code import audit_checkpoints, audit_code_files, collect_python_files
from readers import _MISSING, read_tables
from summaries import _printed

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
_TRAIN_NAMES = {"train", "training", "trn", "tr"}
_EMPTY = _MISSING | {"", "#n/a", "n.a.", "−", "未测", "不详", "未知"}


def _unique_pairs(items: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for k, v in items:
        if k in out:
            raise ValueError(f"配置键重复 {k}")
        out[k] = v
    return out


def _check_keys(obj: object, allowed: str) -> dict[str, object]:
    if not isinstance(obj, dict) or set(obj) - set(allowed.split()):
        raise ValueError(f"配置字段不明，请检查 {obj}")
    return obj


def _sha256(path: Path) -> str:
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def _norm_key(val: object) -> str:
    if val is None:
        return ""
    text = str(val).strip()
    return "" if text.casefold() in _EMPTY else text


def _norm_path_key(text: str) -> str:
    cleaned = text.strip().replace("\\", "/")
    cleaned = re.sub(r"^\./+", "", cleaned)
    return re.sub(r"/+", "/", cleaned)


def _load_records(path: Path, *, sheet: str | None = None, default_id_col: str = "id") -> list[dict[str, str]]:
    """统一读取表格、JSON/JSONL、逐行文本清单或样本目录。"""
    resolved = path.resolve()
    if resolved.is_dir():
        rows: list[dict[str, str]] = []
        for sub in sorted(resolved.rglob("*")):
            if sub.is_file() and not sub.name.startswith((".", "~$")):
                rel = sub.relative_to(resolved).as_posix()
                rows.append({default_id_col: rel, "_abs_path": str(sub)})
        return rows

    lower = resolved.name.lower()
    if lower.endswith(".txt") or lower.endswith(".txt.gz"):
        opener = gzip.open if lower.endswith(".gz") else open
        with opener(resolved, "rt", encoding="utf-8-sig") as fp:
            return [{default_id_col: line.strip()} for line in fp if line.strip() and not line.lstrip().startswith("#")]

    if lower.endswith(".jsonl") or lower.endswith(".jsonl.gz"):
        opener = gzip.open if lower.endswith(".gz") else open
        out_jsonl: list[dict[str, str]] = []
        with opener(resolved, "rt", encoding="utf-8-sig") as fp:
            for idx, line in enumerate(fp, 1):
                if not line.strip():
                    continue
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError(f"{resolved.name} 第 {idx} 行不是 JSON 对象")
                out_jsonl.append({str(k): "" if v is None else str(v).strip() for k, v in item.items()})
        return out_jsonl

    if lower.endswith(".json"):
        payload = json.loads(resolved.read_text(encoding="utf-8-sig"))
        if isinstance(payload, list):
            if all(isinstance(x, str) for x in payload):
                return [{default_id_col: x.strip()} for x in payload if x.strip()]
            if all(isinstance(x, dict) for x in payload):
                return [{str(k): "" if v is None else str(v).strip() for k, v in x.items()} for x in payload]
        raise ValueError(f"{resolved.name} 须为字符串数组或对象数组")

    selected = {sheet} if sheet else None
    tables = list(read_tables(resolved, sheets=selected))
    if not tables:
        raise ValueError(f"{resolved.name} 未读到数据表")
    table = tables[0]
    if table.error:
        raise ValueError(f"{resolved.name} / {table.name} 读取失败：{table.error}")
    if not table.raw:
        return []
    header = [str(c).strip() if c is not None else "" for c in table.raw[0]]
    if not any(header) or len(set(h for h in header if h)) != sum(bool(h) for h in header):
        raise ValueError(f"{resolved.name} / {table.name} 首行表头缺失或存在重复列名")
    out_rows: list[dict[str, str]] = []
    for raw_row in table.raw[1:]:
        if not any(_norm_key(v) for v in raw_row):
            continue
        rec = {}
        for col_name, cell in zip(header, raw_row):
            if col_name:
                rec[col_name] = "" if cell is None else str(cell).strip()
        out_rows.append(rec)
    return out_rows


def _pixel_sha256(path: Path) -> str | None:
    if path.suffix.lower() not in _IMAGE_EXTS:
        return None
    try:
        with Image.open(path) as im:
            rgb = im.convert("RGBA") if "A" in im.getbands() else im.convert("RGB")
            digest = hashlib.sha256()
            digest.update(f"{rgb.mode}:{rgb.size[0]}x{rgb.size[1]}:".encode("ascii"))
            digest.update(rgb.tobytes())
            return digest.hexdigest()
    except (OSError, UnidentifiedImageError, ValueError, Image.DecompressionBombError):
        return None


def _check_one_split(spec: dict[str, object], base: Path) -> tuple[dict[str, object], dict[str, list[dict[str, str]]]]:
    _check_keys(
        spec,
        "id table files sheet split_col fold_col id_col group_col label_col media_root eval_splits note",
    )
    sid = str(spec.get("id") or "split")
    if ("table" in spec) == ("files" in spec):
        raise ValueError(f"划分 {sid} 须且仅须指定 table 或 files 之一")
    id_col = str(spec.get("id_col") or "id")
    group_col = str(spec["group_col"]) if spec.get("group_col") else ""
    label_col = str(spec["label_col"]) if spec.get("label_col") else ""
    fold_col = str(spec["fold_col"]) if spec.get("fold_col") else ""
    sheet = str(spec["sheet"]) if spec.get("sheet") else None
    media_root = (base / str(spec["media_root"])).resolve() if spec.get("media_root") else None

    records_by_split: dict[str, list[dict[str, str]]] = defaultdict(list)
    if "table" in spec:
        if not spec.get("split_col"):
            raise ValueError(f"划分 {sid} 使用单表 table 时须指定 split_col")
        split_col = str(spec["split_col"])
        tpath = (base / str(spec["table"])).resolve()
        rows = _load_records(tpath, sheet=sheet, default_id_col=id_col)
        for idx, row in enumerate(rows, 2):
            sp = _norm_key(row.get(split_col))
            if not sp:
                raise ValueError(f"{tpath.name} 第 {idx} 行缺少划分列 {split_col}")
            tag = f"fold={_norm_key(row.get(fold_col))}:{sp}" if fold_col and _norm_key(row.get(fold_col)) else sp
            records_by_split[tag].append(row)
    else:
        files_map = spec["files"]
        if not isinstance(files_map, dict) or len(files_map) < 2:
            raise ValueError(f"划分 {sid} 的 files 须为至少含两个集合的映射")
        for sp_name, rel_path in files_map.items():
            fpath = (base / str(rel_path)).resolve()
            rows = _load_records(fpath, sheet=sheet, default_id_col=id_col)
            records_by_split[str(sp_name)].extend(rows)

    if len(records_by_split) < 2:
        raise ValueError(f"划分 {sid} 至少需要 2 个可比集合（当前仅 {list(records_by_split)}）")

    split_stats: dict[str, dict[str, object]] = {}
    id_map: dict[str, dict[str, list[str]]] = {}
    group_map: dict[str, dict[str, list[str]]] = {}
    byte_hashes: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    pixel_hashes: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    label_by_id: dict[str, set[str]] = defaultdict(set)
    findings: list[dict[str, object]] = []
    hashed_files = 0
    missing_media = 0

    for sp_name, rows in sorted(records_by_split.items()):
        ids_seen: Counter[str] = Counter()
        id_examples: dict[str, list[str]] = defaultdict(list)
        grp_examples: dict[str, list[str]] = defaultdict(list)
        missing_id = 0
        missing_group = 0
        for r_idx, row in enumerate(rows, 1):
            raw_id = _norm_key(row.get(id_col))
            if not raw_id:
                missing_id += 1
                continue
            key = _norm_path_key(raw_id)
            ids_seen[key] += 1
            id_examples[key].append(raw_id)
            if label_col and _norm_key(row.get(label_col)):
                label_by_id[key].add(_norm_key(row.get(label_col)))
            if group_col:
                gval = _norm_key(row.get(group_col))
                if gval:
                    grp_examples[gval].append(raw_id)
                else:
                    missing_group += 1

            candidate: Path | None = None
            if "_abs_path" in row:
                candidate = Path(row["_abs_path"])
            elif media_root is not None:
                candidate = (media_root / raw_id).resolve()
            if candidate is not None:
                if candidate.is_file():
                    hashed_files += 1
                    b_sha = _sha256(candidate)
                    byte_hashes[sp_name][b_sha].append(raw_id)
                    p_sha = _pixel_sha256(candidate)
                    if p_sha is not None:
                        pixel_hashes[sp_name][p_sha].append(raw_id)
                else:
                    missing_media += 1

        dup_ids = {k: c for k, c in ids_seen.items() if c > 1}
        if dup_ids:
            findings.append(dict(
                kind="intra_split_duplicate_id",
                severity="medium",
                split=sp_name,
                count=len(dup_ids),
                extra_rows=sum(c - 1 for c in dup_ids.values()),
                examples=sorted(dup_ids)[:8],
                detail=f"{sp_name} 集合内部有 {len(dup_ids)} 个重复样本键（多出 {sum(c - 1 for c in dup_ids.values())} 行），核对评测分母是否被重复计入",
            ))
        id_map[sp_name] = dict(id_examples)
        group_map[sp_name] = dict(grp_examples)
        split_stats[sp_name] = dict(
            rows=len(rows),
            unique_ids=len(ids_seen),
            duplicate_ids=len(dup_ids),
            missing_ids=missing_id,
            unique_groups=len(grp_examples) if group_col else None,
            missing_groups=missing_group if group_col else None,
        )

    all_splits = sorted(records_by_split)
    if fold_col and any(s.startswith("fold=") for s in all_splits):
        by_fold: dict[str, list[str]] = defaultdict(list)
        for s in all_splits:
            fold_tag, _, _ = s.partition(":")
            by_fold[fold_tag].append(s)
        pair_list: list[tuple[str, str]] = []
        fold_eval_splits: list[str] = []
        for f_splits in by_fold.values():
            f_trains = [s for s in f_splits if s.partition(":")[2].casefold() in _TRAIN_NAMES]
            f_evals = [s for s in f_splits if s not in f_trains]
            fold_eval_splits.extend(f_evals)
            for tr in f_trains:
                for ev in f_evals:
                    pair_list.append((tr, ev))
            for i in range(len(f_evals)):
                for j in range(i + 1, len(f_evals)):
                    pair_list.append((f_evals[i], f_evals[j]))
        for i in range(len(fold_eval_splits)):
            for j in range(i + 1, len(fold_eval_splits)):
                pair_list.append((fold_eval_splits[i], fold_eval_splits[j]))
    else:
        trains = [s for s in all_splits if s.casefold() in _TRAIN_NAMES]
        if spec.get("eval_splits"):
            evals = [str(x) for x in spec["eval_splits"]]
        elif trains:
            evals = [s for s in all_splits if s not in trains]
        else:
            evals = []
        pair_list = []
        if trains and evals:
            for tr in trains:
                for ev in evals:
                    pair_list.append((tr, ev))
            for i in range(len(evals)):
                for j in range(i + 1, len(evals)):
                    pair_list.append((evals[i], evals[j]))
        else:
            for i in range(len(all_splits)):
                for j in range(i + 1, len(all_splits)):
                    pair_list.append((all_splits[i], all_splits[j]))

    for left, right in pair_list:
        same_fold_check = not (left.startswith("fold=") and right.startswith("fold=")
                               and left.partition(":")[0] != right.partition(":")[0])
        overlap_ids = sorted(set(id_map[left]) & set(id_map[right]))
        if overlap_ids:
            right_rows = int(split_stats[right]["rows"])
            affected = sum(len(id_map[right][k]) for k in overlap_ids)
            cross_fold_eval = not same_fold_check
            kind = "cross_fold_eval_overlap" if cross_fold_eval else "exact_id_leakage"
            findings.append(dict(
                kind=kind,
                severity="high",
                pair=[left, right],
                leaked_ids=len(overlap_ids),
                affected_right_rows=affected,
                right_total_rows=right_rows,
                examples=overlap_ids[:10],
                detail=(f"{left} 与 {right} 共享 {len(overlap_ids)} 个样本键"
                        f"（影响 {right} 中 {affected}/{right_rows} 条记录）"),
            ))

        if group_col and same_fold_check:
            overlap_groups = sorted(set(group_map[left]) & set(group_map[right]))
            if overlap_groups:
                right_rows = int(split_stats[right]["rows"])
                right_groups = len(group_map[right])
                affected_rows = sum(len(group_map[right][g]) for g in overlap_groups)
                examples = [
                    dict(group=g, left_example=group_map[left][g][0], right_example=group_map[right][g][0])
                    for g in overlap_groups[:8]
                ]
                findings.append(dict(
                    kind="entity_group_leakage",
                    severity="high",
                    pair=[left, right],
                    group_col=group_col,
                    leaked_groups=len(overlap_groups),
                    right_total_groups=right_groups,
                    affected_right_rows=affected_rows,
                    right_total_rows=right_rows,
                    examples=examples,
                    detail=(f"{left} 与 {right} 按实体键 {group_col} 泄漏：{right_groups} 个评测实体中有 "
                            f"{len(overlap_groups)} 个同时出现在 {left}（波及 {affected_rows}/{right_rows} 条评测样本）"),
                ))

        if same_fold_check and byte_hashes[left] and byte_hashes[right]:
            dup_bytes = sorted(set(byte_hashes[left]) & set(byte_hashes[right]))
            if dup_bytes:
                pairs_ex = [
                    dict(sha256=h[:16], left=byte_hashes[left][h][0], right=byte_hashes[right][h][0])
                    for h in dup_bytes[:8]
                ]
                findings.append(dict(
                    kind="content_sha256_leakage",
                    severity="high",
                    pair=[left, right],
                    shared_hashes=len(dup_bytes),
                    examples=pairs_ex,
                    detail=f"{left} 与 {right} 存在 {len(dup_bytes)} 组字节内容完全相同（SHA-256 一致）的原件副本",
                ))
            else:
                dup_pixels = sorted(set(pixel_hashes[left]) & set(pixel_hashes[right]))
                if dup_pixels:
                    pix_ex = [
                        dict(pixel_sha256=h[:16], left=pixel_hashes[left][h][0], right=pixel_hashes[right][h][0])
                        for h in dup_pixels[:8]
                    ]
                    findings.append(dict(
                        kind="image_pixel_leakage",
                        severity="high",
                        pair=[left, right],
                        shared_pixel_hashes=len(dup_pixels),
                        examples=pix_ex,
                        detail=f"{left} 与 {right} 存在 {len(dup_pixels)} 组重编码后像素矩阵完全一致的图像",
                    ))

    conflicting_labels = sorted(k for k, labs in label_by_id.items() if len(labs) > 1)
    if conflicting_labels:
        findings.append(dict(
            kind="conflicting_ground_truth_label",
            severity="high",
            count=len(conflicting_labels),
            examples=[dict(id=k, labels=sorted(label_by_id[k])) for k in conflicting_labels[:8]],
            detail=f"{len(conflicting_labels)} 个相同样本键被赋予了冲突的真值标签",
        ))

    status = ("inconsistent" if any(f["severity"] == "high" for f in findings)
              else ("warning" if findings or missing_media else "compatible"))
    summary = dict(
        id=sid,
        status=status,
        id_col=id_col,
        group_col=group_col or None,
        hashed_media_files=hashed_files,
        missing_media_files=missing_media,
        splits=split_stats,
        findings=findings,
    )
    return summary, dict(records_by_split)


def _float_val(raw: str, label: str) -> float:
    text = raw.strip().replace("−", "-")
    if not text or text.casefold() in _EMPTY:
        raise ValueError(f"缺数值 {label}")
    val = float(text)
    if not math.isfinite(val):
        raise ValueError(f"非有限数值 {label}={raw!r}")
    return val


def _binary_metrics(rows: list[dict[str, str]], spec: dict[str, object]) -> dict[str, object]:
    y_true_col = str(spec["y_true"])
    pos_label = str(spec.get("pos_label", "1")).strip()
    score_col = str(spec["y_score"]) if spec.get("y_score") else ""
    pred_col = str(spec["y_pred"]) if spec.get("y_pred") else ""
    if not score_col and not pred_col:
        raise ValueError("binary 任务须至少提供 y_score 或 y_pred")
    threshold = float(spec.get("threshold", 0.5))

    y_true: list[int] = []
    scores: list[float] = []
    preds: list[int] = []
    for row in rows:
        t_raw = _norm_key(row.get(y_true_col))
        if not t_raw:
            raise ValueError(f"存在空的真值标签列 {y_true_col}")
        is_pos = int(t_raw == pos_label)
        y_true.append(is_pos)
        sc = _float_val(row.get(score_col, ""), score_col) if score_col else 0.0
        if score_col:
            scores.append(sc)
        if pred_col:
            p_raw = _norm_key(row.get(pred_col))
            if not p_raw:
                raise ValueError(f"存在空的预测标签列 {pred_col}")
            preds.append(int(p_raw == pos_label))
        else:
            preds.append(int(sc >= threshold))

    n = len(y_true)
    tp = sum(1 for t, p in zip(y_true, preds) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, preds) if t == 0 and p == 1)
    tn = sum(1 for t, p in zip(y_true, preds) if t == 0 and p == 0)
    fn = sum(1 for t, p in zip(y_true, preds) if t == 1 and p == 0)
    pos = tp + fn
    neg = tn + fp

    out: dict[str, object] = dict(
        n=n, pos=pos, neg=neg, tp=tp, fp=fp, tn=tn, fn=fn,
        accuracy=tp + tn and Fraction(tp + tn, n) or Fraction(0),
        precision=Fraction(tp, tp + fp) if tp + fp > 0 else None,
        recall=Fraction(tp, pos) if pos > 0 else None,
        sensitivity=Fraction(tp, pos) if pos > 0 else None,
        specificity=Fraction(tn, neg) if neg > 0 else None,
        f1=Fraction(2 * tp, 2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else None,
        iou=Fraction(tp, tp + fp + fn) if tp + fp + fn > 0 else None,
        auc=None,
        inverted_auc=None,
        ap=None,
    )
    if score_col and pos > 0 and neg > 0:
        grouped: dict[float, list[int]] = defaultdict(lambda: [0, 0])
        for sc, lab in zip(scores, y_true):
            grouped[sc][lab] += 1
        neg_below = 0
        half_pairs = 0
        for sc in sorted(grouped):
            n_g, p_g = grouped[sc]
            half_pairs += p_g * (2 * neg_below + n_g)
            neg_below += n_g
        auc_frac = Fraction(half_pairs, 2 * pos * neg)
        out["auc"] = auc_frac
        out["inverted_auc"] = Fraction(1, 1) - auc_frac

        tp_cum = 0
        fp_cum = 0
        ap_frac = Fraction(0)
        for sc in sorted(grouped, reverse=True):
            n_g, p_g = grouped[sc]
            tp_cum += p_g
            fp_cum += n_g
            if p_g > 0:
                ap_frac += Fraction(p_g, pos) * Fraction(tp_cum, tp_cum + fp_cum)
        out["ap"] = ap_frac
    return out


def _multiclass_metrics(rows: list[dict[str, str]], spec: dict[str, object]) -> dict[str, object]:
    yt_col, yp_col = str(spec["y_true"]), str(spec["y_pred"])
    pairs = [(_norm_key(r.get(yt_col)), _norm_key(r.get(yp_col))) for r in rows]
    if any(not a or not b for a, b in pairs):
        raise ValueError("多分类真值或预测列存在空值")
    n = len(pairs)
    all_classes = sorted({a for a, _ in pairs} | {b for _, b in pairs})
    true_classes = sorted({a for a, _ in pairs})
    per_class: dict[str, dict[str, object]] = {}
    tp_total = 0
    for cls in all_classes:
        tp = sum(1 for a, b in pairs if a == cls and b == cls)
        fp = sum(1 for a, b in pairs if a != cls and b == cls)
        fn = sum(1 for a, b in pairs if a == cls and b != cls)
        tp_total += tp
        p = Fraction(tp, tp + fp) if tp + fp > 0 else Fraction(0)
        r = Fraction(tp, tp + fn) if tp + fn > 0 else Fraction(0)
        f1 = Fraction(2 * tp, 2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else Fraction(0)
        iou = Fraction(tp, tp + fp + fn) if tp + fp + fn > 0 else Fraction(0)
        per_class[cls] = dict(support=tp + fn, predicted=tp + fp, tp=tp, fp=fp, fn=fn,
                              precision=p, recall=r, f1=f1, iou=iou)

    k_all = len(all_classes)
    k_true = len(true_classes)
    tp_pos_classes = [c for c in true_classes if int(per_class[c]["tp"]) > 0]
    acc = Fraction(tp_total, n)
    return dict(
        n=n,
        num_classes=k_all,
        num_true_classes=k_true,
        accuracy=acc,
        micro_f1=acc,
        micro_iou=Fraction(tp_total, 2 * n - tp_total) if 2 * n - tp_total > 0 else Fraction(0),
        macro_precision=sum((per_class[c]["precision"] for c in all_classes), Fraction(0)) / k_all,
        macro_recall=sum((per_class[c]["recall"] for c in all_classes), Fraction(0)) / k_all,
        macro_f1=sum((per_class[c]["f1"] for c in all_classes), Fraction(0)) / k_all,
        macro_iou=sum((per_class[c]["iou"] for c in all_classes), Fraction(0)) / k_all,
        miou=sum((per_class[c]["iou"] for c in all_classes), Fraction(0)) / k_all,
        macro_f1_true_only=sum((per_class[c]["f1"] for c in true_classes), Fraction(0)) / k_true,
        macro_f1_nonzero_tp=(
            sum((per_class[c]["f1"] for c in tp_pos_classes), Fraction(0)) / len(tp_pos_classes)
            if tp_pos_classes else Fraction(0)
        ),
        weighted_precision=sum((int(per_class[c]["support"]) * per_class[c]["precision"] for c in true_classes), Fraction(0)) / n,
        weighted_recall=acc,
        weighted_f1=sum((int(per_class[c]["support"]) * per_class[c]["f1"] for c in true_classes), Fraction(0)) / n,
        weighted_iou=sum((int(per_class[c]["support"]) * per_class[c]["iou"] for c in true_classes), Fraction(0)) / n,
        per_class={
            c: {k: float(v) if isinstance(v, Fraction) else v for k, v in info.items()}
            for c, info in per_class.items()
        },
    )


def _regression_metrics(rows: list[dict[str, str]], spec: dict[str, object]) -> dict[str, object]:
    yt_col, yp_col = str(spec["y_true"]), str(spec["y_pred"])
    yt = np.array([_float_val(r.get(yt_col, ""), yt_col) for r in rows], dtype=np.float64)
    yp = np.array([_float_val(r.get(yp_col, ""), yp_col) for r in rows], dtype=np.float64)
    n = int(len(yt))
    diff = yt - yp
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff * diff))
    rmse = math.sqrt(mse)
    yt_center = yt - float(np.mean(yt))
    yp_center = yp - float(np.mean(yp))
    sst = float(np.dot(yt_center, yt_center))
    sse = float(np.dot(diff, diff))
    r2 = (1.0 - sse / sst) if sst > 0 else None
    denom = math.sqrt(sst * float(np.dot(yp_center, yp_center)))
    pearson_r = float(np.dot(yt_center, yp_center) / denom) if denom > 0 else None
    r2_corr = (pearson_r * pearson_r) if pearson_r is not None else None
    return dict(n=n, mae=mae, mse=mse, rmse=rmse, r2=r2, pearson_r=pearson_r, r2_corr=r2_corr)


def _survival_metrics(rows: list[dict[str, str]], spec: dict[str, object]) -> dict[str, object]:
    t_col = str(spec["time_col"])
    e_col = str(spec["event_col"])
    s_col = str(spec["score_col"])
    higher = str(spec.get("higher_score", "risk"))
    if higher not in ("risk", "survival"):
        raise ValueError("higher_score 仅支持 risk 或 survival")
    sign = 1.0 if higher == "risk" else -1.0

    times: list[float] = []
    events: list[int] = []
    scores: list[float] = []
    for r in rows:
        t_val = _float_val(r.get(t_col, ""), t_col)
        e_raw = _norm_key(r.get(e_col))
        if e_raw not in {"0", "1", "0.0", "1.0", "true", "false", "True", "False"}:
            raise ValueError(f"删失/事件列 {e_col} 须为 0/1，实读 {e_raw!r}")
        ev = 1 if e_raw in {"1", "1.0", "true", "True"} else 0
        sc = sign * _float_val(r.get(s_col, ""), s_col)
        times.append(t_val)
        events.append(ev)
        scores.append(sc)

    n = len(times)
    concordant = 0
    discordant = 0
    tied_risk = 0
    for i in range(n):
        if events[i] != 1:
            continue
        ti, si = times[i], scores[i]
        for j in range(n):
            if i == j:
                continue
            tj = times[j]
            if ti < tj or (ti == tj and events[j] == 0):
                sj = scores[j]
                if si > sj:
                    concordant += 1
                elif si < sj:
                    discordant += 1
                else:
                    tied_risk += 1
    comparable = concordant + discordant + tied_risk
    c_idx = Fraction(2 * concordant + tied_risk, 2 * comparable) if comparable > 0 else None
    return dict(
        n=n,
        events=sum(events),
        comparable_pairs=comparable,
        concordant=concordant,
        discordant=discordant,
        tied_score=tied_risk,
        c_index=c_idx,
        inverted_c_index=(Fraction(1, 1) - c_idx) if c_idx is not None else None,
    )


def _metric_to_float(val: object) -> float | None:
    if val is None or isinstance(val, dict):
        return None
    if isinstance(val, Fraction):
        return float(val)
    if isinstance(val, (int, float)):
        return float(val)
    return None


def _matches_claim(val: object, claim_token: str) -> tuple[bool, str]:
    raw = claim_token.replace("−", "-").replace("％", "%").strip()
    pct = raw.endswith("%")
    num_str = raw[:-1].strip() if pct else raw
    center, half = _printed(num_str)
    scale = Fraction(100 if pct else 1)
    lo = (center - half) / scale
    hi = (center + half) / scale
    if isinstance(val, (int, Fraction)):
        exact = Fraction(val)
        return (lo <= exact <= hi), f"{float(exact * scale):.6g}{'%' if pct else ''}"
    if isinstance(val, float):
        tol = 1e-12 * max(1.0, abs(val))
        return (float(lo) - tol <= val <= float(hi) + tol), f"{val * float(scale):.6g}{'%' if pct else ''}"
    return False, "不可计算"


def _diagnose_mismatch(metric_key: str, claim_tok: str, metrics: dict[str, object]) -> list[str]:
    hints: list[str] = []
    alternatives: dict[str, list[tuple[str, str]]] = {
        "macro_f1": [
            ("micro_f1", "micro-F1/accuracy"),
            ("weighted_f1", "加权平均 weighted-F1"),
            ("macro_f1_nonzero_tp", "剔除 TP=0 失败类后的宏平均"),
            ("macro_f1_true_only", "仅含真值出现类的宏平均"),
        ],
        "macro_iou": [("micro_iou", "micro-IoU"), ("weighted_iou", "加权 IoU")],
        "miou": [("micro_iou", "micro-IoU"), ("weighted_iou", "加权 IoU")],
        "r2": [("r2_corr", "皮尔逊相关系数平方 r²（忽略系统偏移）"), ("pearson_r", "皮尔逊 r")],
        "auc": [("inverted_auc", "反向分数 1−AUC")],
        "c_index": [("inverted_c_index", "反向风险分数 1−C-index")],
    }
    for alt_key, label in alternatives.get(metric_key, []):
        alt_val = metrics.get(alt_key)
        if alt_val is not None:
            ok, rendered = _matches_claim(alt_val, claim_tok)
            if ok:
                hints.append(f"与 {label}（{rendered}）吻合，请核代码指标口径")
    return hints


def _check_one_prediction(
    spec: dict[str, object],
    base: Path,
    split_cache: dict[str, dict[str, list[dict[str, str]]]],
) -> dict[str, object]:
    _check_keys(
        spec,
        "id path sheet task id_col fold_col split_ref expect_split "
        "y_true y_score y_pred pos_label threshold time_col event_col score_col higher_score claims note",
    )
    pid = str(spec.get("id") or "prediction")
    task = str(spec.get("task", "")).lower()
    if task not in {"binary", "multiclass", "regression", "survival"}:
        raise ValueError(f"预测 {pid} 的 task 须为 binary / multiclass / regression / survival")
    path = (base / str(spec["path"])).resolve()
    sheet = str(spec["sheet"]) if spec.get("sheet") else None
    id_col = str(spec.get("id_col") or "id")
    rows = _load_records(path, sheet=sheet, default_id_col=id_col)
    if not rows:
        raise ValueError(f"{path.name} 无有效预测行")

    runner = {
        "binary": _binary_metrics,
        "multiclass": _multiclass_metrics,
        "regression": _regression_metrics,
        "survival": _survival_metrics,
    }[task]

    findings: list[dict[str, object]] = []
    alignment: dict[str, object] | None = None
    if spec.get("split_ref") or spec.get("expect_split"):
        s_ref = str(spec.get("split_ref", ""))
        e_split = str(spec.get("expect_split", ""))
        if not s_ref or not e_split or s_ref not in split_cache or e_split not in split_cache[s_ref]:
            raise ValueError(f"预测 {pid} 引用的 split_ref={s_ref!r} / expect_split={e_split!r} 未找到")
        expected_rows = split_cache[s_ref][e_split]
        exp_ids = [_norm_path_key(_norm_key(r.get(id_col))) for r in expected_rows if _norm_key(r.get(id_col))]
        got_ids = [_norm_path_key(_norm_key(r.get(id_col))) for r in rows if _norm_key(r.get(id_col))]
        exp_counter = Counter(exp_ids)
        got_counter = Counter(got_ids)
        missing = sorted(set(exp_counter) - set(got_counter))
        extra = sorted(set(got_counter) - set(exp_counter))
        duplicated = sorted(k for k, c in got_counter.items() if c > exp_counter.get(k, 1))
        alignment = dict(
            expected_rows=len(expected_rows),
            actual_rows=len(rows),
            missing_ids=len(missing),
            extra_ids=len(extra),
            duplicated_ids=len(duplicated),
            missing_examples=missing[:8],
            extra_examples=extra[:8],
            duplicated_examples=duplicated[:8],
        )
        if missing:
            findings.append(dict(
                kind="eval_denominator_truncated",
                severity="high",
                detail=(f"预测表较清单 {s_ref}/{e_split} 少 {len(missing)}/{len(exp_counter)} 个样本"
                        f"（实有 {len(rows)} 行，预期 {len(expected_rows)} 行），核查是否误开 drop_last=True 或事后剔除失败样本"),
            ))
        if duplicated:
            findings.append(dict(
                kind="eval_denominator_padded_duplicates",
                severity="high",
                detail=(f"预测表有 {len(duplicated)} 个样本键重复出现（总行数 {len(rows)} vs 预期 {len(expected_rows)}），"
                        "核查多卡 DistributedSampler 尾部补齐未截断"),
            ))
        if extra:
            findings.append(dict(
                kind="eval_unexpected_samples",
                severity="high",
                detail=f"预测表出现 {len(extra)} 个不在 {s_ref}/{e_split} 名单内的样本键",
            ))

    pooled_raw = runner(rows, spec)
    fold_col = str(spec["fold_col"]) if spec.get("fold_col") else ""
    per_fold_raw: dict[str, dict[str, object]] = {}
    fold_mean: dict[str, float] = {}
    fold_sd: dict[str, float] = {}

    if fold_col:
        buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in rows:
            fk = _norm_key(r.get(fold_col))
            if not fk:
                raise ValueError(f"{path.name} 存在空的折号列 {fold_col}")
            buckets[fk].append(r)
        if len(buckets) < 2:
            raise ValueError(f"{path.name} 的折号列 {fold_col} 仅含 1 折，无法计算折均")
        for fk, f_rows in sorted(buckets.items()):
            per_fold_raw[fk] = runner(f_rows, spec)
        metric_keys = [k for k, v in pooled_raw.items() if _metric_to_float(v) is not None and k not in {"n", "pos", "neg", "tp", "fp", "tn", "fn", "events", "comparable_pairs", "concordant", "discordant", "tied_score"}]
        for mk in metric_keys:
            vals = [_metric_to_float(per_fold_raw[fk].get(mk)) for fk in sorted(per_fold_raw)]
            clean = [v for v in vals if v is not None]
            if len(clean) == len(per_fold_raw):
                arr = np.array(clean, dtype=np.float64)
                fold_mean[mk] = float(np.mean(arr))
                fold_sd[mk] = float(np.std(arr, ddof=1)) if len(clean) >= 2 else 0.0

    claim_results: list[dict[str, object]] = []
    claims = spec.get("claims", {})
    if claims:
        if not isinstance(claims, dict):
            raise ValueError(f"预测 {pid} 的 claims 须为键值对象")
        for raw_key, raw_tok in claims.items():
            key = str(raw_key).strip().lower()
            tok = str(raw_tok).strip()
            if key.startswith("pooled_"):
                mkey = key.removeprefix("pooled_")
                target_val = pooled_raw.get(mkey)
                if target_val is None:
                    raise ValueError(f"未知或当前无法计算的合并指标 {raw_key}")
                ok, rendered = _matches_claim(target_val, tok)
                note = f"合并折外 {mkey}={rendered}，刊出 {tok}"
                if not ok:
                    hints = _diagnose_mismatch(mkey, tok, pooled_raw)
                    if hints:
                        note += "（" + "；".join(hints) + "）"
                claim_results.append(dict(metric=raw_key, claimed=tok, status="compatible" if ok else "inconsistent", detail=note))
            elif key.startswith("fold_mean_") or key.startswith("fold_sd_"):
                if not fold_col:
                    raise ValueError(f"未提供 fold_col 时不能核对 {raw_key}")
                is_sd = key.startswith("fold_sd_")
                mkey = key.removeprefix("fold_sd_" if is_sd else "fold_mean_")
                src_map = fold_sd if is_sd else fold_mean
                if mkey not in src_map:
                    raise ValueError(f"未知或无法按折计算的指标 {raw_key}")
                ok, rendered = _matches_claim(src_map[mkey], tok)
                label = "各折标准差(ddof=1)" if is_sd else "各折均值"
                claim_results.append(dict(
                    metric=raw_key, claimed=tok,
                    status="compatible" if ok else "inconsistent",
                    detail=f"{label} {mkey}={rendered}，刊出 {tok}",
                ))
            else:
                if key not in pooled_raw or pooled_raw[key] is None:
                    raise ValueError(f"未知或当前无法计算的指标 {raw_key}")
                ok_pool, ren_pool = _matches_claim(pooled_raw[key], tok)
                if fold_col and key in fold_mean:
                    ok_fold, ren_fold = _matches_claim(fold_mean[key], tok)
                    if ok_pool and ok_fold:
                        c_status = "compatible"
                        note = f"合并折外（{ren_pool}）与各折均值（{ren_fold}）均与刊出 {tok} 相容"
                    elif ok_pool:
                        c_status = "compatible"
                        note = f"与合并折外预测（{ren_pool}）吻合；各折均值为 {ren_fold}（刊出 {tok}）"
                    elif ok_fold:
                        c_status = "compatible"
                        note = f"与各折均值（{ren_fold}）吻合；合并折外预测为 {ren_pool}（刊出 {tok}）"
                    else:
                        c_status = "inconsistent"
                        note = f"合并折外为 {ren_pool}、各折均值为 {ren_fold}，均与刊出 {tok} 不相容"
                        hints = _diagnose_mismatch(key, tok, pooled_raw)
                        if hints:
                            note += "（" + "；".join(hints) + "）"
                else:
                    c_status = "compatible" if ok_pool else "inconsistent"
                    note = f"复算 {key}={ren_pool}，刊出 {tok}"
                    if not ok_pool:
                        hints = _diagnose_mismatch(key, tok, pooled_raw)
                        if hints:
                            note += "（" + "；".join(hints) + "）"
                claim_results.append(dict(metric=raw_key, claimed=tok, status=c_status, detail=note))
            if claim_results[-1]["status"] == "inconsistent":
                findings.append(dict(
                    kind="metric_claim_inconsistent",
                    severity="high",
                    metric=raw_key,
                    detail=claim_results[-1]["detail"],
                ))

    def serialize(d: dict[str, object]) -> dict[str, object]:
        return {k: (float(v) if isinstance(v, Fraction) else v) for k, v in d.items()}

    status = "inconsistent" if any(f["severity"] == "high" for f in findings) else "compatible"
    return dict(
        id=pid,
        task=task,
        path=str(path),
        status=status,
        pooled=serialize(pooled_raw),
        fold_count=len(per_fold_raw) if fold_col else 0,
        fold_mean=fold_mean if fold_col else None,
        fold_sd=fold_sd if fold_col else None,
        per_fold={fk: serialize(fv) for fk, fv in per_fold_raw.items()} if fold_col else None,
        alignment=alignment,
        claims=claim_results,
        findings=findings,
    )


def _record_source(path: Path, seen: dict[Path, dict[str, str]]) -> None:
    resolved = path.resolve()
    if resolved in seen:
        return
    try:
        if resolved.is_dir():
            for sub in sorted(resolved.rglob("*")):
                if sub.is_file() and not sub.name.startswith((".", "~$")):
                    if any(part in {".git", ".venv", "venv", "node_modules", "__pycache__"}
                           for part in sub.relative_to(resolved).parts):
                        continue
                    _record_source(sub, seen)
            return
        seen[resolved] = dict(path=str(resolved), sha256=_sha256(resolved))
    except OSError as exc:
        seen[resolved] = dict(path=str(resolved), error=str(exc))


def plan_model(base: Path, raw_spec: object) -> dict[str, object]:
    """在批次启动时校验模型核查配置并锁定全部输入文件哈希，保证任务缓存可验证。"""
    seen_sources: dict[Path, dict[str, str]] = {}
    spec_base = base.resolve()
    if isinstance(raw_spec, str):
        spec_file = (spec_base / raw_spec).resolve()
        _record_source(spec_file, seen_sources)
        if "error" in seen_sources[spec_file]:
            return dict(spec_base=str(spec_file.parent), config=None,
                        sources=list(seen_sources.values()), error=seen_sources[spec_file]["error"])
        config = json.loads(spec_file.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_pairs)
        spec_base = spec_file.parent
    elif isinstance(raw_spec, dict):
        config = json.loads(json.dumps(raw_spec, ensure_ascii=False), object_pairs_hook=_unique_pairs)
    else:
        raise ValueError("model 配置须为 JSON 文件路径或对象")

    _check_keys(config, "paper note splits predictions code checkpoints")
    for s_item in config.get("splits", []):
        if not isinstance(s_item, dict):
            raise ValueError("splits 各项须为对象")
        _check_keys(
            s_item,
            "id table files sheet split_col fold_col id_col group_col label_col media_root eval_splits note",
        )
        if "table" in s_item:
            _record_source(spec_base / str(s_item["table"]), seen_sources)
        if "files" in s_item:
            if not isinstance(s_item["files"], dict) or len(s_item["files"]) < 2:
                raise ValueError("splits[].files 须为至少含两个集合的映射")
            for p in s_item["files"].values():
                _record_source(spec_base / str(p), seen_sources)
        if s_item.get("media_root"):
            _record_source(spec_base / str(s_item["media_root"]), seen_sources)

    for p_item in config.get("predictions", []):
        if not isinstance(p_item, dict) or "path" not in p_item:
            raise ValueError("predictions 各项须为含 path 的对象")
        _check_keys(
            p_item,
            "id path sheet task id_col fold_col split_ref expect_split "
            "y_true y_score y_pred pos_label threshold time_col event_col score_col higher_score claims note",
        )
        _record_source(spec_base / str(p_item["path"]), seen_sources)

    code_cfg = config.get("code")
    if code_cfg is not None:
        if isinstance(code_cfg, list):
            for c_path in code_cfg:
                _record_source(spec_base / str(c_path), seen_sources)
        elif isinstance(code_cfg, dict):
            _check_keys(code_cfg, "paths group_aware note")
            if not isinstance(code_cfg.get("paths"), list) or not code_cfg["paths"]:
                raise ValueError("code.paths 须为非空路径列表")
            for c_path in code_cfg["paths"]:
                _record_source(spec_base / str(c_path), seen_sources)
        else:
            raise ValueError("code 须为路径列表或含 paths 的对象")

    for ck_item in config.get("checkpoints", []):
        if isinstance(ck_item, str):
            _record_source(spec_base / ck_item, seen_sources)
        elif isinstance(ck_item, dict) and "path" in ck_item:
            _check_keys(ck_item, "id path expected_keys forbidden_keys note")
            _record_source(spec_base / str(ck_item["path"]), seen_sources)
        else:
            raise ValueError("checkpoints 各项须为路径或含 path 的对象")

    if not any(config.get(k) for k in ("splits", "predictions", "code", "checkpoints")):
        raise ValueError("model 配置至少包含 splits、predictions、code 或 checkpoints 之一")

    sources = [seen_sources[k] for k in sorted(seen_sources)]
    return dict(spec_base=str(spec_base), config=config, sources=sources)


def run_planned(planned: dict[str, object], *, expected_paper: str = "") -> dict[str, object]:
    if planned.get("error"):
        return dict(
            status="invalid",
            splits=[],
            predictions=[],
            code=None,
            checkpoints=None,
            errors=[str(planned["error"])],
            counts={"invalid": 1},
        )
    bad_sources = [s for s in planned.get("sources", []) if "error" in s]
    if bad_sources:
        return dict(
            status="invalid",
            splits=[],
            predictions=[],
            code=None,
            checkpoints=None,
            errors=[f"{Path(s['path']).name}: {s['error']}" for s in bad_sources],
            counts={"invalid": len(bad_sources)},
        )

    base = Path(str(planned["spec_base"]))
    config: dict[str, object] = planned["config"]  # type: ignore[assignment]
    errors: list[str] = []
    if expected_paper and config.get("paper") and str(config["paper"]) != expected_paper:
        errors.append(f"model 配置 paper={config['paper']} 与当前论文 ID {expected_paper} 不一致")

    split_reports: list[dict[str, object]] = []
    split_cache: dict[str, dict[str, list[dict[str, str]]]] = {}
    for s_spec in config.get("splits", []):
        try:
            rep, records = _check_one_split(s_spec, base)
            split_reports.append(rep)
            split_cache[str(rep["id"])] = records
        except (OSError, ValueError, KeyError, json.JSONDecodeError, csv.Error) as exc:
            errors.append(f"划分 {s_spec.get('id', '')} 核查失败：{exc}")

    pred_reports: list[dict[str, object]] = []
    for p_spec in config.get("predictions", []):
        try:
            pred_reports.append(_check_one_prediction(p_spec, base, split_cache))
        except (OSError, ValueError, KeyError, json.JSONDecodeError, csv.Error) as exc:
            errors.append(f"预测 {p_spec.get('id', '')} 复算失败：{exc}")

    code_report: dict[str, object] | None = None
    if config.get("code") is not None:
        code_cfg = config["code"]
        raw_paths = code_cfg if isinstance(code_cfg, list) else code_cfg["paths"]  # type: ignore[index]
        group_aware = bool(code_cfg.get("group_aware", False)) if isinstance(code_cfg, dict) else False
        py_files = collect_python_files([(base / str(p)).resolve() for p in raw_paths])
        if not py_files:
            errors.append("code 未匹配到任何 .py 源文件")
        else:
            code_report = audit_code_files(py_files, base=base, group_aware=group_aware)
            errors.extend(code_report["errors"])  # type: ignore[arg-type]

    ckpt_report: dict[str, object] | None = None
    if config.get("checkpoints"):
        norm_specs: list[dict[str, object]] = []
        for idx, item in enumerate(config["checkpoints"], 1):  # type: ignore[arg-type]
            if isinstance(item, str):
                norm_specs.append(dict(id=f"ckpt_{idx}", path=str((base / item).resolve())))
            else:
                copied = dict(item)
                copied["path"] = str((base / str(item["path"])).resolve())
                norm_specs.append(copied)
        ckpt_report = audit_checkpoints(norm_specs, base=base)
        errors.extend(ckpt_report["errors"])  # type: ignore[arg-type]

    statuses: Counter[str] = Counter()
    for r in split_reports + pred_reports:
        statuses[str(r["status"])] += 1
    if code_report is not None:
        statuses[str(code_report["status"])] += 1
    if ckpt_report is not None:
        statuses[str(ckpt_report["status"])] += 1
    if errors:
        statuses["invalid"] += len(errors)

    overall = ("invalid" if statuses["invalid"]
               else ("inconsistent" if statuses["inconsistent"]
                     else ("warning" if statuses["warning"] else "compatible")))
    return dict(
        paper=config.get("paper") or expected_paper,
        status=overall,
        counts=dict(statuses),
        splits=split_reports,
        predictions=pred_reports,
        code=code_report,
        checkpoints=ckpt_report,
        errors=errors,
    )


def render_markdown(report: dict[str, object], *, heading: str = "# 模型、数据划分与代码核查") -> list[str]:
    lines = [heading, "", f"- 综合状态：`{report['status']}` · 计数：{json.dumps(report['counts'], ensure_ascii=False)}"]
    for err in report.get("errors", []):
        lines.append(f"- **读取或配置错误**：{err}")

    for sp in report.get("splits", []):
        parts = "，".join(f"{name} {info['rows']} 行（唯一键 {info['unique_ids']}）"
                          for name, info in sp["splits"].items())
        lines.append(f"- **数据划分 `{sp['id']}`** · `{sp['status']}`：{parts}")
        for f in sp["findings"]:
            lines.append(f"  - [{f['kind']}] {f['detail']}")

    for pr in report.get("predictions", []):
        lines.append(f"- **逐例预测 `{pr['id']}`（{pr['task']}）** · `{pr['status']}`：n={pr['pooled']['n']}"
                     + (f"，共 {pr['fold_count']} 折" if pr["fold_count"] else ""))
        for c in pr["claims"]:
            lines.append(f"  - 指标 `{c['metric']}` · `{c['status']}`：{c['detail']}")
        for f in pr["findings"]:
            if f["kind"] != "metric_claim_inconsistent":
                lines.append(f"  - [{f['kind']}] {f['detail']}")

    code = report.get("code")
    if isinstance(code, dict):
        lines.append(f"- **归档代码静态核查** · `{code['status']}`：已扫描 {code['files_checked']} 个 Python 文件，"
                     f"记录 {len(code['metric_calls'])} 处指标调用")
        for f in code["findings"]:
            lines.append(f"  - `{f['location']}` [{f['kind']}] {f['detail']}")
        for m in code["metric_calls"][:12]:
            lines.append(f"  - 指标调用 `{m['location']}`：`{m['function']}`（average={m['average']}）")

    ck = report.get("checkpoints")
    if isinstance(ck, dict):
        lines.append(f"- **权重文件只读核查** · `{ck['status']}`：已检 {len(ck['checkpoints'])} 个权重归档")
        for f in ck["findings"]:
            lines.append(f"  - [{f['kind']}] {f['detail']}")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path, help="模型、数据划分与预测核查清单 JSON")
    parser.add_argument("--out", type=Path, required=True, help="输出目录（写入 model_audit.json 与 模型核查.md）")
    args = parser.parse_args()
    spec_path = args.spec.resolve()
    planned = plan_model(spec_path.parent, spec_path.name)
    report = run_planned(planned)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "model_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "模型核查.md").write_text("\n".join(render_markdown(report)) + "\n", encoding="utf-8")
    print(out / "模型核查.md")
    return 2 if report["status"] == "invalid" else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        sys.exit(f"模型核查未完成：{exc}")
