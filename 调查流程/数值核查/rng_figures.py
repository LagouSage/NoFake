"""图像只作第一阶段坐标证据，原始测量层必须另核。图像输入不执行脚本。"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from rng_ref.config import MAX_IMAGE_PIXELS, MIN_POINTS
from rng_sources import Signal

# 给人工复核提供页码。整篇出现术语不表示某一列或某一幅图已有解释。
DISCLOSURE = {
    "模拟或生成": r"\bsimulat(?:e[ds]?|ion[s]?|ing)\b|\bmonte[ -]carlo\b|\bsynthetic data\b|蒙特卡[罗洛]|模拟数据",
    "重采样": r"\bbootstrap(?:ping|ped|s)?\b|\bpermut(?:ation[s]?|ed)\b|重抽样|置换检验",
    "插补": r"\bimput(?:ation[s]?|ed|ing)\b|插补|缺失值填补",
    "随机分配": r"\brandomi[sz](?:ation|ed|ing)\b|\brandom(?:ly)?\s+(?:assign|allocat)\w*|随机分组|随机分配",
    "绘图抖动": r"\bjitter(?:ing|ed)?\b|散点抖动|随机抖动",
    "数列生成器": r"\brandom (?:number|seed)\w*\b|\bpseudo[- ]?random\b|\brandn?\s*\(|\bset\.seed\b|随机数|随机种子",
}


def _disclosure(page, note):
    # 不保存论文段落，只记匹配类别、页码和次数。
    words = " ".join(page.get_text("text").split())
    for name, rx in DISCLOSURE.items():
        found = len(re.findall(rx, words, re.IGNORECASE))
        if found:
            note.setdefault("terms", {}).setdefault(name, []).append([page.number + 1, found])


def _profile_lines(mask, vertical):
    import cv2

    k = max(34, int(mask.shape[int(not vertical)] * 0.08))
    kernel = np.ones((k, 1) if vertical else (1, k), np.uint8)
    straight = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.connectedComponentsWithStats(straight)[2][1:]


def _intervals(xy):
    # 找有相同横坐标间距的连续点。噪点必须显式剔出，不能自由跳过缺测位置。
    xy = xy[np.argsort(xy[:, 0], kind="stable")]
    dx = np.diff(xy[:, 0])
    if not len(dx) or not np.any(dx > 0):
        return []
    pitch = np.median(dx[dx > 0])
    if pitch < 3:
        return []
    tol = max(1.25, pitch * 0.085)
    best = []
    for start in range(len(xy) - MIN_POINTS + 1):
        ids = [start]
        step = pitch
        while True:
            expected = xy[start, 0] + len(ids) * step
            k = int(np.argmin(abs(xy[:, 0] - expected)))
            if k <= ids[-1] or abs(xy[k, 0] - expected) > tol:
                break
            step = (xy[k, 0] - xy[start, 0]) / len(ids)
            ids.append(k)
        if len(ids) > len(best):
            best = ids
    return xy[best] if len(best) >= MIN_POINTS else []


def _line_plots(rgb, kind, filename, locator):
    """有坐标轴的连线点图，按实际检测出的框、点径和等距横轴提名，不预设坐标和数量。"""
    import cv2

    from rng_ref.sources.model import Provenance, Sequence

    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = (grey < 150).astype(np.uint8)
    vertical, horizontal = _profile_lines(mask, True), _profile_lines(mask, False)
    if not len(vertical) or not len(horizontal):
        return
    # 文字和细线不参与。保留近圆实心点的面积、长宽和质心。
    _, _, stats, centers = cv2.connectedComponentsWithStats((grey < 112).astype(np.uint8))
    _, _, w, h, area = stats.T
    ok = (w >= 5) & (h >= 5) & (abs(w - h) < 0.23 * w) & (area >= 0.58 * w * h) & (area < 0.93 * w * h)
    centers, diam = centers[ok], np.sqrt(w[ok] * h[ok])
    used = set()
    for x, y, length, _, _ in horizontal[:100]:
        for left, top, _, height, _ in vertical[:100]:
            if abs(left - x) > length * 0.05 or abs(top + height - y) > height * 0.04:
                continue
            inside = (
                (centers[:, 0] > left)
                & (centers[:, 0] < x + length)
                & (centers[:, 1] > top)
                & (centers[:, 1] < y)
            )
            if inside.sum() < MIN_POINTS:
                continue
            best = []
            for size in np.unique(np.rint(diam[inside])):
                pts = centers[inside & (abs(diam - size) < size * 0.14)]
                if not MIN_POINTS <= len(pts) <= 500:
                    continue
                seq = _intervals(pts)
                if len(seq) > len(best):
                    best = seq
            if len(best) < MIN_POINTS or np.ptp(best[:, 0]) < length * 0.48:
                continue
            key = tuple(np.round(best[:, 0], 2))
            if (tuple(key), int(top)) in used:
                continue
            used.add((key, int(top)))
            prov = Provenance(
                kind,
                filename,
                locator,
                "equidistant" + str(len(used)),
                "y",
                bbox=tuple(map(int, (left, top, x + length, y))),
                extra={"other_axis": best[:, 0].tolist(), "n_markers": len(best), "ordering": "ascending_x"},
            )
            yield Sequence(best[:, 1], True, prov, 1.25, "data")


def _raster(arr, kind, path, locator, note):
    from rng_ref.sources import raster

    raster.SKIPPED.clear()
    if arr.shape[0] * arr.shape[1] > MAX_IMAGE_PIXELS:
        note["gaps"].append(f"{locator} 超像素上限")
        return
    # 对暗底以反极性阈值计算标记。只改变分割掩模，不改文件和坐标。
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    rgb = np.ascontiguousarray(arr[:, :, :3])
    if raster.luminance(raster._background_colour(rgb)) < raster.DARK_BG_MAX_LUMA:
        note.setdefault("dark_inverted", []).append(locator)
        rgb = 255 - rgb
    yield from _line_plots(rgb, kind, path, locator)
    yield from raster.extract_array(rgb, kind, path, locator, ocr=False)
    for label, reason in raster.SKIPPED:
        note["gaps"].append(f"{label} {reason}")


def _extract(path, note):
    ext = Path(path).suffix.lower()
    if ext == ".svg":
        from rng_ref.sources import svg

        yield from svg.extract(path)
    elif ext == ".pdf":
        import pymupdf as fitz

        from rng_ref.sources import pdf_vector as pv

        with fitz.open(path) as doc:
            note.update(pages=len(doc), pages_examined=0, embedded=0, small_or_scan=0)
            for page in doc:
                note["pages_examined"] += 1
                loc = f"page {page.number + 1}"
                try:
                    _disclosure(page, note)
                except Exception as exc:
                    note["gaps"].append(f"{loc} 用途词提取异常 {exc}")
                try:
                    families = pv.families_on_page(page)
                    words = page.get_text("words") if families else []
                    for k, fam in enumerate(families):
                        frame = fam.panel or fam.bbox
                        cal = [pv.calibrate(words, frame, axis) for axis in ("x", "y")]
                        numeric = [pv.is_numeric_axis(words, frame, axis) for axis in ("x", "y")]
                        yield from pv.sequences_from_family(
                            fam, "pdf_vector", path, loc, f"fam{k}", pv.PRECISION_PT, True, *cal, *numeric
                        )
                except Exception as exc:
                    note["gaps"].append(f"{loc} 矢量提取异常 {exc}")
                for k, info in enumerate(page.get_images(full=True)):
                    label = f"{loc} image {k + 1}"
                    try:
                        if info[2] * info[3] > MAX_IMAGE_PIXELS:
                            note["gaps"].append(f"{label} 超像素上限")
                            continue
                        arr = pv._image_array(doc, page, info)
                        if arr is None:
                            note["small_or_scan"] += 1
                            continue
                        note["embedded"] += 1
                        yield from _raster(arr, "pdf_image", path, label, note)
                    except Exception as exc:
                        note["gaps"].append(f"{label} 位图提取异常 {exc}")
    else:
        from PIL import Image

        with Image.open(path) as im:
            if im.width * im.height > MAX_IMAGE_PIXELS:
                raise ValueError("位图尺寸超过上限")
            if getattr(im, "n_frames", 1) > 1:
                note["gaps"].append("多帧图仅核第一页")
            yield from _raster(np.asarray(im.convert("RGB")), "raster", path, "image 1", note)


def figure_signals(f, note):
    from scipy.spatial import cKDTree

    seen = set()
    ordered_points = {}
    note["groups"] = []
    for seq in _extract(f["path"], note):
        prov = seq.provenance
        other = prov.extra.get("other_axis")
        if not np.isfinite(seq.values).all() or len(np.unique(seq.values)) < 5:
            continue
        key = (prov.locator, prov.axis, seq.values.tobytes(), None if other is None else tuple(other))
        if key in seen:
            continue
        seen.add(key)
        if other is not None and prov.source_kind in ("raster", "pdf_image"):
            # 等距点提取和颜色分割可能给出同一组点。仅在同页同轴且二维位置一一对应时合并。
            k = (prov.locator, prov.axis, len(seq))
            points = np.column_stack([seq.values, other])
            if seq.ordered:
                ordered_points.setdefault(k, []).append((cKDTree(points), seq.precision))
            else:
                duplicate = False
                for tree, eps in ordered_points.get(k, []):
                    distance, ids = tree.query(points)
                    if distance.max() <= max(eps, seq.precision) and len(set(ids)) == len(seq):
                        duplicate = True
                        break
                if duplicate:
                    note["duplicate_axes"] = note.get("duplicate_axes", 0) + 1
                    continue
        meta = dict(
            path=f["path"],
            sha256=f["sha256"],
            source=prov.source_kind,
            sheet=prov.locator or "SVG",
            family=prov.family,
            scope=prov.scope,
            bbox=prov.bbox,
            axis=prov.axis,
            role=seq.role_hint,
            ordered=seq.ordered,
            ordering=prov.extra.get("ordering", "drawing" if seq.ordered else "unknown"),
            use=f.get("use", "unknown"),
            note=f.get("note", ""),
            paper=f.get("paper", ""),
        )
        indices = prov.extra.get("member_indices", list(range(len(seq))))
        coord = None if other is None else np.asarray(other, dtype=float)
        note["axes"] += 1
        note["groups"].append([meta["sheet"], prov.family, prov.scope, prov.axis, len(seq), seq.ordered])
        yield Signal(meta, seq.values, precision=seq.precision, other=coord, indices=indices)
    if not note["axes"]:
        note["gaps"].append("未提取可检散点，需核原图、图形类型和可用原表")
