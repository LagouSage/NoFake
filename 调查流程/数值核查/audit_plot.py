"""从已登记图件读取 PDF 路径或位图图形。保留坐标、刻度和像素误差。"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from audit_common import fields, filename_match, integer, number


def color(c):
    if c is None:
        return ""
    return "#" + "".join(f"{round(max(0, min(1, x)) * 255):02x}" for x in c[:3])


def _axis(x, cal, log=False):
    v = np.asarray(cal, float)
    if v.shape != (2, 2) or not np.isfinite(v).all() or v[0, 0] == v[1, 0] or v[0, 1] == v[1, 1]:
        raise ValueError("刻度应为两个不同的 [坐标,数值] 对")
    y = v[:, 1]
    if log:
        if min(y) <= 0:
            raise ValueError("对数刻度必须为正")
        y = np.log(y)
    z = y[0] + (np.asarray(x) - v[0, 0]) * (y[1] - y[0]) / (v[1, 0] - v[0, 0])
    result = np.exp(z) if log else z
    if not np.isfinite(result).all():
        raise ValueError("刻度换算溢出")
    return result


def _rects(ds):
    for i, d in enumerate(ds):
        if not d.get("fill") or not d.get("fill_opacity", 1):
            continue
        for j, item in enumerate(d["items"]):
            if item[0] == "re":
                l, t, r, b = item[1]
                yield i, j, color(d["fill"]), l, t, r, b


def _vector(ds, kind, spec, box, hexcolor):
    left, top, right, bottom = box

    def allowed(i, c, x, y):
        return (
            ("path" not in spec or spec["path"] == i)
            and (not hexcolor or hexcolor == c)
            and left <= x <= right
            and top <= y <= bottom
        )

    points = []
    if kind == "bars":
        for i, j, c, l, t, r, b in _rects(ds):
            yy = t if spec.get("tip", "top") == "top" else b
            if allowed(i, c, (l + r) / 2, yy):
                points.append(((l + r) / 2, yy, [i, j]))
    elif kind == "points":
        for i, d in enumerate(ds):
            l, t, r, b = d["rect"]
            if max(r - l, b - t) > spec.get("max_size", 12) or min(r - l, b - t) <= 0:
                continue
            if allowed(i, color(d.get("fill") or d.get("color")), (l + r) / 2, (t + b) / 2):
                points.append(((l + r) / 2, (t + b) / 2, [i, 0]))
    else:
        # 折线用路径顶点，三次曲线仅在明确指定采样时采用贝塞尔参数采样。
        for i, d in enumerate(ds):
            if "path" in spec and spec["path"] != i:
                continue
            c = color(d.get("color"))
            if not c or (hexcolor and hexcolor != c):
                continue
            for j, item in enumerate(d["items"]):
                if item[0] == "l":
                    xy = item[1:3]
                elif item[0] == "c" and "bezier" in spec:
                    u = np.linspace(0, 1, integer(spec["bezier"], "bezier", 2, 1000))[:, None]
                    a, b, p, q = np.asarray(item[1:], float)
                    xy = (1 - u) ** 3 * a + 3 * u * (1 - u) ** 2 * b + 3 * (1 - u) * u**2 * p + u**3 * q
                else:
                    continue
                for x, y in xy:
                    if allowed(i, c, x, y) and (not points or points[-1][:2] != (x, y)):
                        points.append((x, y, [i, j]))
    return points


def _raster(image, kind, spec, box, hexcolor):
    import cv2

    if not hexcolor:
        raise ValueError("位图须给出目标颜色")
    l, t, r, b = map(round, box)
    if not 0 <= l < r <= image.shape[1] or not 0 <= t < b <= image.shape[0]:
        raise ValueError("图框超出位图")
    rgb = np.array(list(bytes.fromhex(hexcolor[1:])), dtype=float)
    tol = number(spec.get("rgb_tol", 30), "rgb_tol", minimum=0)
    if tol > 180 or (b - t) * (r - l) > 16000000:
        raise ValueError("位图颜色容差或像素范围过大")
    region = image[t:b, l:r]
    mask = cv2.inRange(
        region, np.maximum(0, rgb - tol).astype("uint8"), np.minimum(255, rgb + tol).astype("uint8")
    )
    for cut in spec.get("exclude", []):
        x0, y0, x1, y1 = cut
        if any(type(k) is not int for k in cut) or not l <= x0 < x1 <= r or not t <= y0 < y1 <= b:
            raise ValueError("图例排除框须在图框内，坐标为整像素")
        mask[y0 - t : y1 - t, x0 - l : x1 - l] = 0
    if "core" in spec:
        if kind != "points":
            raise ValueError("core 仅用于位图点位")
        core = number(spec["core"], "距离阈值", minimum=0.1)
        mask = (cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) >= core).astype("uint8")
    if kind == "line":
        points = []
        for j in range(r - l):
            rows = np.flatnonzero(mask[:, j])
            if len(rows) and np.ptp(rows) <= spec.get("max_size", 18):
                points.append(
                    (l + j + 0.5, t + float(np.median(rows)) + 0.5, [j, int(rows[0]), int(rows[-1])])
                )
        return points
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    points = []
    for i in range(1, n):
        u, v, w, h, size = map(int, stats[i])
        if size < spec.get("min_area", 5):
            continue
        if kind == "points":
            if max(w, h) > spec.get("max_size", 30) or min(w, h) / max(w, h) < 0.45:
                continue
            x, y = centers[i] + 0.5
        else:
            if size / (w * h) < 0.7 or w < 2:
                continue
            x, y = u + w / 2, v if spec.get("tip", "top") == "top" else v + h
        points.append((l + x, t + y, [u + l, v + t, w, h, size]))
    return points


def read_plot(figures, spec):
    fields(
        spec,
        "file page bbox y x type color rgb_tol log_x log_y error path min_area max_size tip bezier exclude core",
        "file bbox y type error",
    )
    sources = [s for s in figures if filename_match(spec["file"], s["path"]) and "error" not in s]
    if len(sources) != 1:
        raise ValueError("图形路径须唯一匹配本篇 figures 中的文件")
    src = sources[0]
    path = Path(src["path"])
    kind = spec["type"]
    box = np.asarray(spec["bbox"], float)
    if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
        raise ValueError("图框应为左、上、右、下坐标")
    if kind not in ("points", "line", "bars") or spec.get("tip", "top") not in ("top", "bottom"):
        raise ValueError("仅接受 points / line / bars 和 top / bottom")
    if any(type(spec.get(k, False)) is not bool for k in ("log_y", "log_x")):
        raise ValueError("对数轴须为布尔值")
    c = spec.get("color", "").lower()
    if c and not re.fullmatch("#[0-9a-f]{6}", c):
        raise ValueError("请用 #RRGGBB 指定颜色")
    if not c and "path" not in spec:
        raise ValueError("须指定颜色或 PDF 路径编号以锁定图例")
    err = number(spec["error"], "图读误差", minimum=0)
    for key in ("max_size", "min_area"):
        if key in spec:
            integer(spec[key], key)
    if path.suffix.lower() == ".pdf":
        if set(spec) & {"core", "exclude", "rgb_tol", "min_area"}:
            raise ValueError("PDF 不接受位图专用参数")
        import pymupdf

        page = integer(spec.get("page"), "page")
        with pymupdf.open(path) as doc:
            if page > len(doc):
                raise ValueError("图形页码越界")
            data = _vector(doc[page - 1].get_cdrawings(), kind, spec, box, c)
        unit = "PDF pt"
    else:
        if set(spec) & {"path", "bezier"}:
            raise ValueError("位图不接受 PDF 路径参数")
        if err < 0.5:
            raise ValueError("位图点位须计入至少半像素误差")
        from PIL import Image

        with Image.open(path) as image:
            if getattr(image, "n_frames", 1) > 1:
                image.seek(integer(spec.get("page"), "page") - 1)
            data = _raster(np.asarray(image.convert("RGB")), kind, spec, box, c)
        unit = "像素"
    if not data or len(data) > 200000:
        raise ValueError(f"图形提取 {len(data)} 点，需调整图框、路径或颜色")
    data.sort(key=lambda t: t[0])
    px = np.array([d[0] for d in data])
    py = np.array([d[1] for d in data])
    if len(px) > 1 and (np.diff(px) <= 1e-6).any():
        raise ValueError("同一横坐标出现多个点，须明确拆分图形或图层")
    log = spec.get("log_y", False)
    y = _axis(py, spec["y"], log)
    epsilon = np.maximum(abs(_axis(py + err, spec["y"], log) - y), abs(_axis(py - err, spec["y"], log) - y))
    return dict(
        source=dict(path=str(path), sha256=src["sha256"], plot=spec, unit=unit),
        values=y,
        positions=data,
        x=_axis(px, spec["x"], spec.get("log_x", False)) if "x" in spec else None,
        uncertainty=epsilon,
    )


def _ticks(ds, words, left, base, top):
    # 只有刻度线及至少三个独立文字标值共同支持线性轴时才自动标定。
    ticks = defaultdict(list)
    numbers = []
    for x, y, r, b, s, *_ in words:
        if left - 100 < r < left + 3 and top - 180 < y < base + 6 and re.fullmatch(r"[-−+]?\d*\.?\d+%?", s):
            numbers.append(
                (r, (y + b) / 2, float(s.rstrip("%").replace("−", "-")) / (100 if s.endswith("%") else 1))
            )
    if len(numbers) < 3:
        return
    for d in ds:
        if d["rect"][0] > left + 5 or d["rect"][2] < left - 55:
            continue
        for item in d["items"]:
            if item[0] != "l":
                continue
            (x, y), (u, v) = item[1:3]
            if (
                abs(v - y) > 0.1
                or not 0.5 <= abs(x - u) <= 12
                or not left - 55 <= min(u, x) <= left + 3
                or y > base + 1
            ):
                continue
            options = [
                (abs(b - y) + 0.07 * (x - r), a)
                for r, b, a in numbers
                if 0 <= min(x, u) - r < 20 and abs(y - b) < 3
            ]
            if options:
                ticks[round(min(x, u), 1)].append((float(y), min(options)[1]))
    for x in sorted(ticks, reverse=True):
        marks = sorted(set(ticks[x]))
        if (
            len(marks) < 3
            or len(set(t[0] for t in marks)) < 3
            or marks[0][0] > top + 2
            or abs(marks[-1][0] - base) > 2
        ):
            continue
        if marks[0][1] <= marks[-1][1]:
            continue
        scale = (marks[0][1] - marks[-1][1]) / (marks[-1][0] - marks[0][0])
        yy = _axis([m[0] for m in marks], [marks[0], marks[-1]])
        if max(abs(yy - np.array([m[1] for m in marks]))) <= scale * 0.2:
            return marks, scale


def pdf_bars(page):
    """免框选的保守模式。只取共同基线、多色、等数目、重复列序、刻度可复核的簇。"""
    ds = page.get_cdrawings()
    words = page.get_text("words")
    grouped = defaultdict(list)
    icons = []
    for i, j, c, l, t, r, b in _rects(ds):
        w, h = r - l, b - t
        if 1 <= w <= 15 and 1 <= h <= 15 and 0.5 <= w / h <= 2:
            icons.append((c, l, t, r, b))
        if 1 <= w <= 75 and h >= 1:
            grouped[round(b, 1)].append((l, t, r, b, c, i, j))
    for base, items in grouped.items():
        if not 6 <= len(items) <= 300:
            continue
        items.sort()
        # 同一基线上并列的两幅图按较大横向空隙拆开。
        width = np.median([t[2] - t[0] for t in items])
        cuts = (
            [0]
            + [j for j in range(1, len(items)) if items[j][0] - items[j - 1][2] > max(5 * width, 30)]
            + [len(items)]
        )
        for start, end in zip(cuts, cuts[1:]):
            group = items[start:end]
            colors = list(dict.fromkeys(g[4] for g in group))
            k = len(colors)
            if not 2 <= k <= 8 or len(group) < 3 * k or len(group) % k:
                continue
            if any(t[4] != colors[j % k] for j, t in enumerate(group)):
                continue
            if any(abs(t[2] - t[0] - width) > max(0.2, 0.2 * width) for t in group):
                continue
            l, r = group[0][0], group[-1][2]
            top = min(g[1] for g in group)
            result = _ticks(ds, words, l, base, top)
            if result is None:
                continue
            marks, scale = result
            values = []
            labels = []
            for j, c in enumerate(colors):
                section = group[j::k]
                y = _axis([g[1] for g in section], [marks[0], marks[-1]])
                values.append(y)
                opts = [
                    ic
                    for ic in icons
                    if ic[0] == c
                    and l - 30 < ic[1] < r + 40
                    and (base + 1 < ic[2] < base + 55 or marks[0][0] - 45 < ic[2] < marks[0][0])
                ]
                label = ""
                if len(opts) == 1:
                    _, _, y0, x1, y1 = opts[0]
                    right = min([o[1] for o in icons if o[1] > x1 and abs(o[2] - y0) < 2] + [x1 + 90])
                    label = " ".join(
                        w[4]
                        for w in sorted(words)
                        if x1 - 1 <= w[0] < right and abs((w[1] + w[3] - y0 - y1) / 2) < 3
                    )
                labels.append(label)
            heads = []
            for j in range(0, len(group), k):
                center = (group[j][0] + group[j + k - 1][2]) / 2
                near = [
                    (abs((x + u) / 2 - center) + 0.25 * (y - base), s)
                    for x, y, u, v, s, *_ in words
                    if base <= y <= base + 12 and abs((x + u) / 2 - center) < max(8, width)
                ]
                heads.append(min(near)[1] if near else "")
            yield dict(
                labels=labels,
                colors=colors,
                headers=heads,
                values=np.array(values),
                ticks=marks,
                paths=group,
                bbox=[l, top, r, base],
                uncertainty=float(0.16 * scale),
            )
