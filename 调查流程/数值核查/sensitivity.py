"""用指定作者表的形状、缺失和实际取值，在内存中检查常规筛查能否找回已知短段。"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from batch import load_paper, save
from inputs import engine, plan, sha
from screen import compare


def surrogate(area, axis, rng):
    # 仅扰动本次试验的独立浮点副本。保留各向量的实值多重集、零与缺失位置。
    values = area.values.copy()
    for vec in (values.T if axis == "col" else values):
        mask = np.isfinite(vec) & (vec != 0)
        vec[mask] = rng.permutation(vec[mask])
    return replace(area, values=values)


def windows(area, axis, length, skip):
    data = area.values.T if axis == "col" else area.values
    width = length + skip
    if data.shape[1] < width:
        return None
    mask = np.isfinite(data) & (data != 0)
    # 先看单侧的有效位置是否足够，配成对后再查两端共同有效的原位置。
    sums = np.cumsum(np.pad(mask, ((0,0),(1,0))),axis=1,dtype=np.int32)
    return np.argwhere(sums[:,width:]-sums[:,:-width] >= length)


def test_pair(left, right, options, *, axis, kind, value, length, changes, reverse, rounds, seed, skip=0):
    if axis not in options["axes"] or not 1 <= rounds <= 1000 or not 0 <= changes <= length-2 or skip<0:
        raise ValueError("检查轴、试验次数、长度或异格数量")
    if length - changes < options["min_hits"] or not np.isfinite(value):
        raise ValueError("吻合实值数低于当前门槛，或系数无效")
    if (kind == "shift" and not value) or (kind == "scale" and value in (0,1)):
        raise ValueError("请指定有区分度的变换")
    if kind not in ("copy","shift","scale"):
        raise ValueError("仅支持 copy、shift、scale")
    # 同一区域的两条向量按原顺序比较。变换方向提前按此顺序固定。
    a,b = (value if kind=="scale" else 1, value if kind=="shift" else 0)
    opt = options | {"axes":[axis]}
    rng = np.random.default_rng(seed)
    same = left is right
    width = length+skip
    wx = windows(left, axis, length, skip)
    wy = wx if same else windows(right, axis, length, skip)
    if wx is None or wy is None or not len(wx) or not len(wy):
        raise ValueError("至少一端没有足够实值，核对范围和 --skip")
    results = []
    hits = controls = partial = 0

    def vector(area, k):
        return area.values[:,k] if axis=="col" else area.values[k]

    def position(area, k, row):
        return area.cell(row,k) if axis=="col" else area.cell(k,row)

    def evaluate(x,y,expected):
        pairs = set()
        candidates = 0
        def emit(h, cells):
            nonlocal candidates
            if h["axis"] != axis:
                return
            candidates += 1
            if h["kind"] == kind and h["mode"] not in ("key","sorted"):
                aligned = {(c[0],c[1]) for c in cells if c[6]=="match" and c[7]!="neighbor"}
                if len(aligned & expected) > len(pairs):
                    pairs.clear()
                    pairs.update(aligned & expected)
        meta = compare(x,y,opt,emit)
        if meta.get("retry") or axis not in meta:
            raise ValueError(f"本区域对无法执行 {meta['gaps']}")
        return dict(matched=len(pairs), all=len(pairs)==len(expected), candidates=candidates,
                    gaps=meta["gaps"], tested=meta[axis]["pairs"], possible=meta[axis]["possible"])

    for _ in range(rounds):
        x = surrogate(left,axis,rng)
        y = x if same else surrogate(right,axis,rng)
        for _attempt in range(500):
            u,i = wx[rng.integers(len(wx))].tolist()
            v,j = wy[rng.integers(len(wy))].tolist()
            if same and (u>v or (u==v and i+width>j)):
                continue
            dx = vector(x,u)[i:i+width]
            dy = vector(y,v)[j:j+width][::-1 if reverse else 1]
            valid = np.flatnonzero(np.isfinite(dx) & np.isfinite(dy) & (dx!=0) & (dy!=0))
            if len(valid) < length:
                continue
            kept = np.delete(np.arange(length),rng.choice(np.arange(1,length-1),changes,replace=False))
            offsets = valid[kept]
            p,q = i+offsets, j+(width-1-offsets if reverse else offsets)
            with np.errstate(all="ignore"):
                values = a * vector(x,u)[p] + b
            if np.isfinite(values).all() and (values!=0).all() and len(np.unique(values)) >= 4:
                break
        else:
            raise ValueError("无法取得不重叠且可区分的模拟段，请核查常量、离散度或范围")
        positions = [(position(x,u,k),position(y,v,l)) for k,l in zip(p,q)]
        expected = set(positions)
        control = evaluate(x,y,expected)
        vector(y,v)[q] = values
        planted = evaluate(x,y,expected)
        results.append(dict(positions=positions, span=int(p[-1]-p[0]+1), control=control, planted=planted))
        hits += int(planted["all"])
        controls += int(control["all"])
        partial += int(bool(control["gaps"] or planted["gaps"]))
    return dict(left=left.source, right=right.source, axis=axis, kind=kind, a=a, b=b, reverse=reverse,
                length=length, changes=changes, skip=skip, rounds=rounds, seed=seed, recovered=hits,
                control_matched=controls, gap_trials=partial, options=opt, trials=results,
                scope="仅为模拟。实值重排后在共同非零位置植入精确关系，原表不改。计同一候选中同类规则覆盖全部植入位置的轮数。")


def run(path, left, right, **options):
    opt,papers = plan(path)
    env = engine()
    script = sha(__file__)
    table = {}
    for paper in papers:
        if paper["id"] in (left[0], right[0]):
            areas, log = load_paper(paper,opt)
            if log["retry"]:
                raise ValueError(f"重读存在缺口 {log['gaps']}")
            for n,area in enumerate(areas,1):
                table[paper["id"],str(n)] = area
    if tuple(left) not in table or tuple(right) not in table:
        raise ValueError("按论文 ID 与本篇实读区域编号指定，区域编号从 1 起")
    result = test_pair(table[tuple(left)],table[tuple(right)],opt,**options)
    if plan(path)!=(opt,papers) or env!=engine() or script!=sha(__file__):
        raise ValueError("运行中原件、清单或程序有改动")
    return dict(result,engine=env,script=script)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("plan",type=Path)
    cli.add_argument("--left",nargs=2,required=True)
    cli.add_argument("--right",nargs=2,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--axis",choices=["row","col"],default="col")
    cli.add_argument("--kind",choices=["shift","copy","scale"],required=True)
    cli.add_argument("--value",type=float)
    cli.add_argument("--reverse",action="store_true")
    cli.add_argument("--length",type=int,default=12)
    cli.add_argument("--changes",type=int,default=3)
    cli.add_argument("--skip",type=int,default=0,help="允许窗口内至多几个位置不能成对植入，保留其位置")
    cli.add_argument("--rounds",type=int,default=5)
    cli.add_argument("--seed",type=int,default=20261213)
    kw=vars(cli.parse_args())
    if (kw["kind"] == "copy") != (kw["value"] is None):
        cli.error("平移及缩放要给 --value，复制时省略")
    kw["value"]=kw["value"] or 0
    out=kw.pop("out")
    try:
        result=run(kw.pop("plan"),**kw)
    except (ValueError, KeyError, OSError) as exc:
        cli.error(str(exc))
    save(out,result)
    print("模拟轮数、找回、未植入同位命中、有缺口的轮数",result["rounds"],result["recovered"],
          result["control_matched"],result["gap_trials"])
    raise SystemExit(2 if result["gap_trials"] or result["recovered"]<result["rounds"] or result["control_matched"] else 0)
