"""在锁定的精确变换下搜索允许跳行的同序对应。输出匹配和两端跳过的位置。"""
import argparse
from collections import defaultdict
from decimal import Decimal, Inexact, localcontext
import json
from pathlib import Path
import random

import readers
import verify
from inputs import sha


def best_path(predictions, target, reward=2):
    """每对同序命中奖励 reward，任一侧每跳一格扣 1。两端未选区间不计分。"""
    if reward < 1:
        raise ValueError("reward 必须为正")
    by_value = defaultdict(list)
    for j, value in enumerate(target):
        if value is not None:
            by_value[value].append(j)
    # 维护目标列前缀内最大的 前分数+i+j，确保记录不重用。
    tree = [(0, -1)] * (len(target) + 1)
    states = []
    best = (0, -1)
    for i, pred in enumerate(predictions):
        # 逆着遍历本行同值位置，更新不会供同一行的下一个位置查询。
        for j in reversed(by_value.get(pred, ())):
            pos = j
            gain, previous = 0, -1
            while pos:
                gain, previous = max((gain, previous), tree[pos])
                pos -= pos & -pos
            extension = gain + 2 - i - j if previous >= 0 else 0
            score = reward + max(0, extension)
            if len(states) >= 500_000:
                raise ValueError("等值对超过 50 万，请缩小范围并核查高频值")
            index = len(states)
            states.append((i, j, previous if extension > 0 else -1))
            if score > best[0]:
                best = (score, index)
            pos = j + 1
            while pos < len(tree):
                tree[pos] = max(tree[pos], (score + i + j, index))
                pos += pos & -pos
    path = []
    last = best[1]
    while last >= 0:
        i, j, last = states[last]
        path.append((i, j))
    return best[0], path[::-1]


def _read(spec, base, hashes):
    source, positions = verify._end(spec, {}, base, hashes)
    cells, height, width = verify._read(source, set(positions))
    if any(r > height or c > width for r, c in positions):
        raise ValueError("范围超出原表")
    raw = [cells.get(p, (None, "blank", None)) for p in positions]
    if any(formula and v is None for v, _, formula in raw):
        raise ValueError("存在缺缓存公式，须先核验计算值")
    values = [verify._value(c) for c in raw]
    return source, positions, values, raw


def _span(path, side, positions, values, raw):
    picked = {p[side] for p in path}
    span = range(min(picked), max(picked)+1) if picked else range(0)
    return dict(length=len(values), numeric=sum(v is not None for v in values),
                span=len(span), span_numeric=sum(values[i] is not None for i in span),
                skipped=[[verify._coord(positions[i]), raw[i][0]] for i in span if i not in picked])


def evaluate(rule, base, hashes, *, width, rounds, seed, reward):
    if set(rule) != {"id", "x", "y", "a", "b"}:
        raise ValueError("每条规则填写 id、x、y、a、b")
    sx, ix, x, rawx = _read(rule["x"], base, hashes)
    sy, iy, y, rawy = _read(rule["y"], base, hashes)
    if sx["sha256"] == sy["sha256"] and sx["sheet"] == sy["sheet"] and set(ix).intersection(iy):
        raise ValueError("两侧须为不相交的原格")
    a, b = verify._decimal(rule["a"]), verify._decimal(rule["b"])
    if not a:
        raise ValueError("斜率不可为零")
    # 共同零不给分。源零若变换成非零，仍是固定规则可以核验的观察。
    predictions = [None if v is None or v == b == 0 else a * v + b for v in x]
    score, path = best_path(predictions, y, reward)
    result = dict(id=rule["id"], x=sx, y=sy, a=str(a), b=str(b), score=score, pairs=len(path),
                  distinct=len({x[i] for i,j in path}),
                  formula_pairs=sum(bool(rawx[i][2] or rawy[j][2]) for i,j in path),
                  x_scope=_span(path, 0, ix, x, rawx), y_scope=_span(path, 1, iy, y, rawy),
                  matches=[[verify._coord(ix[i]),verify._coord(iy[j]),str(x[i]),str(y[j])] for i,j in path])
    # 固定目标列空位和零，在原区间内分层重排。每轮重新选起点、终点和全部跳行。
    rng = random.Random(seed)
    bins = defaultdict(list)
    for j, value in enumerate(y):
        if value:
            bins[j // width].append(j)
    controls = []
    for _ in range(rounds):
        shuffled = y.copy()
        for ids in bins.values():
            order = ids.copy()
            rng.shuffle(order)
            for u, v in zip(ids, order):
                shuffled[u] = y[v]
        controls.append(best_path(predictions, shuffled, reward)[0])
    result.update(scores=controls, at_least=sum(s >= score for s in controls),
                  max_control=max(controls, default=None))
    return result


def run(plan, *, width, rounds=199, seed=20261213, reward=2):
    plan = Path(plan).resolve()
    hashes = {plan:sha(plan)}
    config = json.loads(plan.read_text(encoding="utf-8-sig"), parse_float=Decimal, object_pairs_hook=verify._unique)
    if width < 2 or rounds < 0 or set(config) != {"rules"} or not config["rules"]:
        raise ValueError("检查 width、rounds 和 rules 清单")
    if len({r["id"] for r in config["rules"]}) != len(config["rules"]):
        raise ValueError("规则 id 重复")
    with localcontext() as ctx:
        ctx.prec = 2200
        ctx.traps[Inexact] = True
        rows = [evaluate(r, plan.parent, hashes, width=width, rounds=rounds, seed=seed, reward=reward)
                for r in config["rules"]]
    if any(sha(p) != h for p,h in hashes.items()):
        raise ValueError("运行期间原始材料或规则清单变动")
    return dict(results=rows, seed=seed, rounds=rounds, width=width, reward=reward,
                reader_sha256=sha(readers.__file__),
                plan_sha256=hashes[plan], code_sha256=sha(__file__), verify_sha256=sha(verify.__file__),
                scope="探索性同序匹配。跳行未匹配，不作连续对应。仅在每项固定规则内选段重排，无全局显著性。")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("plan", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--width", type=int, required=True)
    cli.add_argument("--rounds", type=int, default=199)
    cli.add_argument("--seed", type=int, default=20261213)
    cli.add_argument("--reward", type=int, default=2)
    args = cli.parse_args()
    answer = run(args.plan, width=args.width, rounds=args.rounds, seed=args.seed, reward=args.reward)
    with args.out.open("x", encoding="utf-8") as output:
        output.write(verify._dump(answer) + "\n")
    for row in answer["results"]:
        print(row["id"], row["pairs"], row["score"], row["at_least"], row["max_control"])
