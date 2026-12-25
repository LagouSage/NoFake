"""只读核对本地重审稿，按发现及附件逐项检查。

双语稿/旧案清单.json 的“论文”在筛选前列齐。每篇含原编号、DOI、
案卷、原发现列表、跨篇图列表、旧批次目录（没有时留空）和审阅编号
（整篇不发时留空）。原案与历史目录均相对私有工作区。
“取舍”每行记录一个原编号下的一项发现、原图文件名、主题、处理、
理由、去向。去向用 P001/2 表示该篇稿件第二段。只在采用时填写。
有“拟发英文”副本时，另核对批次信息中的英文正文、图序和校验值。
无法自动识别未登记的纯文字发现，报告与旧评论仍需人工逐项过目。
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import prepare


def require(ok, message):
    if not ok:
        raise ValueError(message)


def resolve(root, ref):
    require(bool(ref) and not Path(ref).is_absolute(), f"无法使用路径 {ref}")
    path = (root / ref).resolve(strict=True)
    require(path.is_relative_to(root.resolve()), f"文件不在指定目录 {ref}")
    return path


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_public(batch, drafts):
    """核对用户审阅的双语稿和独立英文副本，不向站点发送内容。"""
    manifest = batch / "双语稿" / "批次信息.json"
    folder = batch / "拟发英文"
    if not manifest.exists() and not folder.exists():
        return
    require(manifest.is_file() and folder.is_dir(), "拟发英文与批次信息需要同时核对")
    prepare.local(batch.resolve(), folder.resolve())
    records = json.loads(prepare.local(batch.resolve(), manifest.resolve()).read_text("utf-8-sig"))["核对范围"]
    seen = set()
    expected = set()
    for row in records:
        code = row["编号"]
        require(code in drafts and code not in seen, f"批次信息中编号不符 {code}")
        seen.add(code)
        draft = drafts[code]
        require(prepare.doi_key(row["DOI"]) == draft.doi and resolve(batch, row["双语稿"]) == draft.file,
                f"{code} 批次信息和双语稿不符")
        base = (folder / code).resolve()
        text = resolve(batch, row["拟发正文"])
        require(text == base / "comment.txt", f"{code} 英文正文路径不符")
        expected.add(text)
        body = text.read_bytes()
        content = body.decode("utf-8-sig").replace("\r\n", "\n")
        require(prepare.paragraphs(content) == draft.paragraphs, f"{code} 拟发正文已与双语稿不同")
        stamp = hashlib.sha256(body)
        sources = [image for group in draft.figures for image in group]
        pictures = [resolve(batch, ref) for ref in row["逐段英文图"]]
        require(pictures == [base / p.name for p in sources], f"{code} 拟发图数或图序不符")
        for copy, source in zip(pictures, sources, strict=True):
            data = copy.read_bytes()
            require(hashlib.sha256(data).digest() == draft.hashes[source],
                    f"{code} 拟发图与双语稿中的图不同 {copy.name}")
            expected.add(copy)
            stamp.update(data)
        require(stamp.hexdigest() == row["公开版校验"], f"{code} 拟发版本与审阅时的校验值不符")
    require(seen == set(drafts), f"缺少英文副本记录 {sorted(set(drafts) - seen)}")
    actual = {p.resolve() for p in folder.rglob("*") if p.is_file()}
    require(expected == actual, f"拟发英文文件不符 {sorted(str(p) for p in expected ^ actual)}")


def validate(data, batch, root):
    inventory = {}
    drafts = {}
    references = {}
    expected = set()
    expected_photos = set()
    historical = {}
    originals = {}
    seen_doi = set()
    target_doi = {}
    for paper in data["论文"]:
        key = paper["原编号"]
        doi = prepare.doi_key(paper["DOI"])
        require(key and key not in inventory and doi not in seen_doi, f"重复论文 {key}")
        seen_doi.add(doi)
        inventory[key] = paper
        for fact in paper["原发现"]:
            require(fact and (key, fact) not in expected, f"重复或空编号 {key} {fact}")
            expected.add((key, fact))
        require(paper["原发现"] or paper.get("无发现说明"), f"{key} 没有原发现或说明")
        home = resolve(root, paper["案卷"])
        photos = list((home / "英文海报").glob("*.png"))
        photos += [resolve(root, x) for x in paper.get("跨篇图", [])]
        for p in photos:
            ref = (key, p.name)
            require(ref not in expected_photos, f"{key} 原图重名 {p.name}")
            expected_photos.add(ref)
            originals[ref] = checksum(prepare.local(root, p.resolve()))
        if paper.get("旧批次目录"):
            old = resolve(root, paper["旧批次目录"])
            for p in old.glob("*.png"):
                historical[key, p.name] = checksum(prepare.local(root, p.resolve()))
        code = paper["审阅编号"]
        if not code:
            continue
        require(re.fullmatch(r"P\d{3,}", code) and code not in target_doi, f"审阅编号不符 {code}")
        target_doi[code] = doi
        path = resolve(batch, f"双语稿/{code}/{prepare.DRAFT}")
        draft = prepare.read_paper(path)
        drafts[code] = draft
        require(draft.doi == doi, f"{code} 原案与成稿 DOI 不一致")
        for line in path.read_text("utf-8-sig").splitlines():
            if not re.match(r"^\|\s*\d+\s*\|", line):
                continue
            cols = [cell.strip() for cell in line.strip().strip("|").split("|")]
            paragraph = int(cols[0])
            dest = f"{code}/{paragraph}"
            for fact in cols[1].split("、"):
                fact = fact.strip()
                require(fact and references.setdefault((key, fact), dest) == dest,
                        f"{key} {fact} 出现在不同段落")
    require(inventory, "清单里没有论文")
    folders = {p.parent.name for p in (batch / "双语稿").glob(f"*/{prepare.DRAFT}")}
    require(folders == set(target_doi), f"审阅目录与清单不一致 {folders ^ set(target_doi)}")

    seen = set()
    covered = Counter()
    attached = Counter()
    taken = set()
    outcome_counts = Counter()
    for item in data["取舍"]:
        key, fact = item["原编号"], item["发现"]
        ref = (key, fact)
        where = item["去向"]
        what = item["处理"]
        require(ref in expected and ref not in seen, f"发现未登记或重复 {key} {fact}")
        require(item["理由"].strip() and item["主题"].strip(), f"取舍说明不全 {key} {fact}")
        seen.add(ref)
        outcome_counts[what] += 1
        require(set(item.get("原图对应旧附件", {})) <= set(item["原图"]),
                f"{key} {fact} 旧附件没有对应的原图")
        for img in item["原图"]:
            src = (key, img)
            require(src in expected_photos, f"{key} 不明原图 {img}")
            covered[src] += 1
            for old in item.get("原图对应旧附件", {}).get(img, []):
                loc = (key, old)
                require(loc in historical and originals[src] == historical[loc],
                        f"{key} 旧附件内容与原图不符 {old} / {img}")
                attached[loc] += 1
        if what in {"原有", "补回", "扩充"}:
            require(where and references.get(ref) == where, f"{key} {fact} 未对应到稿件 {where}")
            taken.add(ref)
        elif what == "跨篇并入":
            partner = (item["并入原编号"], item.get("并入发现", fact))
            require(key != partner[0] and where and references.get(partner) == where,
                    f"{key} {fact} 跨篇无去向 {where}")
        else:
            require(what in {"不发", "待核"} and not where, f"{key} {fact} 取舍不清或误入稿件")
    require(seen == expected, f"下列发现未逐项决定 {sorted(expected - seen)}")
    require(taken == set(references), f"稿件中出现未选项 {sorted(set(references) - taken)}")
    require(set(covered) == expected_photos, f"原图未核对 {sorted(expected_photos - set(covered))}")
    require(set(attached) == set(historical), f"旧附件未核对 {sorted(set(historical) - set(attached))}")
    counts = {"论文": len(inventory), "取舍": len(seen), "原案与跨篇图次": len(covered),
              "原图去重": len(set(originals.values())), "历史图次": len(attached),
              "本地成稿": len(target_doi), "成稿段落": len(set(references.values()))}
    for key, n in data.get("核对基数", {}).items():
        require(counts.get(key) == n, f"{key} 数量已变，请核对原始清单")
    check_public(batch, drafts)
    return counts, dict(outcome_counts)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("batch", type=Path, help="重审目录")
    cli.add_argument("--workspace", type=Path, default=prepare.ROOT, help="私有工作区，重审目录相对此目录")
    args = cli.parse_args()
    try:
        root = prepare.workspace(args.workspace)
        args.batch = prepare.local(root, args.batch)
        f = resolve(args.batch, "双语稿/旧案清单.json")
        counts, decisions = validate(json.loads(f.read_text("utf-8-sig")), args.batch, root)
    except (KeyError, OSError, ValueError, TypeError) as error:
        cli.error(str(error))
    print("核对通过。已检查清单、原图、历史附件、双语稿及本批提供的拟发英文副本。")
    print(counts)
    print(decisions)


if __name__ == "__main__":
    main()
