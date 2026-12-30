"""从逐篇复核过的双语稿整理本地核对页。只处理明列的文件，不联网。"""
import argparse
import csv
import hashlib
import re
from dataclasses import dataclass
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

from PIL import Image

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "workspace"


def workspace(path):
    root = path.resolve(strict=True)
    if not root.is_dir() or (root.is_relative_to(PROJECT) and not root.is_relative_to(ROOT)):
        raise ValueError("请使用 workspace/ 或仓库外的私有工作区")
    return root


def local(root, path):
    target = (root / path).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError("路径超出私有工作区")
    return target


DRAFT = "PubPeer评论_中英文.md"
FIELDS = ["编号", "案卷", "DOI", "状态", "配图数", "PubPeer", "题名", "评论直达链接",
          "来源范围", "核对时间", "站内原状态及反馈"]
TABLE = ["段落", "发现", "类别", "英文图", "中文图"]
CATEGORIES = {"生命科学": {"原始数据", "图像复用"},
              "计算研究": {"原始数据", "图像复用", "核心错误"},
              "其他研究": {"原始数据", "图像复用", "核心错误"}}


def doi_key(value):
    """同一 DOI 或无 DOI 论文的 arXiv 标识可能有网址、前缀、版本号或大小写差异。"""
    text = value.strip()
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
        raise ValueError("需核实 arXiv 标识，不能使用无效月份、零号或占位标识")
    doi = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi\s*:\s*)", "", text, flags=re.I)
    if not re.fullmatch(r"10\.\d{4,9}/[^\s<>]+", doi) or doi.casefold() == "10.1234/example":
        raise ValueError("需核实 DOI，不能使用示例或占位标识")
    return doi.casefold()


def history(root):
    """有旧回执、待核动作或拒稿的论文不进新批次。另查只有导航记录的单篇。"""
    seen = {}
    for table in sorted(root.glob("*/提交进度.tsv")):
        local(root, table.resolve())
        with table.open(encoding="utf-8-sig", newline="") as src:
            rows = csv.DictReader(src, delimiter="\t")
            if not {"DOI", "状态"}.issubset(rows.fieldnames or []):
                raise ValueError(f"无法识别旧进度表 {table}")
            for row in rows:
                status = (row["状态"] or "").strip()
                if status in {"未提交", "本地成稿"} and not row.get("评论直达链接"):
                    continue
                seen[doi_key(row["DOI"] or "")] = f"{table.parent.name}（{status or '结果待核'}）"
    index = root / "案件目录.md"
    if index.is_file():
        local(root, index.resolve())
        for line in index.read_text("utf-8-sig").splitlines():
            if not re.search(r"pubpeer\.com/publications/[^)\s]+#(?:comment-)?\d+", line, re.I):
                continue
            doi = re.search(
                r"10\.\d{4,9}/[^\s\]|)<>]+|https?://(?:www\.|export\.)?arxiv\.org/(?:abs|pdf)/[^\s\]|)<>]+|"
                r"arxiv\s*:\s*[^\s\]|)<>]+",
                line, re.I)
            if doi:
                try:
                    seen.setdefault(doi_key(doi[0]), "案件目录中的既有评论")
                except ValueError:
                    pass
    return seen


def photo(base, cell, lang):
    """仅接受该篇相应海报目录内的单个实际 PNG，核对文件内容和尺寸。"""
    match = re.fullmatch(r"\[[^\]]+\]\(<" + lang + r"海报/([^/\\<>:]+\.png)>\)", cell, re.I)
    if not match:
        raise ValueError(f"{lang}图链接与模板不符，须从本篇{lang}海报目录选图")
    path = base / (lang + "海报") / match[1]
    if not path.resolve(strict=True).is_relative_to(base):
        raise ValueError(f"图片路径越出案卷 {path}")
    with Image.open(path) as im:
        if im.format != "PNG" or im.size != (2520, 1400) or im.is_animated:
            raise ValueError(f"{path.name} 应为 2520 × 1400 的静态 PNG")
        if any(k.lower() in {"author", "exif", "creator", "comment", "description"} for k in im.info):
            raise ValueError(f"{path.name} 有额外作者或说明元数据，先核查")
        im.verify()
    return path


@dataclass
class Paper:
    file: Path
    title: str
    doi: str
    paragraphs: list[str]
    figures: list[list[Path]]
    hashes: dict[Path, bytes]
    warnings: list[str]


def paragraphs(body):
    return [p.strip() for p in re.split(r"\n\s*\n", body.strip()) if p.strip()]


def read_paper(file):
    """拒绝直接打包旧全稿。段落、发现和图须逐项对应。"""
    file = file.resolve(strict=True)
    raw = file.read_text("utf-8-sig").strip()
    sections = re.split(r"(?m)^##[ \t]+(.+?)\s*$", raw)
    if sections[1::2] != ["English", "中文", "配图与核对（不上传）"]:
        raise ValueError("旧稿或段落不符，请先筛选，按现行模板整理")
    header = re.fullmatch(r"# (.+?)\n+DOI[ ：:]+([^\n]+)\n领域[ ：:]+([^\n]+)", sections[0].strip())
    if not header or header[3].strip() not in CATEGORIES:
        raise ValueError("缺少英文题名、DOI 或有效领域")
    title, doi, field = [v.strip() for v in header.groups()]
    key = doi_key(doi)
    en, zh = paragraphs(sections[2]), paragraphs(sections[4])
    if not en or len(en) != len(zh) or not all(re.search(r"[\u3400-\u9fff]", p) for p in zh):
        raise ValueError("英文和中文正文须逐段对应，不能为空")
    if re.search(r"[\u3400-\u9fff]|!\[|file:|[A-Za-z]:\\|\.png\b|<!--|<img\b|^#", sections[2], re.I | re.M):
        raise ValueError("英文含有中文、标题、路径或插图标记，请移到正文外")
    if re.search(r"\b(?:fraud(?:ulent)?|fabricat(?:e|ed|ion)|misconduct|falsifi(?:ed|cation))\b",
                 sections[2], re.I):
        raise ValueError("核对可能的指控性用语，只陈述可核实的记录或图像关系")
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")]
            for line in sections[6].strip().splitlines() if line.strip()]
    if len(rows) < 3 or rows[0] != TABLE or len(rows[1]) != 5 or not all(
            re.fullmatch(r":?-{3,}:?", c) for c in rows[1]):
        raise ValueError("缺少配图表或表头不符")
    figures = [[] for _ in en]
    facts = {}
    hashes = {}
    previous = 0
    for row in rows[2:]:
        if len(row) != 5 or not row[0].isdecimal():
            raise ValueError("配图表须逐行列明段号、发现、类别和双语图")
        number, fact, kind, english, chinese = row
        n = int(number)
        if n < 1 or n > len(en) or n < previous or not fact or kind not in CATEGORIES[field]:
            raise ValueError(f"请复核第 {number} 段的顺序或类别（{field}，{kind}）")
        if fact in facts and facts[fact] != (n, kind):
            raise ValueError(f"同一发现 {fact} 需合并在同一段、同一类别")
        facts[fact] = (n, kind)
        previous = n
        img = photo(file.parent, english, "英文")
        twin = photo(file.parent, chinese, "中文")
        if img.name != twin.name:
            raise ValueError(f"第 {n} 段中英文图文件名不一致")
        digest = hashlib.sha256(img.read_bytes()).digest()
        if digest in hashes.values():
            raise ValueError(f"同图重复引用 {img.name}")
        hashes[img] = digest
        figures[n - 1].append(img)
    if not all(figures):
        raise ValueError("存在没有对应证据图的段落")
    warnings = []
    if len(en) > 1 or any(len(group) > 1 for group in figures):
        warnings.append("逐项确认额外段落或图片有独立信息")
    if any(len(p.split()) > 150 or p.count("?") > 1 for p in en):
        warnings.append("检查长段或连续追问，保留必要上下文")
    if sections[2].lower().count("could the authors") > 1 or re.search(
            r"\bI have (?:several|\w+) questions\b|^(\*\*)?[A-Z]\d+(?:-\d+)?[. )]",
            sections[2], re.I | re.M):
        warnings.append("去掉套话或内部编号，直接说明哪两处有问题")
    if field == "生命科学" and re.search(
            r"\b(?:error[- ]bars?|bar heights?|digitized|recalculated|SEM|p[- ]values?)\b",
            sections[2], re.I):
        warnings.append("核实证据来自原始记录或原图复用，移除仅靠读图或统计复算的内容")
    return Paper(file, title, key, en, figures, hashes, warnings)


def compare_papers(papers):
    """同一张图可能用于跨篇对照。提示核实，不把文件重复认作论文中的复用。"""
    groups = {}
    for paper in papers:
        text = " ".join(paper.paragraphs).casefold()
        for digest in paper.hashes.values():
            groups.setdefault(("英文配图相同", digest), []).append(paper)
        for phrase in ("could the authors", "i have several questions", "please provide the raw data"):
            if phrase in text:
                groups.setdefault((f"重复使用 “{phrase}”", phrase), []).append(paper)
        groups.setdefault(("英文正文相同", " ".join(text.split())), []).append(paper)
    for (reason, _), group in groups.items():
        if len(group) < 2:
            continue
        for paper in group:
            other = group[1] if paper is group[0] else group[0]
            msg = f"与 {other.doi} 等共 {len(group)} 篇{reason}，请复核"
            if msg not in paper.warnings:
                paper.warnings.append(msg)


def collect(inputs, root):
    """逐篇处理。部分稿件需重审时，仍保留同批其他可用稿件。"""
    known = history(root)
    selected, skipped = {}, []
    duplicates = set()
    for path in inputs:
        draft = path / DRAFT if path.is_dir() else path
        try:
            article = read_paper(local(root.resolve(), draft.resolve()))
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            skipped.append(f"{draft} — {exc}")
            continue
        key = article.doi
        if key in known:
            skipped.append(f"{key} — 已有记录 {known[key]}，需核旧帖与新增事实，不重投")
        elif key in duplicates:
            skipped.append(f"{key} — 同批多份稿，先合并")
        elif key in selected:
            if article.file != selected[key].file:
                duplicates.add(key)
                del selected[key]
                skipped.append(f"{key} — 同批多份稿，先合并")
            else:
                skipped.append(f"{key} — 已纳入，重复路径跳过")
        else:
            selected[key] = article
    papers = list(selected.values())
    compare_papers(papers)
    return papers, skipped


HTML = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PubPeer 本地图文核对</title>
<style>
body{max-width:960px;margin:3rem auto;padding:0 5%;font:16px/1.6 system-ui;color:#20333d}
h1{font-size:1.65rem} h2{font-size:1.25rem;line-height:1.35}
a{color:#00625f;text-underline-offset:.2em} pre{white-space:pre-wrap;font:18px/1.55 Georgia,serif}
section{border-top:2px solid #267873;margin-top:2em;padding-top:1em}
img{max-width:100%;height:auto} small{color:#526673} aside{color:#805111}
pre,body{overflow-wrap:anywhere} figure{margin:.5em 0 1.5em}
</style><body><h1>PubPeer 本地图文核对</h1>
<p>此页仅用于核对。英文段落下方依次是该段的图。点击可看原图，提交状态以同目录的进度表为准。</p>"""


def export_batch(papers, out):
    """只复制选中的英文图，写入新目录，不改论文和既有记录。"""
    if not papers:
        return
    if out.exists():
        raise FileExistsError(f"已有同名批次，先查原进度，不覆盖 {out}")
    with TemporaryDirectory(dir=out.parent) as tmp:
        batch = Path(tmp) / "batch"
        batch.mkdir()
        page = [HTML, "<ol>"]
        rows = []
        articles = []
        for index, paper in enumerate(papers, 1):
            code = f"P{index:03d}"
            folder = batch / code
            folder.mkdir()
            total = sum(map(len, paper.figures))
            page.append(f'<li><a href="#{code}">{escape(paper.title)}</a> · {total} 图</li>')
            articles.append(f'<section id="{code}"><small>{code} · {escape(paper.doi)} · {total} 图</small>'
                            f'<h2>{escape(paper.title)}</h2><a href="{code}/comment.txt">英文纯文本</a>')
            for warning in paper.warnings:
                articles.append(f"<aside>{escape(warning)}</aside>")
            (folder / "comment.txt").write_text("\n\n".join(paper.paragraphs) + "\n", encoding="utf-8")
            for paragraph, group in zip(paper.paragraphs, paper.figures, strict=True):
                articles.append(f'<pre lang="en">{escape(paragraph)}</pre>')
                for path in group:
                    dst = folder / path.name
                    data = path.read_bytes()
                    if hashlib.sha256(data).digest() != paper.hashes[path]:
                        raise ValueError(f"核对后图片已变动，请重新检查 {path}")
                    with dst.open("xb") as dest:
                        dest.write(data)
                    uri = code + "/" + quote(dst.name)
                    articles.append(f'<figure><a href="{uri}"><img loading="lazy" src="{uri}" '
                                    f'alt="{escape(dst.name)}"></a><figcaption><small>'
                                    f'{escape(dst.name)}</small></figcaption></figure>')
            articles.append("</section>")
            rows.append([code, paper.file.parent.name, paper.doi, "未提交", total, "", paper.title, "",
                         paper.file.relative_to(out.parent.resolve()).as_posix(), "", ""])
        page.extend(["</ol>", *articles, "</body></html>"])
        (batch / "图文核对.html").write_text("\n".join(page), encoding="utf-8")
        with (batch / "提交进度.tsv").open("w", encoding="utf-8-sig", newline="") as dst:
            writer = csv.writer(dst, delimiter="\t")
            writer.writerow(FIELDS)
            writer.writerows(rows)
        batch.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="明确选中的论文目录或筛选后的双语 Markdown 稿")
    parser.add_argument("--out", type=Path, help="新建的批次目录，省略时只检查")
    parser.add_argument("--workspace", type=Path, default=ROOT, help="私有工作区，输入和输出相对此目录")
    args = parser.parse_args()
    try:
        root = workspace(args.workspace)
        if args.out:
            args.out = local(root, args.out)
            if args.out.parent != root:
                raise ValueError("批次必须放在工作区第一层，以便下次查重")
        papers, skipped = collect([local(root, p) for p in args.inputs], root)
        for msg in skipped:
            print("排除或待核", msg)
        for paper in papers:
            print(paper.doi, f"{len(paper.paragraphs)} 段，{sum(map(len, paper.figures))} 图")
            for msg in paper.warnings:
                print("  提醒", msg)
        if args.out and papers:
            export_batch(papers, args.out.resolve())
            print("本地核对页", (args.out / "图文核对.html").resolve())
        print(f"本地可核 {len(papers)} 篇，排除或待核 {len(skipped)} 项。未联网，未提交。")
        return 1 if skipped else 0
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
