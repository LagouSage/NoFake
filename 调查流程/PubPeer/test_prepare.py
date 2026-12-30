"""只用临时文件和虚构论文测试，不接触站点或实际投稿目录。"""
import csv
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote

from PIL import Image

import prepare


def row(n=1, name="A01", kind="原始数据", finding="A01"):
    return (f"| {n} | {finding} | {kind} | [{name}](<英文海报/{name}.png>) "
            f"| [{name}](<中文海报/{name}.png>) |")


class LocalChecks(unittest.TestCase):
    def setUp(self):
        self.sandbox = TemporaryDirectory()
        self.addCleanup(self.sandbox.cleanup)
        self.root = Path(self.sandbox.name).resolve()
        self.article = self.root / "本地样稿"
        self.draft = self.article / prepare.DRAFT
        self.out = self.root / "PubPeer_测试"
        # 直接读文档里的模板，避免说明与解析方式分离。
        guide = Path(__file__).with_name("评论与上传.md").read_text("utf-8")
        template = guide.split("```md\n")[1].split("\n```")[0]
        self.en, self.zh = re.findall(r"^> (.+)$", guide, re.M)[:2]
        self.text = (template.replace("（论文英文题名）", "Example A & B")
                     .replace("10.1234/example", "10.0000/Fiction")
                     .replace("（英文正文）", self.en).replace("（中文对应段落）", self.zh))
        self.make_pair("A01", "white")
        self.save(self.text)

    def make_pair(self, name, color):
        for lang in ("英文", "中文"):
            path = self.article / (lang + "海报") / (name + ".png")
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (2520, 1400), color).save(path)

    def save(self, text):
        self.draft.write_text(text, encoding="utf-8")

    def test_workspace_boundary(self):
        self.assertEqual(prepare.local(self.root, Path("本地样稿")), self.article)
        with self.assertRaises(ValueError):
            prepare.local(self.root, Path("../outside"))
        with self.assertRaises(ValueError):
            prepare.workspace(prepare.PROJECT)

    def test_export_named_photos_only(self):
        self.make_pair("A01b", "blue")
        self.make_pair("无关图", "red")
        self.save(self.text + "\n" + row(name="A01b"))
        papers, skips = prepare.collect([self.article], self.root)
        self.assertFalse(skips)
        self.assertFalse(self.out.exists())
        prepare.export_batch(papers, self.out)
        folder = self.out / "P001"
        self.assertEqual({p.name for p in folder.iterdir()}, {"A01.png", "A01b.png", "comment.txt"})
        self.assertEqual((folder / "comment.txt").read_text("utf-8").strip(), self.en)
        page = (self.out / "图文核对.html").read_text("utf-8")
        self.assertIn("Example A &amp; B", page)
        self.assertNotIn(self.zh, page)
        self.assertNotIn("无关图", page)
        self.assertLess(page.index("A01.png"), page.index("A01b.png"))
        for address in re.findall(r'(?:src|href)="([^"#]+)"', page):
            self.assertTrue((self.out / unquote(address)).is_file())
        with (self.out / "提交进度.tsv").open(encoding="utf-8-sig") as src:
            receipt, = csv.DictReader(src, delimiter="\t")
        self.assertEqual(receipt["来源范围"], self.draft.relative_to(self.root).as_posix())
        self.assertEqual((receipt["配图数"], receipt["状态"], receipt["评论直达链接"]), ("2", "未提交", ""))
        with self.assertRaises(FileExistsError):
            prepare.export_batch(papers, self.out)

    def test_field_and_category(self):
        for field, kind in [("生命科学", "图像复用"), ("计算研究", "核心错误"), ("其他研究", "核心错误")]:
            with self.subTest(field=field, kind=kind):
                self.save(self.text.replace("领域 生命科学", "领域 " + field).replace("原始数据", kind))
                self.assertEqual(prepare.read_paper(self.draft).doi, "10.0000/fiction")

    def test_arxiv_identifiers_for_cs_papers(self):
        cs_draft = (self.text.replace("领域 生命科学", "领域 计算研究")
                    .replace("原始数据", "核心错误")
                    .replace("10.0000/Fiction", "arXiv:2403.19926v2"))
        self.save(cs_draft)
        self.assertEqual(prepare.read_paper(self.draft).doi, "arxiv:2403.19926")
        self.assertEqual(prepare.doi_key("https://arxiv.org/abs/2403.19926v1"), "arxiv:2403.19926")
        self.assertEqual(prepare.doi_key("https://doi.org/10.48550/arXiv.2403.19926"), "arxiv:2403.19926")
        self.assertEqual(prepare.doi_key("arXiv:cs/0601001v1"), "arxiv:cs/0601001")
        for bad in ("arXiv:0000.00000", "arXiv:2413.12345", "arXiv:2403.00000", "arXiv:2403.19926v0"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                prepare.doi_key(bad)
        (self.root / "案件目录.md").write_text(
            "| arXiv:2403.19926 | [记录](https://pubpeer.com/publications/TEST#comment-456) |", "utf-8")
        self.assertFalse(prepare.collect([self.draft], self.root)[0])

    def test_exclude_weak_or_broken_drafts(self):
        variants = [
            "# 旧版全稿\n## English\nAll findings",
            self.text.replace("原始数据", "统计复算"),
            self.text.replace("原始数据", "核心错误"),
            self.text.replace("原始数据", "候选"),
            self.text.replace("10.0000/Fiction", "10.1234/example"),
            self.text.replace(self.zh, ""),
            self.text.replace(self.en, "Evidence of misconduct."),
            self.text.replace(self.en, "See ![extra](file:///example/private.png)"),
            self.text.replace(self.en, self.en + "\n\nAn unrelated point."),
            self.text.replace("英文海报/A01", "英文海报/../中文海报/A01"),
            self.text.replace("| 1 |", "| 2 |"),
            self.text + "\n" + row(),
        ]
        for i, bad in enumerate(variants):
            with self.subTest(i=i):
                self.save(bad)
                papers, skips = prepare.collect([self.draft], self.root)
                self.assertTrue(skips)
                self.assertFalse(papers)
                prepare.export_batch(papers, self.out)
                self.assertFalse(self.out.exists())

    def test_missing_and_wrong_photo(self):
        twin = self.article / "中文海报" / "A01.png"
        Image.new("RGB", (30, 50)).save(twin)
        self.assertRaises(ValueError, prepare.read_paper, self.draft)
        twin.unlink()
        self.assertRaises(FileNotFoundError, prepare.read_paper, self.draft)

    def test_history_and_duplicate_paths(self):
        other = self.article / "另一份稿.md"
        other.write_text(self.text.replace("10.0000/Fiction", "https://doi.org/10.0000/fiction"), "utf-8")
        papers, skips = prepare.collect([self.article, self.draft], self.root)
        self.assertEqual((len(papers), len(skips)), (1, 1))
        papers, skips = prepare.collect([self.draft, other], self.root)
        self.assertFalse(papers)
        self.assertIn("合并", skips[0])
        self.out.mkdir()
        table = self.out / "提交进度.tsv"
        for state in ["拒绝", "退回修改", "结果待核", "已提交，待审核", "已公开", "已有同内容评论，跳过"]:
            with self.subTest(state=state):
                table.write_text("DOI\t状态\n10.0000/fiction\t" + state + "\n", encoding="utf-8-sig")
                self.assertFalse(prepare.collect([self.article], self.root)[0])

    def test_history_in_navigation_only(self):
        (self.root / "案件目录.md").write_text(
            "| 10.0000/fiction | [记录](https://pubpeer.com/publications/TEST#comment-123) |", "utf-8")
        self.assertFalse(prepare.collect([self.draft], self.root)[0])

    def test_partial_batch(self):
        bad = self.article / "弱线索.md"
        bad.write_text(self.text.replace("原始数据", "仅图读"), "utf-8")
        papers, skips = prepare.collect([bad, self.draft], self.root)
        self.assertEqual((len(papers), len(skips)), (1, 1))
        prepare.export_batch(papers, self.out)
        self.assertTrue((self.out / "P001" / "comment.txt").exists())

    def test_across_papers(self):
        other = self.article / "模拟另一篇.md"
        repeated = self.text.replace(self.en, "Could the authors clarify the error bars?")
        self.save(repeated)
        other.write_text(repeated.replace("10.0000/Fiction", "10.0000/other"), encoding="utf-8")
        papers, skipped = prepare.collect([self.draft, other], self.root)
        self.assertFalse(skipped)
        self.assertEqual(len(papers), 2)
        for paper in papers:
            notes = " ".join(paper.warnings)
            for phrase in ["英文配图相同", "英文正文相同", "could the authors", "统计复算"]:
                self.assertIn(phrase, notes)

    def test_change_after_review(self):
        paper = prepare.read_paper(self.draft)
        self.make_pair("A01", "red")
        self.assertRaisesRegex(ValueError, "图片已变动", prepare.export_batch, [paper], self.out)
        self.assertFalse(self.out.exists())

    def test_inline_order_and_tone(self):
        self.make_pair("图 B#2", "blue")
        second = "Could the authors explain this? Could the authors elaborate?"
        text = self.text.replace(self.en, self.en + "\n\n" + second)
        text = text.replace(self.zh, self.zh + "\n\n第二段。")
        self.save(text + "\n" + row(2, "图 B#2", "图像复用", "A02"))
        paper = prepare.read_paper(self.draft)
        self.assertTrue(any("套话" in s for s in paper.warnings))
        prepare.export_batch([paper], self.out)
        page = (self.out / "图文核对.html").read_text("utf-8")
        self.assertLess(page.index(self.en), page.index("A01.png"))
        self.assertLess(page.index("A01.png"), page.index(second))
        self.assertLess(page.index(second), page.index("%232.png"))
        self.save(text)
        self.assertRaisesRegex(ValueError, "没有对应证据图", prepare.read_paper, self.draft)


if __name__ == "__main__":
    unittest.main()
