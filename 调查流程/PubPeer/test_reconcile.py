"""使用虚构证据和临时目录测试旧案核对程序。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import unittest
import subprocess
import sys

from PIL import Image

import prepare
import reconcile


class ReconcileTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.batch = self.root / "复审"
        self.draft = self.batch / "双语稿/P001" / prepare.DRAFT
        for lang in ("英文", "中文"):
            parent = self.draft.parent / (lang + "海报")
            parent.mkdir(parents=True)
            for i, color in enumerate(("white", "green"), 1):
                Image.new("RGB", (2520, 1400), color).save(parent / f"{i}.png")
        self.draft.write_text(
            "# Fictional sample\n\nDOI 10.7777/test\n领域 生命科学\n\n"
            "## English\n\nTwo columns.\n\nA lane.\n\n## 中文\n\n两列。\n\n泳道。\n\n"
            "## 配图与核对（不上传）\n\n| 段落 | 发现 | 类别 | 英文图 | 中文图 |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| 1 | A01、A03 | 原始数据 | [01](<英文海报/1.png>) | [01](<中文海报/1.png>) |\n"
            "| 2 | A06 | 图像复用 | [02](<英文海报/2.png>) | [02](<中文海报/2.png>) |\n",
            encoding="utf8")
        for rel in ("原案/英文海报", "跨案", "旧提交"):
            (self.root / rel).mkdir(parents=True)
        for rel in ("跨案/胶.png", "旧提交/旧03.png", "原案/英文海报/原表.png"):
            (self.root / rel).write_bytes(b"table" if "原表" in rel else b"image")
        source = {"原编号": "A", "DOI": "10.7777/test", "原发现": ["A01", "A03", "A06", "A07"],
                  "审阅编号": "P001", "旧批次目录": "旧提交", "案卷": "原案", "跨篇图": ["跨案/胶.png"]}
        decisions = []
        for fact, dest, img in [("A01", "P001/1", ["原表.png"]), ("A03", "P001/1", []),
                                ("A06", "P001/2", ["胶.png"]), ("A07", "", [])]:
            decisions.append({"原编号": "A", "发现": fact, "去向": dest, "原图": img,
                              "处理": "补回" if dest else "待核", "主题": "测试", "理由": "核对说明"})
        decisions[2]["原图对应旧附件"] = {"胶.png": ["旧03.png"]}
        self.data = {"论文": [source], "取舍": decisions}

    def check(self):
        return reconcile.validate(self.data, self.batch, self.root)

    def make_public_copy(self):
        base = self.batch / "拟发英文/P001"
        base.mkdir(parents=True)
        text = base / "comment.txt"
        text.write_bytes(b"Two columns.\n\nA lane.\n")
        stamp = hashlib.sha256(text.read_bytes())
        paths = []
        for i in (1, 2):
            item = base / f"{i}.png"
            contents = (self.draft.parent / "英文海报" / item.name).read_bytes()
            item.write_bytes(contents)
            paths.append(item.relative_to(self.batch).as_posix())
            stamp.update(contents)
        record = {"编号": "P001", "DOI": "10.7777/test",
                  "拟发正文": text.relative_to(self.batch).as_posix(),
                  "双语稿": self.draft.relative_to(self.batch).as_posix(),
                  "逐段英文图": paths, "公开版校验": stamp.hexdigest()}
        path = self.batch / "双语稿/批次信息.json"
        path.write_text(json.dumps({"核对范围": [record]}), encoding="utf8")
        return base, record, path

    def test_cli_in_private_workspace(self):
        def run(tool, *args):
            return subprocess.run(
                [sys.executable, "-B", "-X", "utf8", str(Path(__file__).with_name(tool)),
                 "--workspace", str(self.root), *args],
                capture_output=True, text=True, encoding="utf8")

        self.make_public_copy()
        (self.batch / "双语稿/旧案清单.json").write_text(json.dumps(self.data), "utf8")
        check = run("reconcile.py", "复审")
        self.assertEqual(check.returncode, 0, check.stderr)
        paper = "复审/双语稿/P001"
        preview = run("prepare.py", paper, "--out", "review")
        self.assertEqual(preview.returncode, 0, preview.stderr)
        self.assertTrue((self.root / "review/图文核对.html").is_file())
        table = self.root / "review/提交进度.tsv"
        text = table.read_text("utf-8-sig")
        self.assertNotIn(str(self.root.resolve()), text)
        table.write_text(text.replace("未提交", "待审"), "utf-8-sig")
        self.assertEqual(run("prepare.py", paper).returncode, 1)
        self.assertEqual(run("prepare.py", paper, "--out", "../outside").returncode, 2)

    def test_release_has_both_evidence_types(self):
        self.make_public_copy()
        self.assertEqual(self.check()[0]["成稿段落"], 2)

    def test_data_only_text_rejected(self):
        base, _, _ = self.make_public_copy()
        (base / "comment.txt").write_bytes(b"Two columns.\n")
        with self.assertRaisesRegex(ValueError, "拟发正文"):
            self.check()

    def test_public_order_must_follow_review(self):
        _, record, manifest = self.make_public_copy()
        record["逐段英文图"].reverse()
        manifest.write_text(json.dumps({"核对范围": [record]}), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "图序"):
            self.check()

    def test_replaced_public_image_with_same_name(self):
        base, _, _ = self.make_public_copy()
        (base / "2.png").write_bytes((base / "1.png").read_bytes())
        with self.assertRaisesRegex(ValueError, "拟发图与双语稿"):
            self.check()

    def test_editing_text_in_both_locations_changes_version(self):
        base, _, _ = self.make_public_copy()
        (base / "comment.txt").write_bytes(b"Two columns.\n\nA different lane.\n")
        old = self.draft.read_text(encoding="utf8")
        self.draft.write_text(old.replace("A lane.", "A different lane."), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "校验值"):
            self.check()

    def test_private_note_does_not_belong_in_public_copies(self):
        base, _, _ = self.make_public_copy()
        (base / "内部记录.md").write_bytes(b"private")
        with self.assertRaisesRegex(ValueError, "拟发英文文件不符"):
            self.check()

    def test_mapping_with_unassigned_poster(self):
        self.data["取舍"][2]["原图对应旧附件"]["孤图.png"] = ["旧03.png"]
        with self.assertRaisesRegex(ValueError, "旧附件没有对应的原图"):
            self.check()

    def test_renamed_cross_source_and_merged_findings(self):
        counts, outcomes = self.check()
        self.assertEqual((counts["成稿段落"], counts["历史图次"], outcomes["补回"]), (2, 1, 3))

    def test_missing_unillustrated_item(self):
        self.data["取舍"].pop()
        with self.assertRaisesRegex(ValueError, "A07"):
            self.check()

    def test_data_cannot_substitute_for_image(self):
        self.data["取舍"][2]["去向"] = "P001/1"
        with self.assertRaisesRegex(ValueError, "A06"):
            self.check()

    def test_untracked_old_attachment(self):
        (self.root / "旧提交/未知.png").write_bytes(b"extra")
        with self.assertRaisesRegex(ValueError, "旧附件未核对"):
            self.check()

    def test_wrong_photo_with_correct_name(self):
        (self.root / "旧提交/旧03.png").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "内容与原图不符"):
            self.check()

    def test_deleted_item_still_in_draft(self):
        self.data["取舍"][0].update({"处理": "不发", "去向": ""})
        with self.assertRaisesRegex(ValueError, "未选项"):
            self.check()

    def test_unassigned_new_original(self):
        (self.root / "原案/英文海报/补图.png").write_bytes(b"extra")
        with self.assertRaisesRegex(ValueError, "原图未核对"):
            self.check()

    def test_cross_reference_needs_retained_source(self):
        self.data["取舍"][3].update({"处理": "跨篇并入", "并入原编号": "B", "去向": "P002/1"})
        with self.assertRaisesRegex(ValueError, "跨篇无去向"):
            self.check()


if __name__ == "__main__":
    unittest.main()
