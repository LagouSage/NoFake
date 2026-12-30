"""使用合成清单测试汇总数字与计算机指标（Precision/Recall/F1/IoU）核查。"""
import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import summaries


class SummaryChecks(unittest.TestCase):
    def run_rows(self, header, rows):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "claims.csv"
            with src.open("w", encoding="utf-8", newline="") as fp:
                writer = csv.writer(fp)
                writer.writerow(header)
                writer.writerows(rows)
            return summaries.check_file(src)

    def test_existing_auc_percent_grim_and_matrix(self):
        records = self.run_rows(
            ["paper", "location", "kind", "pos", "neg", "value", "n", "count", "mean", "sd"],
            [
                ["P01", "表A", "auc", "7", "10", "0.762", "", "", "", ""],
                ["P01", "表B", "percent", "", "", "40.0%", "55", "22", "", ""],
                ["P02", "表C", "grim", "", "", "", "12", "", "7.3", "2.51"],
            ],
        )
        self.assertEqual([r["status"] for r in records], ["inconsistent", "compatible", "inconsistent"])

    def test_prf1_rational_interval_without_sample_size(self):
        records = self.run_rows(
            ["location", "kind", "precision", "recall", "f1", "iou"],
            [
                # 0.80 与 0.70 的真实 F1≈74.67%、IoU≈59.57%
                ["表1第1行", "prf1", "80.0%", "70.0%", "74.7%", "59.6%"],
                # 手工调高 F1 至 78.2%，任意样本量下有理数区间均无解
                ["表1第2行", "prf1", "80.0%", "70.0%", "78.2%", ""],
                # F1 与 IoU 违背 IoU = F1 / (2 - F1)
                ["表1第3行", "prf1", "", "", "80.0%", "55.0%"],
                # 仅给 Precision=50% 与 F1=80%，超过理论上限 2P/(1+P)=66.7%
                ["表1第4行", "prf1", "50.0%", "", "80.0%", ""],
                # 全零边界（TP=0，FP≥1，FN≥1）相容
                ["表1第5行", "prf1", "0.0%", "0.0%", "0.0%", "0.0%"],
            ],
        )
        self.assertEqual(
            [r["status"] for r in records],
            ["compatible", "inconsistent", "inconsistent", "inconsistent", "compatible"],
        )

    def test_prf1_integer_lattice_with_pos_and_neg(self):
        records = self.run_rows(
            ["location", "kind", "pos", "neg", "precision", "recall", "f1", "iou", "accuracy", "tp", "fp"],
            [
                # TP=7, FN=3, FP=3, TN=17 -> P=70.0%, R=70.0%, F1=70.0%, IoU=53.8%, Acc=80.0%
                ["表2可行", "prf1", "10", "20", "70.0%", "70.0%", "70.0%", "53.8%", "80.0%", "", ""],
                # pos=10 且 R=70.0% 锁定 TP=7；7/(7+FP) 相邻值为 77.8% 与 70.0%，无法舍入到 75.0%
                ["表2整数无解", "prf1", "10", "", "75.0%", "70.0%", "72.4%", "", "", "", ""],
                # TP=0 且限定 neg=0（即 FP=0）时，精确率 0/0 无定义，不可兼容 0.0%
                ["表2零分母", "prf1", "5", "0", "0.0%", "0.0%", "0.0%", "", "", "0", "0"],
            ],
        )
        self.assertEqual([r["status"] for r in records], ["compatible", "inconsistent", "inconsistent"])
        self.assertIn("TP/FN/TN/FP=7/3/17/3", records[0]["calculation"])

    def test_prf1_validation_and_cli_formula_guard(self):
        records = self.run_rows(
            ["location", "kind", "precision", "recall", "accuracy"],
            [
                ["缺F1和pos", "prf1", "80.0%", "70.0%", ""],
                ["缺neg算acc", "prf1", "80.0%", "70.0%", "85.0%"],
            ],
        )
        self.assertEqual([r["status"] for r in records], ["invalid", "invalid"])

        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.csv"
            out = Path(tmp) / "out.csv"
            src.write_text("location,kind,precision,recall,f1\n=危险表名,prf1,80.0%,70.0%,74.7%\n",
                           encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", str(Path(summaries.__file__)),
                 str(src), "--out", str(out)],
                capture_output=True, text=True, encoding="utf-8",
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("'=危险表名", out.read_text(encoding="utf-8-sig"))

    def test_average_macro_weighted_and_fold_sd(self):
        records = self.run_rows(
            ["location", "kind", "values", "mean", "sd", "weights", "ddof"],
            [
                # 4 类 IoU 的真实均值 80.70%，刊出 mIoU=80.7% 相容
                ["分割表mIoU正常", "average", "81.2%;74.5%;88.0%;79.1%", "80.7%", "", "", ""],
                # 手工把粗体 mIoU 改为 82.4%，超出所有分项舍入区间上界 80.75%
                ["分割表mIoU改高", "average", "81.2%;74.5%;88.0%;79.1%", "82.4%", "", "", ""],
                # 按各类支持度加权平均：(100*80 + 300*60)/400 = 65.0%
                ["加权F1正常", "average", "80.0%;60.0%", "65.0%", "", "100;300", ""],
                # 5 折交叉验证 AUC：均值≈0.822，样本 SD(ddof=1)≈0.01739
                ["五折均值SD相容", "average", "0.812;0.835;0.798;0.824;0.841", "0.822", "0.017", "", "1"],
                # 同一批 5 折分数却报告极小 SD=0.002，与各折离散度矛盾
                ["五折SD过小矛盾", "average", "0.812;0.835;0.798;0.824;0.841", "0.822", "0.002", "", "1"],
                # 混合百分号与小数应判定为 invalid，防止量纲错配静默放行
                ["量纲混写拦截", "average", "81.2%;74.5%", "0.779", "", "", ""],
            ],
        )
        self.assertEqual(
            [r["status"] for r in records],
            ["compatible", "inconsistent", "compatible", "compatible", "inconsistent", "invalid"],
        )


if __name__ == "__main__":
    unittest.main()
