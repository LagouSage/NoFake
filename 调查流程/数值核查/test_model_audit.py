"""测试 AI 与计算研究的划分泄漏、逐例与折外指标复算、静态代码及零执行权重核查。"""
from __future__ import annotations

import io
import json
from pathlib import Path
import pickle
import struct
from tempfile import TemporaryDirectory
import unittest
import zipfile

from PIL import Image

import model_audit


def _write_safetensors(path: Path, tensors: dict[str, bytes]) -> None:
    header: dict[str, object] = {}
    cursor = 0
    payload = bytearray()
    for name, raw in tensors.items():
        header[name] = {"dtype": "F32", "shape": [len(raw) // 4], "data_offsets": [cursor, cursor + len(raw)]}
        payload.extend(raw)
        cursor += len(raw)
    h_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as fp:
        fp.write(struct.pack("<Q", len(h_bytes)))
        fp.write(h_bytes)
        fp.write(payload)


class ModelAuditChecks(unittest.TestCase):
    def test_three_layer_split_leakage_patient_and_image_pixels(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            media = root / "images"
            (media / "train").mkdir(parents=True)
            (media / "test").mkdir(parents=True)

            # 同一幅图像分别保存为 PNG 与无损 BMP（文件名、字节哈希均不同，但解码像素一致）
            img = Image.new("RGB", (8, 8), (42, 99, 180))
            img.putpixel((2, 3), (250, 10, 20))
            img.save(media / "train" / "scan_a.png", format="PNG")
            img.save(media / "test" / "case_x.bmp", format="BMP")

            other = Image.new("RGB", (8, 8), (11, 22, 33))
            other.save(media / "test" / "case_y.png", format="PNG")

            split_csv = root / "fold3.csv"
            split_csv.write_text(
                "split,scan_file,patient_id,label\n"
                "train,train/scan_a.png,P001,1\n"
                "test,test/case_x.bmp,P001,1\n"
                "test,test/case_y.png,P002,0\n",
                encoding="utf-8",
            )
            planned = model_audit.plan_model(root, {
                "splits": [{
                    "id": "fold3",
                    "table": "fold3.csv",
                    "split_col": "split",
                    "id_col": "scan_file",
                    "group_col": "patient_id",
                    "label_col": "label",
                    "media_root": "images",
                }],
            })
            report = model_audit.run_planned(planned)
            self.assertEqual(report["status"], "inconsistent")
            kinds = {f["kind"] for f in report["splits"][0]["findings"]}
            self.assertIn("entity_group_leakage", kinds)
            self.assertIn("image_pixel_leakage", kinds)

    def test_pooled_vs_fold_mean_auc_and_eval_truncation(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 构造两折分数范围偏移：每折内部排序完全正序（各折 AUC=1.000），但合并折外混合后 AUC=0.750
            (root / "test_manifest.csv").write_text(
                "id,split\nS1,test\nS2,test\nS3,test\nS4,test\nS5,test\n",
                encoding="utf-8",
            )
            (root / "oof.csv").write_text(
                "id,fold,y_true,y_score\n"
                "S1,1,0,0.10\n"
                "S2,1,1,0.20\n"
                "S3,2,0,0.80\n"
                "S4,2,1,0.90\n",
                encoding="utf-8",
            )
            planned = model_audit.plan_model(root, {
                "splits": [{"id": "sp", "files": {"train": "oof.csv", "test": "test_manifest.csv"}, "id_col": "id"}],
                "predictions": [{
                    "id": "cv_binary",
                    "path": "oof.csv",
                    "task": "binary",
                    "id_col": "id",
                    "fold_col": "fold",
                    "split_ref": "sp",
                    "expect_split": "test",
                    "y_true": "y_true",
                    "y_score": "y_score",
                    "claims": {
                        "auc": "1.000",
                        "pooled_auc": "0.880",
                    },
                }],
            })
            report = model_audit.run_planned(planned)
            pred = report["predictions"][0]
            self.assertAlmostEqual(pred["pooled"]["auc"], 0.75)
            self.assertAlmostEqual(pred["fold_mean"]["auc"], 1.0)
            self.assertEqual(pred["claims"][0]["status"], "compatible")
            self.assertIn("与各折均值", pred["claims"][0]["detail"])
            self.assertEqual(pred["claims"][1]["status"], "inconsistent")
            p_kinds = {f["kind"] for f in pred["findings"]}
            self.assertIn("eval_denominator_truncated", p_kinds)

    def test_multiclass_macro_vs_micro_and_regression_r2_vs_corr_and_survival(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 大类 A 9 例全对，小类 B 1 例预测错为 A：accuracy/micro-F1=90.0%，真实 macro-F1≈47.37%
            rows = ["y_true,y_pred"] + ["A,A"] * 9 + ["B,A"]
            (root / "mc.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

            # 回归：预测恒比真值高 10（线性完全相关 r²=1.000，但 R² = 1 - SSE/SST < 0）
            (root / "reg.csv").write_text(
                "y_true,y_pred\n1.0,11.0\n2.0,12.0\n3.0,13.0\n4.0,14.0\n",
                encoding="utf-8",
            )

            # 生存：风险分数与早期事件一致，3 对可比对全部一致 -> C-index = 1.000
            (root / "surv.csv").write_text(
                "time,event,risk\n2.0,1,0.9\n5.0,1,0.6\n8.0,0,0.2\n",
                encoding="utf-8",
            )

            planned = model_audit.plan_model(root, {
                "predictions": [
                    {
                        "id": "mc",
                        "path": "mc.csv",
                        "task": "multiclass",
                        "y_true": "y_true",
                        "y_pred": "y_pred",
                        "claims": {"macro_f1": "90.0%"},
                    },
                    {
                        "id": "reg",
                        "path": "reg.csv",
                        "task": "regression",
                        "y_true": "y_true",
                        "y_pred": "y_pred",
                        "claims": {"r2": "1.000"},
                    },
                    {
                        "id": "surv",
                        "path": "surv.csv",
                        "task": "survival",
                        "time_col": "time",
                        "event_col": "event",
                        "score_col": "risk",
                        "claims": {"c_index": "1.000"},
                    },
                ],
            })
            report = model_audit.run_planned(planned)
            mc_rep, reg_rep, surv_rep = report["predictions"]
            self.assertEqual(mc_rep["status"], "inconsistent")
            self.assertIn("micro-F1/accuracy", mc_rep["claims"][0]["detail"])
            self.assertEqual(reg_rep["status"], "inconsistent")
            self.assertIn("皮尔逊相关系数平方 r²", reg_rep["claims"][0]["detail"])
            self.assertEqual(surv_rep["status"], "compatible")
            self.assertEqual(surv_rep["pooled"]["comparable_pairs"], 3)

    def test_static_code_and_zero_execution_checkpoint_forensics(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "train_pipeline.py").write_text(
                "from sklearn.preprocessing import StandardScaler\n"
                "from sklearn.model_selection import train_test_split\n"
                "from sklearn.metrics import f1_score\n"
                "from torch.utils.data import DataLoader\n"
                "\n"
                "def run(X, y, patient_id, model, state, test_ds):\n"
                "    scaler = StandardScaler()\n"
                "    X_scaled = scaler.fit_transform(X)\n"
                "    X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y)\n"
                "    model.load_state_dict(state, strict=False)\n"
                "    test_loader = DataLoader(test_ds, batch_size=32, drop_last=True)\n"
                "    test_f1 = f1_score(y_te, y_te, average='micro')\n"
                "    if test_f1 > 0.9:\n"
                "        best_ckpt = 'save'\n"
                "    return test_loader, best_ckpt\n"
                "\n"
                "class Evaluator:\n"
                "    REGEX = '\\s+'\n"
                "    def evaluate(self, model, ckpt):\n"
                "        model.load_state_dict(ckpt, strict=False)\n",
                encoding="utf-8",
            )

            ck1 = root / "baseline.safetensors"
            ck2 = root / "ablation.safetensors"
            raw_t = struct.pack("<4f", 0.1, -0.2, 0.3, 0.4)
            _write_safetensors(ck1, {"encoder.weight": raw_t, "head.weight": raw_t})
            _write_safetensors(ck2, {"encoder.weight": raw_t, "head.weight": raw_t})

            # 模拟一个 ZIP 格式的 PyTorch 权重包，验证不装 torch、不执行 pickle 即可静态审计
            pt_zip = root / "legacy.pt"
            buf = io.BytesIO()
            pickle.dump({"encoder.weight": "tensor_placeholder"}, buf, protocol=4)
            with zipfile.ZipFile(pt_zip, "w") as zf:
                zf.writestr("archive/data.pkl", buf.getvalue())
                zf.writestr("archive/data/0", raw_t)

            planned = model_audit.plan_model(root, {
                "code": {"paths": ["train_pipeline.py"], "group_aware": True},
                "checkpoints": [
                    {"id": "base", "path": "baseline.safetensors", "expected_keys": ["encoder.weight", "missing_fusion.weight"]},
                    {"id": "abl", "path": "ablation.safetensors"},
                    {"id": "pt", "path": "legacy.pt"},
                ],
            })
            report = model_audit.run_planned(planned)
            code_kinds = {f["kind"] for f in report["code"]["findings"]}
            self.assertIn("fit_before_split", code_kinds)
            self.assertIn("eval_dataloader_drop_last", code_kinds)
            self.assertIn("non_strict_state_dict", code_kinds)
            self.assertIn("test_set_selection", code_kinds)
            self.assertIn("random_split_with_entity_id", code_kinds)
            non_strict = [f for f in report["code"]["findings"] if f["kind"] == "non_strict_state_dict"]
            self.assertEqual(len(non_strict), 2, f"类方法与函数应各计一次，实际：{non_strict}")
            self.assertEqual(report["code"]["metric_calls"][0]["average"], "'micro'")

            ck_kinds = {f["kind"] for f in report["checkpoints"]["findings"]}
            self.assertIn("missing_expected_keys", ck_kinds)
            self.assertIn("identical_checkpoint_files", ck_kinds)

    def test_batch_integration_and_arxiv_canonical_doi(self) -> None:
        import batch
        from inputs import canonical_doi

        self.assertEqual(canonical_doi("arXiv:2403.19926v2"), "arxiv:2403.19926")
        self.assertEqual(canonical_doi("https://doi.org/10.48550/arXiv.2403.19926"), "arxiv:2403.19926")

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "splits.csv").write_text(
                "split,id,video_id\ntrain,frame_01.png,V01\ntest,frame_09.png,V01\n",
                encoding="utf-8",
            )
            (root / "claims.csv").write_text(
                "location,kind,precision,recall,f1\nTable1,prf1,80.0%,70.0%,79.0%\n",
                encoding="utf-8",
            )
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps({
                    "papers": [{
                        "id": "CS01",
                        "doi": "arXiv:2403.19926v1",
                        "files": [],
                        "summary": "claims.csv",
                        "model": {
                            "splits": [{
                                "id": "vid_split",
                                "table": "splits.csv",
                                "split_col": "split",
                                "id_col": "id",
                                "group_col": "video_id",
                            }],
                        },
                    }],
                    "options": {"rng_mode": "off", "audit_mode": "off"},
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            dest, jobs = batch.run(manifest, root / "out")
            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0]["summaries"], {"inconsistent": 1})
            self.assertEqual(jobs[0]["model"], {"inconsistent": 1})
            review_md = (dest / "复核-0001.md").read_text(encoding="utf-8")
            self.assertIn("## 模型、数据划分与代码核查", review_md)
            self.assertIn("entity_group_leakage", review_md)


if __name__ == "__main__":
    unittest.main()
