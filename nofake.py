"""NoFake | Local research integrity workflow. Run from the repository root."""

from __future__ import annotations

import argparse
from importlib import import_module, metadata
from pathlib import Path
import subprocess
import sys
import tempfile

from scripts import __version__

ROOT = Path(__file__).resolve().parent
TOOLS = ROOT / "调查流程" / "数值核查"
DEFAULT_WORK = ROOT / "workspace"
INDEX = """# 科研诚信核查 · 本地案件目录

请把收到的材料放在 inbox/ 。原件和检查结果仅留在此工作区。
示例是合成数据，不作为调查记录。

## 单篇调查

| 日期 | 标识与版本 | 案卷 | 图表与原件覆盖 | 复算及排除 | 缺件 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |

## PI 调查

| 日期 | 范围与身份依据 | 总览 | 篇数和配对覆盖 | 跨篇实证 | 缺件 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
"""


def init_workspace(folder: Path) -> Path:
    """只建缺少的文件夹和索引。再次运行不会覆盖已有记录。"""
    base = folder.resolve()
    if base.is_relative_to(ROOT) and not base.is_relative_to(DEFAULT_WORK):
        raise ValueError("Keep private files in workspace/ or outside the repository.")
    for name in ("inbox", "单篇调查", "PI调查"):
        (base / name).mkdir(parents=True, exist_ok=True)
    index = base / "案件目录.md"
    if not index.exists():
        with index.open("x", encoding="utf-8") as f:
            f.write(INDEX)
    elif not index.is_file():
        raise ValueError("The case index path is not a file.")
    return base


def check() -> int:
    """对照工具自己的依赖清单，实际导入计算库。"""
    modules = {"pillow": "PIL.Image", "scipy": "scipy.stats",
               "lxml": "lxml.etree", "opencv-python-headless": "cv2"}
    issues = 0
    print("Python", sys.version.split()[0])
    for line in (TOOLS / "requirements.txt").read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        package, expected = line.split("==")
        try:
            version = metadata.version(package)
            import_module(modules.get(package, package))
        except Exception as exc:
            print(f"FAIL {package}: {exc}")
            issues += 1
            continue
        same = version == expected
        print(f"OK   {package} {version}" if same else f"DIFF {package} {version}, expected {expected}")
        issues += int(not same)
    if issues:
        print("Use a dedicated environment and run python -m pip install -r requirements.txt")
    return int(bool(issues))


def execute(args: argparse.Namespace) -> int:
    if args.command == "init":
        print(init_workspace(args.workspace) / "案件目录.md")
        return 0
    if args.command == "check":
        return check()
    if args.command == "test":
        if check():
            return 1
        from check_annotations import check_files
        from scripts.demo import run_demo

        with tempfile.TemporaryDirectory(prefix="NoFake-") as temp:
            demo = run_demo(Path(temp).resolve(), show_paths=False)
            try:
                sheets = check_files(demo / "rng")
            except AssertionError as exc:
                raise RuntimeError("Workbook verification failed") from exc
            if not sheets or sum(s["marked"] for s in sheets) != 32:
                raise RuntimeError("Expected 32 annotated cells in the example workbook")
        for suite in (TOOLS, TOOLS.parent / "PubPeer"):
            result = subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "unittest",
                                     "discover", "-s", str(suite)])
            if result.returncode:
                return result.returncode
        print("PASS · 环境、合成数据核查、Excel 标注与本地评论核对均已通过")
        return 0
    if args.command == "scan":
        interpreter = [sys.executable, "-B", "-X", "utf8"]
        cmd = interpreter + [str(TOOLS / "batch.py"), str(args.manifest), "--out", str(args.out)]
        if args.fresh:
            cmd.append("--fresh")
        return subprocess.run(cmd).returncode
    if args.command == "model":
        interpreter = [sys.executable, "-B", "-X", "utf8"]
        cmd = interpreter + [str(TOOLS / "model_audit.py"), str(args.spec), "--out", str(args.out)]
        return subprocess.run(cmd).returncode
    if args.command == "demo":
        from scripts.demo import run_demo

        base = init_workspace(args.workspace)
        run_demo(base)
        return 0
    raise ValueError("Unknown command")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"NoFake v{__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("init", "Create a private workspace"),
                            ("demo", "Build two synthetic workbooks and verify the results")):
        part = sub.add_parser(name, help=help_text)
        part.add_argument("--workspace", type=Path, default=DEFAULT_WORK,
                          help="Local folder, defaults to workspace/ beside this script")
    sub.add_parser("check", help="Check versions and import the core packages")
    sub.add_parser("test", help="Check the environment and verify a synthetic review without using your files")
    scan = sub.add_parser("scan", help="Run the full numerical workflow from a reviewed manifest")
    scan.add_argument("manifest", type=Path)
    scan.add_argument("--out", type=Path, required=True)
    scan.add_argument("--fresh", action="store_true")
    model = sub.add_parser("model", help="Check splits, predictions, archived code, and checkpoints for AI/CS studies")
    model.add_argument("spec", type=Path)
    model.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(TOOLS))
    try:
        return execute(args)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        print(f"NoFake: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
