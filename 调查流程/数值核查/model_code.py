"""归档代码与模型权重文件的只读静态核查。不导入待查代码，也不执行反序列化。"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import pickletools
import re
import struct
import warnings
import zipfile
from pathlib import Path

_PREPROCESS_HINTS = (
    "scaler", "imputer", "pca", "svd", "ica", "tsne", "umap",
    "selectkbest", "selectpercentile", "selectfrommodel", "variancethreshold", "rfe",
    "vectorizer", "tfidf", "countvectorizer", "tokenizer", "normalizer",
    "quantil", "powertransformer", "kbins", "labelencoder", "ordinalencoder", "onehotencoder",
    "targetencoder", "smote", "adasyn", "oversampl", "undersampl",
)
_SPLIT_FUNCS = {
    "train_test_split", "KFold", "StratifiedKFold", "RepeatedKFold", "RepeatedStratifiedKFold",
    "ShuffleSplit", "StratifiedShuffleSplit", "LeaveOneOut",
}
_GROUP_SPLIT_FUNCS = {
    "GroupKFold", "StratifiedGroupKFold", "GroupShuffleSplit", "LeaveOneGroupOut", "LeavePGroupsOut",
}
_EVAL_NAMES = ("test", "val", "valid", "eval", "holdout", "dev", "oob", "oof")
_TEST_ONLY_NAMES = ("test", "holdout")
_METRIC_FUNCS = {
    "f1_score", "precision_score", "recall_score", "precision_recall_fscore_support",
    "jaccard_score", "roc_auc_score", "average_precision_score", "accuracy_score",
    "balanced_accuracy_score", "r2_score", "mean_squared_error", "mean_absolute_error",
}
_GROUP_TOKEN_RE = re.compile(r"\b(?:patient|subject|participant|person|speaker|video|scene|slide|wsi)_?id\b", re.I)
_UNSAFE_MODULES = {"os", "posix", "nt", "subprocess", "sys", "socket", "shutil", "runpy", "importlib", "ctypes"}
_UNSAFE_BUILTINS = {"eval", "exec", "compile", "__import__", "open", "input"}
_SKIP_DIRS = {".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__", ".tox", ".mypy_cache"}


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _expr_tokens(node: ast.AST) -> list[str]:
    out: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            out.append(sub.id)
        elif isinstance(sub, ast.Attribute):
            out.append(sub.attr)
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            out.append(sub.value)
    return out


def _has_token_kind(tokens: list[str], prefixes: tuple[str, ...]) -> bool:
    for tok in tokens:
        parts = [p for p in re.split(r"[^A-Za-z0-9]+", tok.casefold()) if p]
        if any(p in prefixes or any(p.startswith(pref) and len(p) <= len(pref) + 4 for pref in prefixes) for p in parts):
            return True
    return False


def _kw_value(call: ast.Call, name: str) -> ast.AST | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _const_repr(node: ast.AST | None) -> str:
    if node is None:
        return "未显式指定"
    if isinstance(node, ast.Constant):
        return repr(node.value)
    return ast.unparse(node)


def collect_python_files(paths: list[Path]) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for item in paths:
        resolved = item.resolve()
        if resolved.is_file():
            if resolved.suffix.lower() == ".py" and resolved not in seen:
                seen.add(resolved)
                found.append(resolved)
        elif resolved.is_dir():
            for sub in sorted(resolved.rglob("*.py")):
                if any(part in _SKIP_DIRS for part in sub.relative_to(resolved).parts):
                    continue
                target = sub.resolve()
                if target not in seen:
                    seen.add(target)
                    found.append(target)
    return found


def _iter_scope_nodes(nodes: list[ast.stmt]) -> list[ast.AST]:
    """仅遍历当前作用域内的语法节点，不跨入嵌套函数或类定义以免重复记账。"""
    collected: list[ast.AST] = []
    stack: list[ast.AST] = list(reversed(nodes))
    while stack:
        cur = stack.pop()
        collected.append(cur)
        for child in reversed(list(ast.iter_child_nodes(cur))):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            stack.append(child)
    return collected


def _audit_scope(body: list[ast.stmt], rel: str, scope_name: str, findings: list[dict[str, object]],
                 metrics: list[dict[str, object]], *, in_eval_fn: bool) -> tuple[bool, bool]:
    """扫描同一作用域内的先后次序，识别划分前拟合与评测集泄漏。"""
    fit_lines: list[tuple[int, str]] = []
    split_lines: list[tuple[int, str]] = []
    used_ungrouped = False
    used_grouped = False

    for stmt in body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for node in _iter_scope_nodes([stmt]):
            if not isinstance(node, ast.Call):
                continue
            cname = _call_name(node)
            lineno = getattr(node, "lineno", getattr(stmt, "lineno", 1))

            if cname in _SPLIT_FUNCS:
                used_ungrouped = True
                split_lines.append((lineno, cname))
            elif cname in _GROUP_SPLIT_FUNCS:
                used_grouped = True
                split_lines.append((lineno, cname))

            if cname in ("fit", "fit_transform") and isinstance(node.func, ast.Attribute):
                recv_tokens = _expr_tokens(node.func.value)
                arg_tokens = [tok for arg in node.args[:1] for tok in _expr_tokens(arg)]
                is_preproc = any(h in tok.casefold() for tok in recv_tokens for h in _PREPROCESS_HINTS)
                if _has_token_kind(arg_tokens, _EVAL_NAMES):
                    findings.append(dict(
                        kind="fit_on_eval",
                        severity="high",
                        location=f"{rel}:{lineno}",
                        scope=scope_name,
                        detail=f"在验证或测试变量上调用 {cname}（参数含 {', '.join(arg_tokens[:4])}），存在统计量或词表泄漏",
                    ))
                elif is_preproc or cname == "fit_transform":
                    if not _has_token_kind(arg_tokens, ("train", "trn", "tr")):
                        fit_lines.append((lineno, ast.unparse(node.func)))

            if cname == "DataLoader":
                drop_kw = _kw_value(node, "drop_last")
                sampler_kw = _kw_value(node, "sampler")
                ctx_tokens = _expr_tokens(stmt)
                eval_ctx = in_eval_fn or _has_token_kind(ctx_tokens, _EVAL_NAMES)
                if eval_ctx and isinstance(drop_kw, ast.Constant) and drop_kw.value is True:
                    findings.append(dict(
                        kind="eval_dataloader_drop_last",
                        severity="high",
                        location=f"{rel}:{lineno}",
                        scope=scope_name,
                        detail="验证或测试 DataLoader 启用了 drop_last=True，尾部不整除批次样本会被静默丢弃并改变评测分母",
                    ))
                if eval_ctx and sampler_kw is not None and "DistributedSampler" in ast.unparse(sampler_kw):
                    findings.append(dict(
                        kind="eval_distributed_sampler_padding",
                        severity="medium",
                        location=f"{rel}:{lineno}",
                        scope=scope_name,
                        detail="验证或测试使用 DistributedSampler，多卡补齐尾部样本时若未按原数据集长度截断会重复计分",
                    ))

            if cname == "load_state_dict":
                strict_kw = _kw_value(node, "strict")
                if isinstance(strict_kw, ast.Constant) and strict_kw.value is False:
                    findings.append(dict(
                        kind="non_strict_state_dict",
                        severity="medium",
                        location=f"{rel}:{lineno}",
                        scope=scope_name,
                        detail="load_state_dict(..., strict=False) 会静默跳过缺失或改名层，需核对实际加载层数与随机初始化残留",
                    ))

            if cname in _METRIC_FUNCS:
                avg_node = _kw_value(node, "average")
                mc_node = _kw_value(node, "multi_class")
                zd_node = _kw_value(node, "zero_division")
                metrics.append(dict(
                    location=f"{rel}:{lineno}",
                    scope=scope_name,
                    function=cname,
                    average=_const_repr(avg_node),
                    multi_class=_const_repr(mc_node),
                    zero_division=_const_repr(zd_node),
                    code=ast.unparse(node),
                ))

        if isinstance(stmt, ast.If):
            cond_tokens = _expr_tokens(stmt.test)
            if _has_token_kind(cond_tokens, _TEST_ONLY_NAMES):
                body_src = "\n".join(ast.unparse(s) for s in stmt.body)
                if re.search(r"\b(?:best_|save|checkpoint|torch\.save|save_pretrained)\b", body_src, re.I):
                    findings.append(dict(
                        kind="test_set_selection",
                        severity="high",
                        location=f"{rel}:{stmt.lineno}",
                        scope=scope_name,
                        detail="条件分支依据 test 指标更新最优记录或保存权重，违反测试集独立性",
                    ))

    if fit_lines and split_lines:
        first_fit, fit_expr = min(fit_lines, key=lambda x: x[0])
        last_split, split_fn = max(split_lines, key=lambda x: x[0])
        if first_fit < last_split:
            findings.append(dict(
                kind="fit_before_split",
                severity="high",
                location=f"{rel}:{first_fit}",
                scope=scope_name,
                detail=f"{fit_expr} 在数据划分 {split_fn}（第 {last_split} 行）之前执行，全量样本参与了预处理或特征筛选",
            ))
    return used_ungrouped, used_grouped


def audit_code_files(files: list[Path], *, base: Path, group_aware: bool = False) -> dict[str, object]:
    findings: list[dict[str, object]] = []
    metrics: list[dict[str, object]] = []
    errors: list[str] = []
    checked: list[dict[str, str]] = []

    for path in files:
        rel = path.relative_to(base).as_posix() if path.is_relative_to(base) else path.name
        try:
            raw = path.read_text(encoding="utf-8-sig")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(raw, filename=rel)
            checked.append(dict(path=str(path), label=rel, sha256=_sha256_file(path)))
        except (OSError, UnicodeDecodeError, SyntaxError) as exc:
            errors.append(f"{rel} 解析失败：{exc}")
            continue

        top_ungrouped, top_grouped = _audit_scope(
            tree.body, rel, "module", findings, metrics, in_eval_fn=False,
        )
        fn_ungrouped = False
        fn_grouped = False
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                u, g = _audit_scope(node.body, rel, node.name, findings, metrics, in_eval_fn=False)
                fn_ungrouped = fn_ungrouped or u
                fn_grouped = fn_grouped or g
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                is_eval = _has_token_kind([node.name], ("eval", "evaluate", "test", "valid", "validate"))
                u, g = _audit_scope(node.body, rel, node.name, findings, metrics, in_eval_fn=is_eval)
                fn_ungrouped = fn_ungrouped or u
                fn_grouped = fn_grouped or g

        mentions_group = bool(_GROUP_TOKEN_RE.search(raw))
        if (top_ungrouped or fn_ungrouped) and not (top_grouped or fn_grouped) and (group_aware or mentions_group):
            findings.append(dict(
                kind="random_split_with_entity_id",
                severity="medium",
                location=rel,
                scope="file",
                detail="代码包含受试者/视频等实体字段或声明需按实体分组，但调用了随机/分层划分而未使用 GroupKFold 等分组划分器",
            ))

    status = "invalid" if errors else ("inconsistent" if any(f["severity"] == "high" for f in findings)
                                       else ("warning" if findings else "compatible"))
    return dict(
        status=status,
        files_checked=len(checked),
        files=checked,
        findings=findings,
        metric_calls=metrics,
        errors=errors,
    )


def _inspect_safetensors(path: Path) -> dict[str, object]:
    size = path.stat().st_size
    if size < 8:
        raise ValueError("safetensors 文件不足 8 字节头部")
    with path.open("rb") as fp:
        header_len = struct.unpack("<Q", fp.read(8))[0]
        if header_len == 0 or header_len > 64 * 1024 * 1024 or 8 + header_len > size:
            raise ValueError(f"safetensors 头部长度异常：{header_len}")
        header = json.loads(fp.read(header_len).decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError("safetensors 头部不是 JSON 对象")
        data_base = 8 + header_len
        tensors: dict[str, dict[str, object]] = {}
        blob_hashes: dict[str, str] = {}
        for key, meta in sorted(header.items()):
            if key == "__metadata__":
                continue
            if not isinstance(meta, dict) or "data_offsets" not in meta:
                raise ValueError(f"张量 {key} 缺少 data_offsets")
            offsets = meta["data_offsets"]
            if (not isinstance(offsets, list) or len(offsets) != 2
                    or not all(isinstance(x, int) for x in offsets)):
                raise ValueError(f"张量 {key} 偏移格式无效")
            start, end = offsets
            if not (0 <= start <= end <= size - data_base):
                raise ValueError(f"张量 {key} 偏移越界 [{start}, {end}]")
            fp.seek(data_base + start)
            remaining = end - start
            digest = hashlib.sha256()
            while remaining > 0:
                chunk = fp.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise ValueError(f"张量 {key} 读取提前结束")
                digest.update(chunk)
                remaining -= len(chunk)
            h = digest.hexdigest()
            tensors[key] = dict(dtype=meta.get("dtype", ""), shape=meta.get("shape", []),
                                nbytes=end - start, sha256=h)
            blob_hashes[key] = h
    return dict(format="safetensors", keys=sorted(tensors), tensors=tensors,
                blob_hashes=blob_hashes, unsafe_globals=[])


def _scan_pickle_bytes(data: bytes) -> tuple[list[str], list[str]]:
    strings: list[str] = []
    unsafe: list[str] = []
    stack_strs: list[str] = []
    for opcode, arg, _ in pickletools.genops(io.BytesIO(data)):
        name = opcode.name
        if name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "STRING") and isinstance(arg, str):
            strings.append(arg)
            stack_strs.append(arg)
            if len(stack_strs) > 8:
                stack_strs.pop(0)
        elif name == "GLOBAL" and isinstance(arg, str):
            mod, _, attr = arg.partition(" ")
            if mod.split(".")[0] in _UNSAFE_MODULES or (mod in ("builtins", "__builtin__") and attr in _UNSAFE_BUILTINS):
                unsafe.append(f"{mod}.{attr}")
        elif name == "STACK_GLOBAL" and len(stack_strs) >= 2:
            mod, attr = stack_strs[-2], stack_strs[-1]
            if mod.split(".")[0] in _UNSAFE_MODULES or (mod in ("builtins", "__builtin__") and attr in _UNSAFE_BUILTINS):
                unsafe.append(f"{mod}.{attr}")
    key_like = sorted({
        s for s in strings
        if 1 <= len(s) <= 256 and re.fullmatch(r"[A-Za-z0-9_.\-/]+", s)
        and ("." in s or s in {"weight", "bias", "state_dict", "model", "epoch", "best_acc", "optimizer"})
    })
    return key_like, sorted(set(unsafe))


def _inspect_pt(path: Path) -> dict[str, object]:
    if zipfile.is_zipfile(path):
        blob_hashes: dict[str, str] = {}
        keys: set[str] = set()
        unsafe: set[str] = set()
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            pkl_entries = [n for n in names if n.endswith(".pkl")]
            if not pkl_entries:
                raise ValueError("ZIP 权重包内未找到 data.pkl")
            for entry in pkl_entries:
                info = zf.getinfo(entry)
                if info.file_size > 64 * 1024 * 1024:
                    raise ValueError(f"{entry} 超过 64MB 安全扫描上限")
                k_list, u_list = _scan_pickle_bytes(zf.read(entry))
                keys.update(k_list)
                unsafe.update(u_list)
            for entry in sorted(names):
                if "/data/" in entry and not entry.endswith("/"):
                    digest = hashlib.sha256()
                    with zf.open(entry, "r") as stream:
                        while chunk := stream.read(1024 * 1024):
                            digest.update(chunk)
                    short_name = entry.split("/data/", 1)[1]
                    blob_hashes[f"storage:{short_name}"] = digest.hexdigest()
        return dict(format="pytorch_zip", keys=sorted(keys), tensors={},
                    blob_hashes=blob_hashes, unsafe_globals=sorted(unsafe))

    size = path.stat().st_size
    if size > 64 * 1024 * 1024:
        raise ValueError("非 ZIP 原始 pickle 权重超过 64MB 安全静态扫描上限")
    raw = path.read_bytes()
    keys_list, unsafe_list = _scan_pickle_bytes(raw)
    return dict(format="legacy_pickle", keys=keys_list, tensors={},
                blob_hashes={}, unsafe_globals=unsafe_list)


def audit_checkpoints(specs: list[dict[str, object]], *, base: Path) -> dict[str, object]:
    items: list[dict[str, object]] = []
    findings: list[dict[str, object]] = []
    errors: list[str] = []

    for idx, spec in enumerate(specs, 1):
        cid = str(spec.get("id") or f"ckpt_{idx}")
        path = Path(str(spec["path"])).resolve()
        rel = path.relative_to(base).as_posix() if path.is_relative_to(base) else path.name
        try:
            file_sha = _sha256_file(path)
            if path.name.lower().endswith(".safetensors"):
                parsed = _inspect_safetensors(path)
            else:
                parsed = _inspect_pt(path)
        except (OSError, ValueError, zipfile.BadZipFile, struct.error, pickletools.genops.__class__) as exc:
            errors.append(f"{cid} ({rel}) 读取失败：{exc}")
            continue
        except Exception as exc:
            errors.append(f"{cid} ({rel}) 解析异常：{exc}")
            continue

        key_set = set(parsed["keys"])
        expected = [str(x) for x in spec.get("expected_keys", [])]
        forbidden = [str(x) for x in spec.get("forbidden_keys", [])]
        missing_expected = [k for k in expected if k not in key_set]
        hit_forbidden = [k for k in forbidden if k in key_set]
        unsafe = list(parsed["unsafe_globals"])

        if unsafe:
            findings.append(dict(
                kind="unsafe_pickle_global",
                severity="high",
                checkpoint=cid,
                detail=f"{rel} 含可执行反序列化引用 {', '.join(unsafe)}，禁止直接 torch.load",
            ))
        if missing_expected:
            findings.append(dict(
                kind="missing_expected_keys",
                severity="high",
                checkpoint=cid,
                detail=f"{rel} 缺少论文声明的关键模块参数键：{', '.join(missing_expected[:10])}",
            ))
        if hit_forbidden:
            findings.append(dict(
                kind="forbidden_keys_present",
                severity="high",
                checkpoint=cid,
                detail=f"{rel} 出现不应存在的参数或泄漏键：{', '.join(hit_forbidden[:10])}",
            ))

        items.append(dict(
            id=cid,
            path=str(path),
            label=rel,
            sha256=file_sha,
            format=parsed["format"],
            key_count=len(parsed["keys"]),
            blob_count=len(parsed["blob_hashes"]),
            sample_keys=parsed["keys"][:15],
            missing_expected=missing_expected,
            hit_forbidden=hit_forbidden,
            unsafe_globals=unsafe,
            _keys=key_set,
            _blobs=parsed["blob_hashes"],
        ))

    comparisons: list[dict[str, object]] = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            left, right = items[i], items[j]
            same_file = left["sha256"] == right["sha256"]
            b_left: dict[str, str] = left["_blobs"]
            b_right: dict[str, str] = right["_blobs"]
            shared_blobs = 0
            compared_blobs = 0
            if left["format"] == "safetensors" and right["format"] == "safetensors":
                common_names = set(b_left) & set(b_right)
                compared_blobs = len(common_names)
                shared_blobs = sum(1 for k in common_names if b_left[k] == b_right[k])
            elif b_left and b_right:
                right_digests = set(b_right.values())
                compared_blobs = len(b_left)
                shared_blobs = sum(1 for h in b_left.values() if h in right_digests)

            comp = dict(
                left=left["id"],
                right=right["id"],
                same_file_sha256=same_file,
                shared_keys=len(left["_keys"] & right["_keys"]),
                only_left_keys=len(left["_keys"] - right["_keys"]),
                only_right_keys=len(right["_keys"] - left["_keys"]),
                shared_blobs=shared_blobs,
                compared_blobs=compared_blobs,
            )
            comparisons.append(comp)
            if same_file:
                findings.append(dict(
                    kind="identical_checkpoint_files",
                    severity="high",
                    checkpoint=f"{left['id']} × {right['id']}",
                    detail=f"{left['label']} 与 {right['label']} 的文件 SHA-256 完全相同（{left['sha256'][:16]}…）",
                ))
            elif compared_blobs > 0 and shared_blobs == compared_blobs:
                findings.append(dict(
                    kind="identical_checkpoint_tensors",
                    severity="high",
                    checkpoint=f"{left['id']} × {right['id']}",
                    detail=f"{left['label']} 与 {right['label']} 全部 {compared_blobs} 个已比张量/存储块字节完全一致",
                ))

    public_items = [{k: v for k, v in item.items() if not k.startswith("_")} for item in items]
    status = "invalid" if errors else ("inconsistent" if any(f["severity"] == "high" for f in findings)
                                       else ("warning" if findings else "compatible"))
    return dict(
        status=status,
        checkpoints=public_items,
        comparisons=comparisons,
        findings=findings,
        errors=errors,
    )
