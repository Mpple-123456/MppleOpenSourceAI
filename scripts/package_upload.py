#!/usr/bin/env python3
"""Package only the files needed for LoRA fine-tuning into one ZIP."""
from __future__ import annotations

import argparse
import time
import zipfile
from pathlib import Path

from common import PROJECT_ROOT, human_size

ROOT_FILES = [
    "README.md",
    "requirements.txt",
    "requirements-finetune.txt",
    "setup_env.sh",
    "setup_finetune.sh",
    "finetune.sh",
    "finetune_generate.sh",
    "run_rental_16g.sh",
    "prepare_data_on_server.sh",
    "verify_finetune_env.sh",
    "expand_data_on_server.sh",
    "expand_with_runoob.sh",
    "train_forever.sh",
    "eval_prompts.txt",
    "eval_finetune.sh",
    "train_infinite.sh",
]
ROOT_DIRS = ["configs", "scripts", "data/raw/compressed"]
EXCLUDE_PARTS = {"__pycache__", ".git", ".idea", ".vscode"}
EXCLUDE_SUFFIXES = (".pyc", ".pyo", ".DS_Store")


def should_skip(path: Path) -> bool:
    parts = set(path.parts)
    return bool(parts & EXCLUDE_PARTS) or path.name.endswith(EXCLUDE_SUFFIXES)


def iter_files(root: Path, include_data: bool = True) -> list[Path]:
    files: list[Path] = []
    for name in ROOT_FILES:
        path = root / name
        if path.exists():
            files.append(path)
        else:
            print(f"警告：缺少 {name}")
    dirs = ROOT_DIRS if include_data else [d for d in ROOT_DIRS if d != "data/raw/compressed"]
    for name in dirs:
        directory = root / name
        if not directory.exists():
            print(f"警告：缺少目录 {name}")
            continue
        for path in sorted(directory.rglob("*")):
            if path.is_file() and not should_skip(path):
                files.append(path)
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="打包租用服务器所需文件")
    parser.add_argument("--out", default="", help="输出 ZIP 路径")
    parser.add_argument("--code-only", action="store_true", help="只打包脚本/配置，不打包 5GB 数据")
    args = parser.parse_args()

    root = PROJECT_ROOT
    if args.out:
        out = Path(args.out)
    else:
        out = PROJECT_ROOT / ("Mpple_AI_code_only.zip" if args.code_only else "Mpple_AI_finetune_upload.zip")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    files = iter_files(root, include_data=not args.code_only)
    total = sum(p.stat().st_size for p in files)
    print(f"打包 {len(files)} 个文件，原始大小 {human_size(total)} -> {out}")

    started = time.time()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for index, path in enumerate(files, 1):
            archive.write(path, path.relative_to(root).as_posix())
            if index % 5 == 0 or index == len(files):
                print(f"  {index}/{len(files)}  {human_size(path.stat().st_size)}  {path.name}")

    print(f"完成：{human_size(out.stat().st_size)}，用时 {time.time() - started:.1f}s")
    with zipfile.ZipFile(out, "r") as archive:
        names = archive.namelist()
    print(f"校验：ZIP 内 {len(names)} 个文件")
    print("前 12 个条目：")
    for name in names[:12]:
        print("  " + name)


if __name__ == "__main__":
    main()
