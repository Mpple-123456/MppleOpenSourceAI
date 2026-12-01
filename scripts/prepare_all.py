#!/usr/bin/env python3
"""One-command pipeline: download -> synthesize -> tokenize -> pack -> train -> sample."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from common import PROJECT_ROOT, human_size, parse_size

SCRIPTS = PROJECT_ROOT / "scripts"


def run(script: str, extra: list[str], enabled: bool = True) -> None:
    if not enabled:
        return
    command = [sys.executable, str(SCRIPTS / script), *extra]
    print("\n>>> " + " ".join(command))
    result = subprocess.run(command, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        raise SystemExit(f"步骤失败: {script} (exit {result.returncode})")


def dir_bytes(path: Path, pattern: str = "*.jsonl*") -> int:
    return sum(p.stat().st_size for p in path.rglob(pattern) if p.is_file()) if path.exists() else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="一键准备压缩后 5GB 数据并训练小模型")
    parser.add_argument("--compressed-bytes", default="5GB", help="压缩后训练数据目标大小")
    parser.add_argument("--total-bytes", default="", help="--compressed-bytes 的别名")
    parser.add_argument("--raw-bytes", default="11GB", help="压缩前原始语料目标大小")
    parser.add_argument("--web-bytes", default="0", help="联网下载数据目标大小；0 表示不下载")
    parser.add_argument("--sources", default="the-stack-smol,self-oss-instruct")
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--offline", action="store_true", help="跳过网络下载，只用本地合成数据")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--sample-prompt", default="用 Python 写一个二分查找函数。")
    parser.add_argument("--data-only", action="store_true", help="只准备数据，不训练")
    parser.add_argument("--reset-data", action="store_true")
    args = parser.parse_args()

    compressed_target = parse_size(args.total_bytes or args.compressed_bytes)
    raw_target = parse_size(args.raw_bytes)
    web_target = min(parse_size(args.web_bytes), raw_target)
    raw_dir = PROJECT_ROOT / "data" / "raw"
    web_dir = raw_dir / "web"
    synth_dir = raw_dir / "synthetic"
    compressed_dir = raw_dir / "compressed"

    if not args.offline:
        run("download_datasets.py", [
            "--sources", args.sources,
            "--target-bytes", str(web_target),
            "--out-dir", str(web_dir),
            "--token", args.hf_token or "",
            *(["--reset"] if args.reset_data else []),
        ])

    web_have = dir_bytes(web_dir)
    synth_target = max(0, raw_target - web_have)
    print(f"网络数据 {human_size(web_have)}，原始合成数据目标 {human_size(synth_target)}")
    run("synthesize.py", [
        "--target-bytes", str(synth_target),
        "--out-dir", str(synth_dir),
        *(["--reset"] if args.reset_data else []),
    ])

    raw_have = dir_bytes(raw_dir)
    print(f"原始数据总计 {human_size(raw_have)}（目标 {human_size(raw_target)}）")

    run("compress_dataset.py", [
        "--input-dir", str(raw_dir),
        "--out-dir", str(compressed_dir),
        "--target-bytes", str(compressed_target),
        *(["--reset"] if args.reset_data else []),
    ])
    compressed_have = dir_bytes(compressed_dir)
    print(f"压缩数据 {human_size(compressed_have)}（目标 {human_size(compressed_target)}）")

    run("train_tokenizer.py", [
        "--input-dir", str(compressed_dir),
        "--vocab-size", str(args.vocab_size),
    ])
    run("build_dataset.py", [
        "--input-dir", str(compressed_dir),
        "--out-dir", str(PROJECT_ROOT / "data" / "processed"),
    ])
    if args.data_only:
        print("已按要求只准备数据。")
        return

    run("train.py", [
        "--steps", str(args.steps),
        "--batch-size", str(args.batch_size),
        "--block-size", str(args.block_size),
        "--device", args.device,
    ])
    run("generate.py", [
        "--prompt", args.sample_prompt,
        "--max-new-tokens", "256",
        "--device", args.device,
    ])


if __name__ == "__main__":
    main()
