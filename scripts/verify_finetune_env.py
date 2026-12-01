#!/usr/bin/env python3
"""Verify that the current environment is ready for LoRA fine-tuning."""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import torch

from common import PROJECT_ROOT, human_size, jsonl_paths, parse_size


def check(name: str, fn) -> bool:
    started = time.time()
    try:
        detail = fn()
        suffix = f" ({detail})" if detail else ""
        print(f"[PASS] {name}{suffix}  {time.time() - started:.2f}s")
        return True
    except Exception as exc:
        print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="验证微调环境")
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data" / "raw" / "compressed"))
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "finetune_qwen25_7b_24g.json"))
    parser.add_argument("--min-data-bytes", default="5GB")
    parser.add_argument("--allow-cpu", action="store_true", help="CPU 环境只警告，不判失败")
    parser.add_argument("--check-tokenizer", action="store_true", help="尝试从 HF 加载基座模型 tokenizer")
    args = parser.parse_args()

    results: list[bool] = []
    print("=== Mpple-Code 微调环境验证 ===")
    print(f"Python: {sys.version.split()[0]}")
    print(f"torch:  {torch.__version__}")
    print(f"cwd:    {Path.cwd()}")

    cuda_ok = torch.cuda.is_available()
    if cuda_ok:
        results.append(check("CUDA available", lambda: "yes"))
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        print(f"GPU:    {name} ({vram:.1f} GB)")
        print(f"bf16:   {torch.cuda.is_bf16_supported()}")

        def gpu_matmul():
            a = torch.randn(256, 256, device="cuda", dtype=torch.float16)
            b = torch.randn(256, 256, device="cuda", dtype=torch.float16)
            return float((a @ b).sum().abs().item())

        results.append(check("CUDA matmul", gpu_matmul))
    else:
        print("[WARN] CUDA unavailable; GPU training requires CUDA.")
        if not args.allow_cpu:
            results.append(False)

    for module in ("transformers", "peft", "accelerate", "bitsandbytes", "zstandard"):
        results.append(check(f"import {module}", lambda m=module: importlib.import_module(m).__version__ if hasattr(importlib.import_module(m), "__version__") else "ok"))

    def data_check():
        paths = jsonl_paths(Path(args.data_dir))
        total = sum(p.stat().st_size for p in paths)
        need = parse_size(args.min_data_bytes)
        if len(paths) < 10:
            raise RuntimeError(f"分片太少: {len(paths)}")
        if total < need:
            raise RuntimeError(f"数据不足: {human_size(total)} < {human_size(need)}")
        return f"{len(paths)} shards, {human_size(total)}"

    results.append(check("compressed dataset", data_check))

    def config_check():
        path = Path(args.config)
        data = json.loads(path.read_text(encoding="utf-8"))
        required = ["base_model", "prompt_format", "data_dir", "out_dir"]
        missing = [k for k in required if k not in data]
        if missing:
            raise RuntimeError(f"缺少字段: {missing}")
        return data["base_model"]

    results.append(check("finetune config", config_check))

    if args.check_tokenizer:
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))

        def tokenizer_check():
            from transformers import AutoTokenizer  # type: ignore

            tok = AutoTokenizer.from_pretrained(config["base_model"], use_fast=True)
            return f"vocab={tok.vocab_size if hasattr(tok, 'vocab_size') else 'n/a'}"

        results.append(check("base tokenizer", tokenizer_check))

    print("\n=== 结果 ===")
    if all(results):
        print("READY: 环境满足微调要求。")
        return
    print("NOT READY: 有检查项失败，请按上面的 FAIL 项修复。")
    raise SystemExit(1)


if __name__ == "__main__":
    main()
