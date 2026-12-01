#!/usr/bin/env python3
"""Check CUDA availability and recommend a training profile."""
from __future__ import annotations

import argparse

try:
    import torch
except ImportError as exc:
    raise SystemExit("需要 torch：pip install -r requirements.txt") from exc


def recommend(vram_gb: float) -> tuple[str, int, int, int]:
    if vram_gb >= 60:
        return "configs/model_gpu_80g.json", 8, 4, 1024
    if vram_gb >= 20:
        return "configs/model_gpu_24g.json", 4, 4, 1024
    if vram_gb >= 12:
        return "configs/model_gpu_16g.json", 4, 4, 768
    return "configs/model_small.json", 2, 4, 512


def main() -> None:
    parser = argparse.ArgumentParser(description="检查 GPU 并推荐训练配置")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    print(f"torch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("当前为 CPU 环境。可用 train.bat/.sh 直接训练，但速度较慢。")
        return

    name = torch.cuda.get_device_name(args.device)
    total = torch.cuda.get_device_properties(args.device).total_memory / 1024 ** 3
    bf16 = torch.cuda.is_bf16_supported()
    print(f"GPU {args.device}: {name}")
    print(f"显存: {total:.1f} GB")
    print(f"bf16 supported: {bf16}")

    config, batch, accum, block = recommend(total)
    dtype = "auto"
    print(f"\n推荐配置: {config}")
    print(f"推荐命令:")
    print(
        f"python scripts/train.py --config {config} --batch-size {batch} "
        f"--grad-accum {accum} --block-size {block} --dtype {dtype} --device cuda --steps 5000"
    )


if __name__ == "__main__":
    main()
