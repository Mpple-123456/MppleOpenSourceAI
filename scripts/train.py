#!/usr/bin/env python3
"""Pretrain the compact GPT model on packed code tokens."""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from common import PROJECT_ROOT, human_size
from model import GPT, GPTConfig, configure_optimizer


def load_config(path: Path) -> GPTConfig:
    with path.open("r", encoding="utf-8") as handle:
        return GPTConfig.from_dict(json.load(handle))


def load_tokens(path: Path, dtype: np.dtype) -> np.memmap:
    if not path.exists() or path.stat().st_size == 0:
        raise SystemExit(f"token 文件不存在或为空: {path}，请先运行 build_dataset.py")
    itemsize = np.dtype(dtype).itemsize
    size = path.stat().st_size
    if size % itemsize:
        size -= size % itemsize
    return np.memmap(path, dtype=dtype, mode="r", shape=(size // itemsize,))


def get_batch(data: np.memmap, block_size: int, batch_size: int, device: torch.device):
    if len(data) <= block_size + 1:
        raise SystemExit(f"数据太短: {len(data)} tokens，block_size={block_size}")
    ix = np.random.randint(0, len(data) - block_size - 1, size=batch_size)
    x = np.stack([np.asarray(data[i : i + block_size], dtype=np.int64) for i in ix])
    y = np.stack([np.asarray(data[i + 1 : i + block_size + 1], dtype=np.int64) for i in ix])
    return torch.from_numpy(x).to(device, non_blocking=True), torch.from_numpy(y).to(device, non_blocking=True)


def learning_rate(step: int, warmup: int, total: int, base_lr: float, min_lr: float) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    if step >= total:
        return min_lr
    ratio = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * ratio))


@torch.no_grad()
def estimate_loss(model: GPT, val_data: np.memmap, args, device: torch.device, dtype: torch.dtype) -> float:
    if len(val_data) <= args.block_size + 1:
        return float("nan")
    model.eval()
    losses = []
    autocast_enabled = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
    for _ in range(args.eval_batches):
        x, y = get_batch(val_data, args.block_size, args.batch_size, device)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
            _, loss = model(x, y)
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / len(losses)


def resolve_resume(resume: str, out_dir: Path) -> Path | None:
    if not resume:
        return None
    if resume.lower() == "latest":
        files = sorted(out_dir.glob("ckpt*.pt"), key=lambda p: p.stat().st_mtime)
        return files[-1] if files else None
    path = Path(resume)
    return path if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 Mpple-Code 小型代码模型")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "model_small.json"))
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data" / "processed"))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "data" / "checkpoints"))
    parser.add_argument("--log-dir", default=str(PROJECT_ROOT / "data" / "logs"))
    parser.add_argument("--tokenizer", default=str(PROJECT_ROOT / "data" / "tokenizer" / "tokenizer.json"))
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16, help="单卡 micro-batch")
    parser.add_argument("--grad-accum", type=int, default=1, help="梯度累积步数，有效 batch = batch-size * grad-accum")
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--resume", default="", help="检查点路径，或 latest")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--dtype", default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    config = load_config(Path(args.config))
    config.block_size = args.block_size
    meta_path = Path(args.data_dir) / "dataset_meta.json"
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as handle:
            meta = json.load(handle)
        effective_vocab = int(meta.get("vocab_size", config.vocab_size))
        if effective_vocab != config.vocab_size:
            print(f"词表大小按 tokenizer 修正: {config.vocab_size} -> {effective_vocab}")
        config.vocab_size = effective_vocab
    config.validate()

    data_dir = Path(args.data_dir)
    dtype_name = meta.get("dtype", "H") if meta_path.exists() else "H"
    np_dtype = np.uint16 if dtype_name == "H" else np.uint32
    train_data = load_tokens(data_dir / "train.bin", np_dtype)
    val_data = load_tokens(data_dir / "val.bin", np_dtype)
    print(f"训练 tokens={len(train_data):,} ({human_size(train_data.nbytes)})，验证 tokens={len(val_data):,}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if args.dtype == "auto":
        dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    else:
        dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    if device.type == "cpu" and dtype != torch.float32:
        print("CPU 上建议使用 fp32，已自动切换。")
        dtype = torch.float32
    autocast_enabled = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
    scaler_enabled = device.type == "cuda" and dtype == torch.float16
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    model = GPT(config).to(device)
    print(
        f"设备={device}，精度={dtype}，参数≈{model.parameter_count() / 1e6:.2f}M，"
        f"有效 batch={args.batch_size * max(1, args.grad_accum)}"
    )
    model.train()
    optimizer = configure_optimizer(model, args.lr, args.weight_decay)

    out_dir = Path(args.out_dir)
    log_dir = Path(args.log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "train_log.csv"
    start_step = 0

    resume_path = resolve_resume(args.resume, out_dir)
    if resume_path:
        print(f"恢复检查点: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint.get("step", 0)) + 1
        print(f"从 step {start_step} 继续")

    need_header = not log_path.exists()
    log_handle = log_path.open("a", encoding="utf-8", newline="")
    logger = csv.writer(log_handle)
    if need_header:
        logger.writerow(["step", "train_loss", "val_loss", "lr", "elapsed_sec"])

    started = time.time()
    for step in range(start_step, args.steps):
        lr = learning_rate(step, args.warmup, args.steps, args.lr, args.min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(max(1, args.grad_accum)):
            x, y = get_batch(train_data, args.block_size, args.batch_size, device)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
                _, loss = model(x, y)
            accum_loss += float(loss.item()) / max(1, args.grad_accum)
            scaler.scale(loss / max(1, args.grad_accum)).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        if step % args.log_every == 0 or step == args.steps - 1:
            elapsed = time.time() - started
            print(f"step {step:>6}/{args.steps}  loss {accum_loss:.4f}  lr {lr:.2e}  {elapsed:.1f}s")
            logger.writerow([step, f"{accum_loss:.6f}", "", f"{lr:.8f}", f"{elapsed:.2f}"])
            log_handle.flush()

        if args.eval_every and step % args.eval_every == 0 and step > 0:
            val_loss = estimate_loss(model, val_data, args, device, dtype)
            print(f"  val_loss {val_loss:.4f}")

        if args.save_every and step % args.save_every == 0 and step > 0:
            checkpoint = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
                "config": config.to_dict(),
                "tokenizer": str(args.tokenizer),
            }
            path = out_dir / f"ckpt_step_{step:06d}.pt"
            torch.save(checkpoint, path)
            torch.save(checkpoint, out_dir / "last.pt")
            print(f"  已保存 {path}")

    final = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": args.steps - 1,
        "config": config.to_dict(),
        "tokenizer": str(args.tokenizer),
    }
    torch.save(final, out_dir / "last.pt")
    log_handle.close()
    elapsed = time.time() - started
    print(f"训练完成，用时 {elapsed:.1f}s，最终模型: {out_dir / 'last.pt'}")


if __name__ == "__main__":
    main()
