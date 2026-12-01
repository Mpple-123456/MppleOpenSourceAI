#!/usr/bin/env python3
"""LoRA/QLoRA fine-tuning on the compressed 5GB code corpus.

Supports Qwen2.5-Coder, StarCoder2, CodeLlama and other causal LMs that expose
the usual q/k/v/o/gate/up/down projection names.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Iterable

import torch

from common import PROJECT_ROOT, iter_jsonl, jsonl_paths

DEFAULT_CONFIG: dict[str, Any] = {
    "base_model": "Qwen/Qwen2.5-Coder-7B-Instruct",
    "prompt_format": "chat",
    "data_dir": "data/raw/compressed",
    "out_dir": "data/adapters/qwen25-coder-7b",
    "max_seq_len": 1024,
    "micro_batch": 2,
    "grad_accum": 8,
    "steps": 1000,
    "lr": 2e-4,
    "min_lr": 2e-5,
    "warmup": 50,
    "weight_decay": 0.0,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "load_in_4bit": True,
    "gradient_checkpointing": True,
    "log_every": 10,
    "save_every": 200,
    "max_examples": 300000,
    "seed": 42,
}


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise SystemExit(f"找不到微调配置: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(data)
    return cfg


def parse_example(text: str) -> tuple[str, str]:
    text = re.sub(r"\n?<eos>\s*$", "", text.strip())
    patterns = [
        r"### 指令:\s*\n(.*?)\n\s*\n### 回复:\s*\n(.*)",
        r"### Instruction:\s*\n(.*?)\n\s*\n### Response:\s*\n(.*)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.S)
        if match:
            return match.group(1).strip(), match.group(2).strip()
    return "", text


def format_example(text: str, tokenizer: Any, prompt_format: str) -> str:
    instruction, response = parse_example(text)
    eos = tokenizer.eos_token or ""
    if not instruction:
        cleaned = text.replace("<eos>", eos).strip()
        if eos and not cleaned.endswith(eos):
            cleaned += eos
        return cleaned
    if prompt_format == "chat" and hasattr(tokenizer, "apply_chat_template"):
        messages = [
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": response},
        ]
        try:
            out = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        except Exception:
            out = f"### Instruction:\n{instruction}\n\n### Response:\n{response}"
    else:
        out = f"### Instruction:\n{instruction}\n\n### Response:\n{response}"
    if eos and not out.endswith(eos):
        out += eos
    return out


class TokenStream:
    """Stream tokenized fixed-length batches from jsonl / jsonl.zst shards."""

    def __init__(
        self,
        paths: list[Path],
        tokenizer: Any,
        seq_len: int,
        micro_batch: int,
        grad_accum: int,
        prompt_format: str,
        max_examples: int,
        skip_examples: int = 0,
    ):
        self.skip_examples = skip_examples
        self.paths = paths
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.micro_batch = micro_batch
        self.grad_accum = grad_accum
        self.prompt_format = prompt_format
        self.max_examples = max_examples
        self.eos_id = tokenizer.eos_token_id
        self.need = seq_len * micro_batch * grad_accum

    def _batches(self, tokens: list[int]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        batches = []
        per_micro = self.seq_len * self.micro_batch
        for i in range(self.grad_accum):
            chunk = tokens[i * per_micro : (i + 1) * per_micro]
            if len(chunk) < per_micro:
                break
            tensor = torch.tensor(chunk, dtype=torch.long).view(self.micro_batch, self.seq_len)
            batches.append((tensor, tensor.clone()))
        return batches

    def __iter__(self) -> Iterable[list[tuple[torch.Tensor, torch.Tensor]]]:
        buffer: list[int] = []
        seen = 0
        record_index = 0
        for record in iter_jsonl(self.paths):
            if record_index < self.skip_examples:
                record_index += 1
                continue
            if self.max_examples and seen >= self.max_examples:
                break
            text = record.get("text") or record.get("content")
            if not isinstance(text, str) or len(text) < 40:
                continue
            formatted = format_example(text, self.tokenizer, self.prompt_format)
            ids = self.tokenizer.encode(formatted, add_special_tokens=True)
            if self.eos_id is not None and (not ids or ids[-1] != self.eos_id):
                ids.append(self.eos_id)
            if len(ids) < 32:
                continue
            buffer.extend(ids)
            seen += 1
            record_index += 1
            while len(buffer) >= self.need:
                chunk = buffer[: self.need]
                del buffer[: self.need]
                yield self._batches(chunk)


def infinite_token_stream(
    paths: list[Path],
    tokenizer: Any,
    seq_len: int,
    micro_batch: int,
    grad_accum: int,
    prompt_format: str,
    max_examples: int,
    skip_examples: int,
) -> Iterable[list[tuple[torch.Tensor, torch.Tensor]]]:
    """Restart the corpus with a new offset each pass for infinite training."""
    epoch = 0
    while True:
        offset = (skip_examples + epoch * 7919) % 100000
        produced = 0
        for batches in TokenStream(
            paths, tokenizer, seq_len, micro_batch, grad_accum,
            prompt_format, max_examples, offset,
        ):
            produced += 1
            yield batches
        epoch += 1
        if produced == 0:
            raise RuntimeError("语料没有产出任何 batch，无法继续无限训练")


def resolve_adapter_path(path: Path) -> Path:
    """Locate a real adapter dir, even if an empty cycle dir was passed."""
    def collect(root: Path) -> list[Path]:
        found: list[Path] = []
        if not root.is_dir():
            return found
        if (root / "adapter_config.json").exists():
            found.append(root)
        for child in root.iterdir():
            if child.is_dir() and (child / "adapter_config.json").exists():
                found.append(child)
        return found

    for base in (path, path.parent):
        candidates = collect(base)
        if candidates:
            def order(item: Path) -> tuple[int, float]:
                match = re.search(r"(\d+)", item.name)
                return (int(match.group(1)) if match else -1, item.stat().st_mtime)
            return sorted(candidates, key=order)[-1]
    return path


def balance_paths(paths: list[Path]) -> list[Path]:
    """Interleave full-program shards with the original corpus.

    Without this, the stream would consume the first 150k short-function
    examples before ever reaching the newly added full-*.zst shards.
    """
    premium = [p for p in paths if p.name.startswith(("full-", "runoob-"))]
    original = [p for p in paths if not p.name.startswith(("full-", "runoob-"))]
    if not premium:
        return paths
    mixed: list[Path] = []
    i = j = 0
    while i < len(premium) or j < len(original):
        for _ in range(1):
            if i < len(premium):
                mixed.append(premium[i])
                i += 1
        for _ in range(2):
            if j < len(original):
                mixed.append(original[j])
                j += 1
    return mixed


def lr_at(step: int, warmup: int, total: int, base_lr: float, min_lr: float) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    if total <= 0:
        # Infinite mode: cosine cycle so training never flatlines at min_lr.
        cycle_len = 2000
        ratio = ((step - warmup) % cycle_len) / cycle_len
        return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(2.0 * math.pi * ratio))
    if step >= total:
        return min_lr
    ratio = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * ratio))


def save_adapter(model: Any, tokenizer: Any, cfg: dict[str, Any], out_dir: Path, suffix: str = "") -> None:
    target = out_dir if not suffix else out_dir / suffix
    target.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(target))
    tokenizer.save_pretrained(str(target))
    (target / "finetune_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"已保存 adapter: {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description="对预训练代码模型做 LoRA/QLoRA 微调")
    parser.add_argument("--config", required=True, help="微调配置 JSON")
    parser.add_argument("--base-model", default="")
    parser.add_argument("--data-dir", default="")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--prompt-format", choices=["chat", "plain"], default="")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--infinite", action="store_true", help="单进程无限训练，直到手动停止")
    parser.add_argument("--micro-batch", type=int, default=0)
    parser.add_argument("--grad-accum", type=int, default=0)
    parser.add_argument("--max-seq-len", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.0)
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--skip-examples", type=int, default=0, help="从第 N 条样本开始读取，避免每轮重复同一批数据")
    parser.add_argument("--seed", type=int, default=0, help="随机种子；0 表示使用配置中的值")
    parser.add_argument("--save-every", type=int, default=0, help="每 N 步保存一次 adapter；0 表示使用配置值")
    parser.add_argument("--lora-r", type=int, default=0)
    parser.add_argument("--lora-alpha", type=int, default=0)
    parser.add_argument("--no-4bit", action="store_true", help="关闭 4bit 量化（需要更大显存）")
    parser.add_argument("--resume-adapter", default="", help="从已有 adapter 继续训练")
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    for key, value in {
        "base_model": args.base_model,
        "data_dir": args.data_dir,
        "out_dir": args.out_dir,
        "prompt_format": args.prompt_format,
        "steps": args.steps,
        "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum,
        "max_seq_len": args.max_seq_len,
        "lr": args.lr,
        "max_examples": args.max_examples,
        "skip_examples": args.skip_examples,
        "save_every": args.save_every,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
    }.items():
        if value:
            cfg[key] = value
    if args.seed:
        cfg["seed"] = args.seed
    if args.no_4bit:
        cfg["load_in_4bit"] = False

    torch.manual_seed(int(cfg["seed"]))
    data_dir = resolve_path(cfg["data_dir"])
    out_dir = resolve_path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = jsonl_paths(data_dir)
    if not paths:
        raise SystemExit(f"没有找到训练数据: {data_dir}")
    print(f"微调模型: {cfg['base_model']}")
    print(f"数据分片: {len(paths)}，输出: {out_dir}")

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # type: ignore
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training  # type: ignore
    except ImportError as exc:
        raise SystemExit("缺少微调依赖，请先安装 requirements-finetune.txt") from exc

    cuda = torch.cuda.is_available()
    if not cuda:
        print("警告：未检测到 CUDA，7B LoRA 实际不可行；以下仅用于脚本连通性检查。")
        cfg["load_in_4bit"] = False
        device = torch.device("cpu")
        compute_dtype = torch.float32
    else:
        device = torch.device("cuda", torch.cuda.current_device())
        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"], token=args.hf_token or None, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {
        "torch_dtype": compute_dtype,
        "token": args.hf_token or None,
        "device_map": {"": device.index} if cuda else "cpu",
    }
    if cfg["load_in_4bit"] and cuda:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        print("启用 4bit QLoRA")
    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], **model_kwargs)
    model.config.use_cache = False

    if cfg["load_in_4bit"] and cuda:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg["gradient_checkpointing"])

    resume = Path(args.resume_adapter) if args.resume_adapter else out_dir
    if args.resume_adapter or (resume / "adapter_config.json").exists():
        resume = resolve_adapter_path(resume)
        print(f"从 adapter 恢复: {resume}")
        model = PeftModel.from_pretrained(model, str(resume), is_trainable=True)
    else:
        lora = LoraConfig(
            r=int(cfg["lora_r"]),
            lora_alpha=int(cfg["lora_alpha"]),
            lora_dropout=float(cfg["lora_dropout"]),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(cfg["lora_target_modules"]),
        )
        model = get_peft_model(model, lora)

    if cfg["gradient_checkpointing"] and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"可训练参数: {trainable:,} ({trainable / 1e6:.2f}M)")

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params, lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"])
    )
    balanced_paths = balance_paths(paths)
    premium_count = sum(1 for p in paths if p.name.startswith(("full-", "runoob-")))
    print(f"数据分片交错：premium={premium_count}, "
          f"original={len(paths) - premium_count}")
    stream_args = (
        balanced_paths,
        tokenizer,
        int(cfg["max_seq_len"]),
        int(cfg["micro_batch"]),
        int(cfg["grad_accum"]),
        cfg["prompt_format"],
        int(cfg["max_examples"]),
        int(cfg.get("skip_examples", 0)),
    )
    total_steps = -1 if args.infinite else int(cfg["steps"])
    stream = infinite_token_stream(*stream_args) if args.infinite else TokenStream(*stream_args)

    log_path = out_dir / "finetune_log.csv"
    need_header = not log_path.exists()
    log_handle = log_path.open("a", encoding="utf-8", newline="")
    logger = csv.writer(log_handle)
    if need_header:
        logger.writerow(["step", "loss", "lr", "elapsed_sec"])

    model.train()
    started = time.time()
    step = 0
    step_label = "∞" if args.infinite else str(total_steps)
    print(f"开始微调：steps={step_label}, 有效 batch={cfg['micro_batch'] * cfg['grad_accum']}")
    try:
        for micro_batches in stream:
            if not args.infinite and step >= total_steps:
                break
            if not micro_batches:
                continue
            lr = lr_at(step, int(cfg["warmup"]), total_steps, float(cfg["lr"]), float(cfg["min_lr"]))
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for input_ids, labels in micro_batches:
                input_ids = input_ids.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                attention_mask = torch.ones_like(input_ids)
                with torch.autocast(
                    device_type=device.type,
                    dtype=compute_dtype,
                    enabled=(device.type == "cuda"),
                ):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss / len(micro_batches)
                loss.backward()
                accum_loss += float(outputs.loss.item()) / len(micro_batches)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

            if step % int(cfg["log_every"]) == 0:
                elapsed = time.time() - started
                print(f"step {step:>5}/{step_label}  loss {accum_loss:.4f}  lr {lr:.2e}  {elapsed:.1f}s")
                logger.writerow([step, f"{accum_loss:.6f}", f"{lr:.8f}", f"{elapsed:.2f}"])
                log_handle.flush()
            if cfg["save_every"] and step % int(cfg["save_every"]) == 0 and step > 0:
                save_adapter(model, tokenizer, cfg, out_dir, suffix=f"step-{step}")
            step += 1
    except KeyboardInterrupt:
        print("\n收到中断，准备保存当前 adapter...")
    finally:
        save_adapter(model, tokenizer, cfg, out_dir)
        log_handle.close()
        print(f"训练结束，用时 {time.time() - started:.1f}s，共 {step} 步，adapter: {out_dir}")


if __name__ == "__main__":
    main()
