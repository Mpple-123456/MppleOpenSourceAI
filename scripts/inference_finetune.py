#!/usr/bin/env python3
"""Generate with a base code model plus a LoRA adapter produced by finetune.py."""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import torch


def build_prompt(prompt: str, tokenizer, fmt: str) -> str:
    if fmt == "chat" and hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return f"### Instruction:\n{prompt.strip()}\n\n### Response:\n"


def resolve_adapter_path(path: Path) -> Path:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="用微调后的 adapter 生成代码")
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--base-model", default="", help="覆盖配置里的基座模型路径/ID")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--prompt-file", default="")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--no-adapter", action="store_true", help="只用基座模型，不加载 LoRA adapter")
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    args = parser.parse_args()

    adapter_dir = Path(args.adapter_dir)
    if not args.no_adapter:
        adapter_dir = resolve_adapter_path(adapter_dir)
    cfg_path = adapter_dir / "finetune_config.json"
    if not cfg_path.exists():
        raise SystemExit(f"缺少 finetune_config.json: {adapter_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # type: ignore
        from peft import PeftModel  # type: ignore
    except ImportError as exc:
        raise SystemExit("缺少微调依赖，请先安装 requirements-finetune.txt") from exc

    cuda = torch.cuda.is_available()
    device = torch.device("cuda", torch.cuda.current_device()) if cuda else torch.device("cpu")
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else (torch.float16 if cuda else torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir), token=args.hf_token or None, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = {"torch_dtype": dtype, "token": args.hf_token or None}
    if cuda and cfg.get("load_in_4bit", True):
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        kwargs["device_map"] = {"": device.index}
    elif cuda:
        kwargs["device_map"] = {"": device.index}

    base_model = args.base_model or cfg["base_model"]
    print(f"base model: {base_model}")
    base = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
    if args.no_adapter:
        model = base
    else:
        model = PeftModel.from_pretrained(base, str(adapter_dir)).to(device)
    model.eval()

    prompt = Path(args.prompt_file).read_text(encoding="utf-8") if args.prompt_file else args.prompt
    if not prompt:
        raise SystemExit("请提供 --prompt 或 --prompt-file")
    text = build_prompt(prompt, tokenizer, cfg.get("prompt_format", "chat"))
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.temperature > 0,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = output[0][inputs["input_ids"].shape[1] :]
    print(tokenizer.decode(new_tokens, skip_special_tokens=True))


if __name__ == "__main__":
    main()
