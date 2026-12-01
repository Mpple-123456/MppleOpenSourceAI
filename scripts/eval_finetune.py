#!/usr/bin/env python3
"""Batch-generate answers for a fixed prompt set to compare model checkpoints."""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # type: ignore
from peft import PeftModel  # type: ignore

from inference_finetune import build_prompt, resolve_adapter_path


def parse_args():
    parser = argparse.ArgumentParser(description="批量测试微调模型")
    parser.add_argument("--adapter-dir", default="data/adapters/qwen25-coder-3b")
    parser.add_argument("--base-model", default="")
    parser.add_argument("--prompt-file", default="eval_prompts.txt")
    parser.add_argument("--output", default="")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--no-adapter", action="store_true")
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    return parser.parse_args()


def fenced_blocks(text: str, lang: str) -> list[str]:
    return re.findall(rf"```{lang}\s*\n(.*?)```", text, flags=re.S)


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parent.parent
    adapter_dir = resolve_adapter_path(root / args.adapter_dir)
    cfg = json.loads((adapter_dir / "finetune_config.json").read_text(encoding="utf-8"))
    base_model = args.base_model or cfg["base_model"]
    output = Path(args.output) if args.output else root / "data" / "eval_results" / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)

    prompts_path = root / args.prompt_file
    prompts = [
        line.strip() for line in prompts_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]

    cuda = torch.cuda.is_available()
    device = torch.device("cuda", torch.cuda.current_device()) if cuda else torch.device("cpu")
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else (torch.float16 if cuda else torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir), token=args.hf_token or None, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = {"torch_dtype": dtype, "token": args.hf_token or None}
    if cuda:
        kwargs["device_map"] = {"": device.index}
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    base = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
    model = base if args.no_adapter else PeftModel.from_pretrained(base, str(adapter_dir)).to(device)
    model.eval()

    print(f"base: {base_model}")
    print(f"adapter: {'OFF' if args.no_adapter else str(adapter_dir)}")
    print(f"prompts: {len(prompts)}, output: {output}")

    with output.open("w", encoding="utf-8") as handle:
        for index, prompt in enumerate(prompts, 1):
            started = time.time()
            text = build_prompt(prompt, tokenizer, cfg.get("prompt_format", "chat"))
            inputs = tokenizer(text, return_tensors="pt").to(device)
            with torch.no_grad():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=args.temperature > 0,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    pad_token_id=tokenizer.pad_token_id,
                )
            new_ids = generated[0][inputs["input_ids"].shape[1]:]
            answer = tokenizer.decode(new_ids, skip_special_tokens=True)
            py_ok = None
            py_blocks = fenced_blocks(answer, "python") + fenced_blocks(answer, "py")
            if py_blocks:
                try:
                    ast.parse(py_blocks[0])
                    py_ok = True
                except SyntaxError:
                    py_ok = False
            record = {
                "index": index,
                "prompt": prompt,
                "answer": answer,
                "python_syntax_ok": py_ok,
                "seconds": round(time.time() - started, 2),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"[{index}/{len(prompts)}] {prompt[:40]}... {record['seconds']}s python_ok={py_ok}")

    print(f"评测结果: {output}")


if __name__ == "__main__":
    main()
