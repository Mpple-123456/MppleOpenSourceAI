#!/usr/bin/env python3
"""Generate code/text with a trained Mpple-Code checkpoint."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from common import PROJECT_ROOT
from model import GPT, GPTConfig


def build_prompt(text: str, lang: str = "") -> str:
    if "### 指令:" in text or "### Instruction:" in text:
        return text
    header = f"### 语言: {lang}\n" if lang else ""
    return f"{header}### 指令:\n{text.strip()}\n\n### 回复:\n"


def load_model(checkpoint_path: Path, device: torch.device):
    if not checkpoint_path.exists():
        raise SystemExit(f"找不到模型检查点: {checkpoint_path}，请先运行 train.py")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = GPTConfig.from_dict(checkpoint["config"])
    model = GPT(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="用训练好的模型生成代码")
    parser.add_argument("--checkpoint", default=str(PROJECT_ROOT / "data" / "checkpoints" / "last.pt"))
    parser.add_argument("--tokenizer", default="", help="默认读取检查点里记录的 tokenizer 路径")
    parser.add_argument("--prompt", default="", help="单次生成的指令")
    parser.add_argument("--prompt-file", default="", help="从文件读取指令")
    parser.add_argument("--lang", default="", help="可选语言标签，如 python / JavaScript")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()

    try:
        from tokenizers import Tokenizer  # type: ignore
    except ImportError as exc:
        raise SystemExit("需要 tokenizers：pip install -r requirements.txt") from exc

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (args.device if args.device != "auto" else "cpu")
    )
    model, checkpoint = load_model(Path(args.checkpoint), device)
    tokenizer_path = Path(args.tokenizer or checkpoint.get("tokenizer") or PROJECT_ROOT / "data" / "tokenizer" / "tokenizer.json")
    if not tokenizer_path.exists():
        raise SystemExit(f"找不到 tokenizer: {tokenizer_path}")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    eos_id = tokenizer.token_to_id("<eos>")

    def run(prompt: str) -> None:
        full = build_prompt(prompt, args.lang)
        encoded = tokenizer.encode(full, add_special_tokens=True)
        idx = torch.tensor([encoded.ids], dtype=torch.long, device=device)
        with torch.no_grad():
            out = model.generate(
                idx,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                eos_token_id=eos_id,
            )
        text = tokenizer.decode(out[0].tolist(), skip_special_tokens=True)
        if "### 回复:" in text:
            text = text.split("### 回复:", 1)[1].lstrip("\n")
        print("\n" + text + "\n")

    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
        run(prompt)
        return
    if args.prompt:
        run(args.prompt)
        return
    if args.interactive or sys.stdin.isatty():
        print("Mpple-Code 交互模式。输入 exit / quit 退出。")
        while True:
            try:
                prompt = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if prompt.lower() in {"exit", "quit", "q"}:
                break
            if prompt:
                run(prompt)
        return
    raise SystemExit("请提供 --prompt、--prompt-file 或 --interactive。")


if __name__ == "__main__":
    main()
