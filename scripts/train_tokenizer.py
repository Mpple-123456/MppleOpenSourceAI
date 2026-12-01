#!/usr/bin/env python3
"""Train a byte-level BPE tokenizer on the normalized JSONL corpus."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterator

from common import PROJECT_ROOT, iter_jsonl, jsonl_paths, open_text_auto, progress

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]


def iter_texts(input_dir: Path, max_examples: int) -> Iterator[str]:
    paths = jsonl_paths(input_dir)
    if not paths:
        raise SystemExit(f"没有找到 JSONL 数据：{input_dir}，请先运行 synthesize.py 或 download_datasets.py")
    count = 0
    for path in paths:
        for record in iter_jsonl(path):
            text = record.get("text") or record.get("content") or record.get("code")
            if not isinstance(text, str) or not text.strip():
                continue
            yield text
            count += 1
            if max_examples and count >= max_examples:
                return


def count_lines(paths: list[Path], cap: int) -> int:
    total = 0
    for path in paths:
        with open_text_auto(path) as handle:
            for _ in handle:
                total += 1
                if cap and total >= cap:
                    return total
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 BPE tokenizer")
    parser.add_argument("--input-dir", default=str(PROJECT_ROOT / "data" / "raw"))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "data" / "tokenizer" / "tokenizer.json"))
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--show-progress", action="store_true")
    args = parser.parse_args()

    try:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers  # type: ignore
    except ImportError as exc:
        raise SystemExit("需要 tokenizers：pip install -r requirements.txt") from exc

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    paths = jsonl_paths(Path(args.input_dir))
    estimated = count_lines(paths, args.max_examples)
    print(f"训练 tokenizer：vocab={args.vocab_size}，约 {estimated} 条文本")

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=args.show_progress,
    )

    texts = iter_texts(Path(args.input_dir), args.max_examples)
    if args.show_progress:
        texts = progress(texts, "training tokenizer", total=estimated or None)
    tokenizer.train_from_iterator(texts, trainer=trainer, length=estimated or None)

    tokenizer.post_processor = processors.TemplateProcessing(
        single="<bos> $A",
        pair="<bos> $A $B:1",
        special_tokens=[
            ("<bos>", tokenizer.token_to_id("<bos>")),
            ("<eos>", tokenizer.token_to_id("<eos>")),
        ],
    )
    tokenizer.save(str(out))

    probe = "### 指令:\n你好\n\n### 回复:\nprint('hello')\n<eos>"
    encoded = tokenizer.encode(probe)
    bos_id = tokenizer.token_to_id("<bos>")
    ids = encoded.ids[1:] if encoded.ids and encoded.ids[0] == bos_id else encoded.ids
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    print(f"已保存: {out}")
    print(f"实际词表: {tokenizer.get_vocab_size()}")
    print(f"探针 token 数: {len(encoded.ids)}")
    print(f"解码一致: {decoded == probe}")
    if decoded != probe:
        print("提示：ByteLevel 解码可能规范化了不可见字符，一般不影响训练。")


if __name__ == "__main__":
    main()
