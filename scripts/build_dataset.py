#!/usr/bin/env python3
"""Tokenize JSONL shards into packed binary token streams for training."""
from __future__ import annotations

import argparse
import array
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import BinaryIO

from common import PROJECT_ROOT, human_size, iter_jsonl, jsonl_paths, parse_size


class PackedWriter:
    def __init__(self, path: Path, typecode: str, flush_every: int = 65536):
        self.path = path
        self.typecode = typecode
        self.flush_every = flush_every
        self.buffer = array.array(typecode)
        self.handle: BinaryIO = path.open("wb")
        self.count = 0

    def extend(self, ids: list[int]) -> None:
        self.buffer.extend(ids)
        self.count += len(ids)
        if len(self.buffer) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if self.buffer:
            self.buffer.tofile(self.handle)
            self.buffer = array.array(self.typecode)

    def close(self) -> None:
        self.flush()
        self.handle.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="把 JSONL 语料编码为训练用 token 二进制流")
    parser.add_argument("--input-dir", default=str(PROJECT_ROOT / "data" / "raw"))
    parser.add_argument("--tokenizer", default=str(PROJECT_ROOT / "data" / "tokenizer" / "tokenizer.json"))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "data" / "processed"))
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--min-tokens", type=int, default=32)
    parser.add_argument("--max-tokens", default="0", help="0 表示全部；支持 100M / 1GB 这种 token 数写法")
    parser.add_argument("--no-dedupe", action="store_true", help="跳过去重，降低内存占用")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        from tokenizers import Tokenizer  # type: ignore
    except ImportError as exc:
        raise SystemExit("需要 tokenizers：pip install -r requirements.txt") from exc

    tokenizer_path = Path(args.tokenizer)
    if not tokenizer_path.exists():
        raise SystemExit(f"找不到 tokenizer: {tokenizer_path}，请先运行 train_tokenizer.py")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = tokenizer.get_vocab_size()
    eos_id = tokenizer.token_to_id("<eos>")
    typecode = "H" if vocab_size <= 65535 else "I"
    bytes_per_token = 2 if typecode == "H" else 4

    max_tokens = parse_size(args.max_tokens)
    input_dir = Path(args.input_dir)
    paths = jsonl_paths(input_dir)
    if not paths:
        raise SystemExit(f"没有找到 JSONL 数据：{input_dir}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_writer = PackedWriter(out_dir / "train.bin", typecode)
    val_writer = PackedWriter(out_dir / "val.bin", typecode)

    source_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    seen: set[str] = set()
    docs = 0
    kept = 0
    skipped_short = 0
    skipped_dup = 0
    started = time.time()

    print(f"编码语料：vocab={vocab_size}, dtype={typecode}, 输入分片 {len(paths)}")

    try:
        for path in paths:
            for record in iter_jsonl(path):
                docs += 1
                text = record.get("text") or record.get("content") or record.get("code")
                if not isinstance(text, str) or len(text) < 40:
                    skipped_short += 1
                    continue
                digest = hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()
                if not args.no_dedupe:
                    if digest in seen:
                        skipped_dup += 1
                        continue
                    seen.add(digest)

                encoding = tokenizer.encode(text, add_special_tokens=True)
                ids = list(encoding.ids)
                if eos_id is not None and (not ids or ids[-1] != eos_id):
                    ids.append(eos_id)
                if len(ids) < args.min_tokens:
                    skipped_short += 1
                    continue

                is_val = (int(digest[:8], 16) % 10000) < int(args.val_ratio * 10000)
                writer = val_writer if is_val else train_writer
                writer.extend(ids)
                kept += 1
                source_counts[str(record.get("source", "unknown"))] += 1
                lang_counts[str(record.get("lang", "unknown"))] += 1

                total_tokens = train_writer.count + val_writer.count
                if max_tokens and total_tokens >= max_tokens:
                    break
                if kept % 20000 == 0:
                    train_writer.flush()
                    val_writer.flush()
                    elapsed = max(time.time() - started, 0.001)
                    print(f"  已保留 {kept} 篇 / {total_tokens:,} tokens / {human_size(total_tokens * bytes_per_token)}")
            if max_tokens and (train_writer.count + val_writer.count) >= max_tokens:
                break
    finally:
        train_writer.close()
        val_writer.close()

    total_tokens = train_writer.count + val_writer.count
    meta = {
        "tokenizer": str(tokenizer_path),
        "vocab_size": vocab_size,
        "dtype": typecode,
        "bytes_per_token": bytes_per_token,
        "train_tokens": train_writer.count,
        "val_tokens": val_writer.count,
        "total_tokens": total_tokens,
        "train_bytes": train_writer.path.stat().st_size,
        "val_bytes": val_writer.path.stat().st_size,
        "documents_scanned": docs,
        "documents_kept": kept,
        "skipped_short": skipped_short,
        "skipped_duplicate": skipped_dup,
        "dedupe": not args.no_dedupe,
        "sources": source_counts.most_common(),
        "languages": lang_counts.most_common(),
    }
    with (out_dir / "dataset_meta.json").open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)

    print(f"完成：{kept} 篇，{total_tokens:,} tokens，train={human_size(meta['train_bytes'])}，val={human_size(meta['val_bytes'])}")
    print(f"元数据：{out_dir / 'dataset_meta.json'}")


if __name__ == "__main__":
    main()
