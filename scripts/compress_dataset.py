#!/usr/bin/env python3
"""Compress JSONL training shards into streaming-readable .zst shards.

The compressed corpus is the deliverable (default target: 5GB). A small zstd
window is used on purpose so the highly templated code corpus compresses to a
practical, resumable size while still decompressing as a normal zstd stream.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import BinaryIO

from common import PROJECT_ROOT, human_size, parse_size

try:
    import zstandard as zstd  # type: ignore
except ImportError as exc:  # pragma: no cover
    raise SystemExit("需要 zstandard：pip install -r requirements.txt") from exc


class CountingWriter:
    def __init__(self, handle: BinaryIO):
        self.handle = handle
        self.written = 0

    def write(self, data: bytes) -> int:
        self.handle.write(data)
        self.written += len(data)
        return len(data)

    def flush(self) -> None:
        self.handle.flush()


class ShardWriter:
    def __init__(self, path: Path, compressor: zstd.ZstdCompressor):
        self.path = path
        self.handle = path.open("wb")
        self.counter = CountingWriter(self.handle)
        self.stream = compressor.stream_writer(self.counter)
        self.compressed = 0

    def write(self, data: bytes) -> None:
        before = self.counter.written
        self.stream.write(data)
        self.compressed += self.counter.written - before

    def close(self) -> None:
        try:
            self.stream.close()
        finally:
            self.handle.close()


def jsonl_paths(input_dir: Path, exclude_dir: Path | None = None) -> list[Path]:
    files = [p for p in input_dir.rglob("*.jsonl") if p.is_file()]
    files += [p for p in input_dir.rglob("*.jsonl.zst") if p.is_file()]
    if exclude_dir is not None:
        exclude = exclude_dir.resolve()
        files = [p for p in files if exclude not in p.resolve().parents]
    return sorted(files)


def main() -> None:
    parser = argparse.ArgumentParser(description="把代码训练数据压缩为 5GB zstd 分片")
    parser.add_argument("--input-dir", default=str(PROJECT_ROOT / "data" / "raw" / "synthetic"))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "data" / "raw" / "compressed"))
    parser.add_argument("--target-bytes", default="5GB", help="压缩后目标总字节数")
    parser.add_argument("--shard-bytes", default="128MB", help="单个压缩分片目标大小")
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--window-log", type=int, default=12, help="zstd 窗口 log2，越小压缩率越低")
    parser.add_argument("--prefix", default="compressed", help="输出分片前缀，例如 full")
    parser.add_argument("--reset", action="store_true", help="删除已有同名前缀分片后重新压缩")
    args = parser.parse_args()

    target = parse_size(args.target_bytes)
    shard_target = parse_size(args.shard_bytes)
    input_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = f"{args.prefix}-*.jsonl.zst"
    meta_name = "compression_meta.json" if args.prefix == "compressed" else f"compression_meta_{args.prefix}.json"

    if args.reset:
        for path in out_dir.glob(pattern):
            path.unlink()

    existing = sorted(out_dir.glob(pattern))
    closed_bytes = sum(p.stat().st_size for p in existing)
    if closed_bytes >= target:
        print(f"已有压缩数据 {human_size(closed_bytes)} >= 目标 {human_size(target)}，无需继续。")
        return

    files = jsonl_paths(input_dir, exclude_dir=out_dir)
    if not files:
        raise SystemExit(f"没有找到输入 JSONL：{input_dir}")

    params = zstd.ZstdCompressionParameters.from_level(args.level, window_log=args.window_log)
    compressor = zstd.ZstdCompressor(compression_params=params)

    shard_index = len(existing)
    shard_path = out_dir / f"{args.prefix}-{shard_index:05d}.jsonl.zst"
    writer = ShardWriter(shard_path, compressor)

    raw_bytes = 0
    kept_lines = 0
    started = time.time()
    print(
        f"开始压缩：目标 {human_size(target)}，已有 {human_size(closed_bytes)}，"
        f"level={args.level}, window_log={args.window_log}，输入分片 {len(files)}"
    )

    try:
        for path in files:
            with path.open("rb") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    writer.write(line if line.endswith(b"\n") else line + b"\n")
                    raw_bytes += len(line)
                    kept_lines += 1

                    total_now = closed_bytes + writer.compressed
                    if total_now >= target:
                        break
                    if writer.compressed >= shard_target:
                        closed_bytes += writer.compressed
                        writer.close()
                        shard_index += 1
                        shard_path = out_dir / f"{args.prefix}-{shard_index:05d}.jsonl.zst"
                        writer = ShardWriter(shard_path, compressor)

                    if kept_lines % 1_000_000 == 0:
                        print(
                            f"  已处理 {kept_lines:,} 行，原始 {human_size(raw_bytes)}，"
                            f"压缩 {human_size(closed_bytes + writer.compressed)}"
                        )
            if closed_bytes + writer.compressed >= target:
                break
    finally:
        final_compressed = writer.compressed
        writer.close()

    total_compressed = sum(p.stat().st_size for p in out_dir.glob(pattern))
    meta = {
        "input_dir": str(input_dir),
        "output_dir": str(out_dir),
        "target_bytes": target,
        "compressed_bytes": total_compressed,
        "raw_bytes_processed": raw_bytes,
        "lines": kept_lines,
        "shards": len(list(out_dir.glob(pattern))),
        "ratio": round(raw_bytes / max(total_compressed, 1), 3),
        "level": args.level,
        "window_log": args.window_log,
    }
    with (out_dir / meta_name).open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)

    if total_compressed < target:
        print(
            f"警告：压缩后只有 {human_size(total_compressed)}，未达到 {human_size(target)}。"
            f"请先用 synthesize.py 生成更多原始数据再运行本脚本。"
        )
    else:
        print(f"完成：压缩数据 {human_size(total_compressed)}，原始 {human_size(raw_bytes)}，比例 {meta['ratio']}x")


if __name__ == "__main__":
    main()
