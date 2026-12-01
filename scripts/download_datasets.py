#!/usr/bin/env python3
"""Download public multilingual code datasets from Hugging Face.

By default it collects permissively licensed code from The Stack family and
writes normalized JSONL shards.  Gated datasets require `hf auth login` or
HF_TOKEN; see README.md.
"""
from __future__ import annotations

import argparse
import io
import itertools
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable, Iterator

from common import (
    PROJECT_ROOT,
    format_training_example,
    human_size,
    is_permissive,
    normalize_text,
    parse_size,
    sha1,
)

REPOS = {
    "the-stack-smol": "bigcode/the-stack-smol",
    "the-stack-dedup": "bigcode/the-stack-dedup",
    "self-oss-instruct": "bigcode/self-oss-instruct-sc2-exec-filter-50k",
}

DEFAULT_ALLOW = "mit,apache-2.0,bsd-2-clause,bsd-3-clause,isc,cc0-1.0,unlicense,public-domain,mpl-2.0"


def open_text(path: Path):
    suffix = path.name.lower()
    handle = path.open("rb")
    if suffix.endswith(".zst") or suffix.endswith(".zstd"):
        try:
            import zstandard as zstd  # type: ignore
        except ImportError as exc:
            handle.close()
            raise SystemExit("读取 .zst 文件需要 zstandard：pip install zstandard") from exc
        reader = zstd.ZstdDecompressor().stream_reader(handle)
        return io.TextIOWrapper(reader, encoding="utf-8", errors="ignore")
    return io.TextIOWrapper(handle, encoding="utf-8", errors="ignore")


def iter_raw_records(path: Path) -> Iterator[dict[str, Any]]:
    with open_text(path) as handle:
        first = handle.read(1)
        if not first:
            return
        if first == "[":
            try:
                data = json.loads(first + handle.read())
            except json.JSONDecodeError:
                return
            for item in data:
                if isinstance(item, dict):
                    yield item
            return
        for line in itertools.chain([first], handle):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj


def infer_lang(path_hint: str, obj: dict[str, Any]) -> str:
    for key in ("lang", "language", "programming_language"):
        value = obj.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    parts = [p for p in path_hint.replace("\\", "/").split("/") if p]
    for part in reversed(parts[:-1]):
        if part not in {"data", "train", "test", "validation"} and "." not in part:
            return part.lower()
    return "unknown"


def extract_text(obj: dict[str, Any]) -> str:
    for key in ("content", "text", "code", "source"):
        value = obj.get(key)
        if isinstance(value, str) and value.strip():
            return value
    instruction = obj.get("instruction") or obj.get("question") or obj.get("prompt")
    response = obj.get("response") or obj.get("output") or obj.get("answer")
    if isinstance(instruction, str) and isinstance(response, str):
        return format_training_example(instruction, response, lang="text", source="hf")
    return ""


def normalize_record(obj: dict[str, Any], source: str, path_hint: str, min_chars: int) -> dict[str, Any] | None:
    text = normalize_text(extract_text(obj))
    if len(text) < min_chars:
        return None
    licenses = obj.get("licenses") or obj.get("license") or obj.get("license_info")
    if isinstance(licenses, (str, list, tuple, set)) and not isinstance(licenses, str):
        licenses = list(licenses)
    return {
        "source": source,
        "lang": infer_lang(path_hint, obj),
        "license": licenses,
        "repo": obj.get("repository_name") or obj.get("repo") or "",
        "path": obj.get("path") or path_hint,
        "text": text,
    }


def round_robin(files: list[tuple[str, int]]) -> list[tuple[str, int]]:
    groups: dict[str, list[tuple[str, int]]] = {}
    for name, size in files:
        parts = name.split("/")
        key = parts[1] if len(parts) > 1 and parts[0] == "data" else parts[0]
        groups.setdefault(key, []).append((name, size))
    for key in groups:
        groups[key].sort(key=lambda x: x[1])
    result: list[tuple[str, int]] = []
    while any(groups.values()):
        for key in sorted(groups):
            if groups[key]:
                result.append(groups[key].pop(0))
    return result


def list_repo_files(repo_id: str, token: str | None) -> list[tuple[str, int]]:
    try:
        from huggingface_hub import HfApi  # type: ignore
    except ImportError as exc:
        raise SystemExit("需要 huggingface_hub：pip install -r requirements.txt") from exc
    api = HfApi()
    info = api.repo_info(repo_id=repo_id, repo_type="dataset", files_metadata=True, token=token)
    files: list[tuple[str, int]] = []
    for sibling in info.siblings:
        name = sibling.rfilename
        lower = name.lower()
        if lower.endswith((".jsonl", ".json", ".jsonl.zst", ".json.zst", ".jsonl.zstd")):
            size = int(getattr(sibling, "size", 0) or 0)
            files.append((name, size))
    if not files:
        raise SystemExit(f"在 {repo_id} 中没有找到可解析的 JSON/JSONL 文件（Parquet 暂未支持）。")
    return round_robin(files)


def download_one(repo_id: str, filename: str, token: str | None) -> Path:
    from huggingface_hub import hf_hub_download  # type: ignore

    return Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            token=token,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="从 Hugging Face 下载代码训练数据")
    parser.add_argument("--sources", default="the-stack-smol,self-oss-instruct", help="逗号分隔，或 all")
    parser.add_argument("--target-bytes", default="3GB", help="下载并归一化后的目标字节数")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "data" / "raw" / "web"))
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"), help="HF Token，默认读取 HF_TOKEN")
    parser.add_argument("--allow-licenses", default=DEFAULT_ALLOW)
    parser.add_argument("--allow-unknown-license", action="store_true")
    parser.add_argument("--min-chars", type=int, default=80)
    parser.add_argument("--shard-bytes", default="64MB")
    parser.add_argument("--max-files", type=int, default=0, help="0 表示不限制")
    parser.add_argument("--dry-run", action="store_true", help="只列出候选文件")
    parser.add_argument("--reset", action="store_true", help="清空 web-*.jsonl 后重新下载")
    args = parser.parse_args()

    target = parse_size(args.target_bytes)
    shard_target = parse_size(args.shard_bytes)
    allow = {x.strip().lower() for x in args.allow_licenses.split(",") if x.strip()}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.reset:
        for path in out_dir.glob("web-*.jsonl"):
            path.unlink()

    sources = [x.strip() for x in args.sources.split(",") if x.strip()]
    if "all" in sources:
        sources = list(REPOS)
    unknown = [x for x in sources if x not in REPOS]
    if unknown:
        raise SystemExit(f"未知数据源: {unknown}，可选: {', '.join(REPOS)}")

    seen_hashes: set[str] = set()
    written = sum(p.stat().st_size for p in out_dir.glob("web-*.jsonl"))
    kept = 0
    skipped_license = 0
    started = time.time()

    print(f"目标 {human_size(target)}，已有 {human_size(written)}，输出 {out_dir}")
    if written >= target:
        print("已达到目标，跳过下载。")
        return

    for source in sources:
        repo_id = REPOS[source]
        print(f"\n=== {source} -> {repo_id} ===")
        try:
            files = list_repo_files(repo_id, args.token)
        except SystemExit:
            raise
        except Exception as exc:
            print(f"列出文件失败: {exc}")
            print("如果该数据集是 gated，请先访问数据集页面接受条款，并运行 hf auth login 或设置 HF_TOKEN。")
            continue

        print(f"候选文件 {len(files)} 个，合计约 {human_size(sum(s for _, s in files))}")
        if args.dry_run:
            for name, size in files[:20]:
                print(f"  {human_size(size):>10}  {name}")
            continue

        shard_index = len(list(out_dir.glob(f"web-{source}-*.jsonl")))
        shard_path = out_dir / f"web-{source}-{shard_index:05d}.jsonl"
        handle = shard_path.open("a", encoding="utf-8")
        shard_size = shard_path.stat().st_size if shard_path.exists() else 0
        file_count = 0

        try:
            for filename, remote_size in files:
                if written >= target:
                    break
                if args.max_files and file_count >= args.max_files:
                    break
                file_count += 1
                print(f"[{file_count}] {human_size(remote_size)} {filename}")
                try:
                    local = download_one(repo_id, filename, args.token)
                except Exception as exc:
                    print(f"  下载失败，跳过: {exc}")
                    continue

                try:
                    for obj in iter_raw_records(local):
                        record = normalize_record(obj, source, filename, args.min_chars)
                        if record is None:
                            continue
                        license_value = record["license"]
                        if license_value is not None and not is_permissive(license_value, args.allow_unknown_license, allow):
                            skipped_license += 1
                            continue
                        digest = sha1(record["text"])
                        if digest in seen_hashes:
                            continue
                        seen_hashes.add(digest)
                        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
                        handle.write(line)
                        size = len(line.encode("utf-8"))
                        shard_size += size
                        written += size
                        kept += 1
                        if shard_size >= shard_target and written < target:
                            handle.close()
                            shard_index += 1
                            shard_path = out_dir / f"web-{source}-{shard_index:05d}.jsonl"
                            handle = shard_path.open("w", encoding="utf-8")
                            shard_size = 0
                        if written >= target:
                            break
                    if kept and kept % 5000 < 100:
                        handle.flush()
                        elapsed = max(time.time() - started, 0.001)
                        print(f"  累计 {kept} 条 / {human_size(written)}，速度 {human_size(int(written / elapsed))}/s")
                except Exception as exc:
                    print(f"  解析失败，跳过: {exc}")
                finally:
                    try:
                        local.unlink()
                    except Exception:
                        pass
        finally:
            handle.close()

        if written >= target:
            break

    print(f"\n完成：保留 {kept} 条，跳过受许可限制 {skipped_license} 条，总大小 {human_size(written)}")


if __name__ == "__main__":
    main()
