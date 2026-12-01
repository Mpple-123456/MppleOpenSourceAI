"""Shared helpers for the Mpple-Code data and training pipeline."""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable, Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[1]

LANG_LABELS = {
    "python": "Python",
    "javascript": "JavaScript",
    "typescript": "TypeScript",
    "java": "Java",
    "cpp": "C++",
    "c": "C",
    "csharp": "C#",
    "go": "Go",
    "rust": "Rust",
    "php": "PHP",
    "ruby": "Ruby",
    "swift": "Swift",
    "kotlin": "Kotlin",
    "sql": "SQL",
    "bash": "Bash",
    "shell": "Shell",
    "html": "HTML",
    "css": "CSS",
    "markdown": "Markdown",
    "json": "JSON",
}

PERMISSIVE_LICENSES = {
    "mit",
    "apache-2.0",
    "apache 2.0",
    "bsd-2-clause",
    "bsd-3-clause",
    "isc",
    "cc0-1.0",
    "cc0",
    "unlicense",
    "public-domain",
    "public domain",
    "mpl-2.0",
}

SIZE_UNITS = {
    "b": 1,
    "k": 1024,
    "kb": 1024,
    "m": 1024 ** 2,
    "mb": 1024 ** 2,
    "g": 1024 ** 3,
    "gb": 1024 ** 3,
    "t": 1024 ** 4,
    "tb": 1024 ** 4,
}


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def parse_size(value: str | int | float) -> int:
    """Parse sizes like 5GB, 500MB, 1024 into bytes (binary units)."""
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip().lower().replace(",", "")
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*([a-z]*)", text)
    if not match:
        raise ValueError(f"无法解析大小: {value!r}，示例: 5GB / 500MB / 1048576")
    number, unit = match.groups()
    multiplier = SIZE_UNITS.get(unit or "b")
    if multiplier is None:
        raise ValueError(f"未知单位: {unit!r}")
    return int(float(number) * multiplier)


def human_size(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.2f}{unit}"
        value /= 1024
    return f"{value:.2f}TB"


def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()


def normalize_text(text: str, max_chars: int = 200_000) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    text = text.strip()
    if len(text) > max_chars:
        text = text[:max_chars].rsplit("\n", 1)[0]
    return text


def content_of(record: dict[str, Any]) -> str:
    for key in ("content", "text", "code", "source", "body", "snippet"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def open_text_auto(path: Path):
    """Open plain JSONL or zstd-compressed JSONL as a text stream."""
    name = path.name.lower()
    if name.endswith((".zst", ".zstd")):
        try:
            import zstandard as zstd  # type: ignore
        except ImportError as exc:
            raise SystemExit("读取 .zst 数据需要 zstandard：pip install -r requirements.txt") from exc
        raw = path.open("rb")
        reader = zstd.ZstdDecompressor().stream_reader(raw)
        return io.TextIOWrapper(reader, encoding="utf-8", errors="ignore")
    return path.open("r", encoding="utf-8", errors="ignore")


def jsonl_paths(input_dir: str | Path) -> list[Path]:
    root = Path(input_dir)
    files = [p for p in root.rglob("*.jsonl") if p.is_file()]
    files += [p for p in root.rglob("*.jsonl.zst") if p.is_file()]
    files += [p for p in root.rglob("*.jsonl.zstd") if p.is_file()]
    return sorted(files)


def iter_jsonl(paths: str | Path | Iterable[str | Path]) -> Iterator[dict[str, Any]]:
    if isinstance(paths, (str, Path)):
        paths = [paths]
    for raw_path in paths:
        path = Path(raw_path)
        if not path.exists():
            continue
        with open_text_auto(path) as handle:
            for line_no, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    obj.setdefault("_source_file", str(path))
                    obj.setdefault("_line_no", line_no)
                    yield obj


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> int:
    path = Path(path)
    ensure_dir(path.parent)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    return count


def append_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> int:
    path = Path(path)
    ensure_dir(path.parent)
    count = 0
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    return count


def load_identity_pairs(path: str | Path | None = None) -> list[tuple[str, str]]:
    path = Path(path) if path else PROJECT_ROOT / "xunlian.json"
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        return [(str(k), str(v)) for k, v in data.items()]
    if isinstance(data, list):
        pairs = []
        for item in data:
            if isinstance(item, dict):
                q = item.get("instruction") or item.get("q") or item.get("question")
                a = item.get("output") or item.get("a") or item.get("answer")
                if q and a:
                    pairs.append((str(q), str(a)))
        return pairs
    return []


def format_training_example(
    instruction: str,
    response: str,
    lang: str = "text",
    source: str = "synthetic",
) -> str:
    label = LANG_LABELS.get(lang, lang)
    header = f"### 语言: {label}\n" if lang and lang != "text" else ""
    return (
        "### 指令:\n"
        f"{normalize_text(instruction, max_chars=20_000)}\n\n"
        "### 回复:\n"
        f"{normalize_text(response, max_chars=160_000)}\n"
        "<eos>"
    )


def is_permissive(
    licenses: Any,
    allow_unknown: bool = False,
    allowed: set[str] | None = None,
) -> bool:
    allowed_set = PERMISSIVE_LICENSES if allowed is None else allowed
    if not licenses:
        return allow_unknown
    if isinstance(licenses, str):
        values = [licenses]
    elif isinstance(licenses, (list, tuple, set)):
        values = list(licenses)
    else:
        return allow_unknown
    if not values:
        return allow_unknown
    normalized = {str(v).strip().lower() for v in values}
    if any(v in allowed_set for v in normalized):
        return True
    if any(("unknown" in v or v in {"", "none", "null"}) for v in normalized):
        return allow_unknown
    return False


def progress(iterable: Iterable, desc: str, total: int | None = None) -> Iterable:
    try:
        from tqdm.auto import tqdm  # type: ignore

        return tqdm(iterable, desc=desc, total=total)
    except Exception:
        return iterable


def token_count_estimate(text: str) -> int:
    # Rough estimate only; CJK counts as ~1 token per char, ASCII ~4 chars/token.
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = max(0, len(text) - cjk)
    return cjk + other // 4
