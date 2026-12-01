#!/usr/bin/env python3
"""Parallel crawler for Runoob tutorial pages.

Only tutorial pages allowed by robots.txt are followed. Requests are
rate-limited per batch and use a small worker pool to stay polite.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urljoin, urlparse, urlunparse

from bs4 import BeautifulSoup  # type: ignore
import requests  # type: ignore

from common import PROJECT_ROOT, human_size, parse_size

SEEDS = {
    "cpp": "https://www.runoob.com/cplusplus/cpp-tutorial.html",
    "python3": "https://www.runoob.com/python3/python3-tutorial.html",
    "java": "https://www.runoob.com/java/java-tutorial.html",
    "go": "https://www.runoob.com/go/go-tutorial.html",
    "sql": "https://www.runoob.com/sql/sql-tutorial.html",
    "c": "https://www.runoob.com/cprogramming/c-tutorial.html",
    "ds": "https://www.runoob.com/data-structures/data-structures-tutorial.html",
}
DISALLOWED = ("/wp-admin/", "/feed/", "/trackback/", "/page/", "/try/", "/wp-", "/wp-includes/", "/?s=")


def allowed(url: str, prefixes: tuple[str, ...]) -> bool:
    parsed = urlparse(url)
    if parsed.netloc not in ("www.runoob.com", "runoob.com"):
        return False
    if any(tag in parsed.path for tag in DISALLOWED) or parsed.query.startswith("s="):
        return False
    return any(parsed.path.startswith(prefix) for prefix in prefixes)


def normalize_url(url: str) -> str:
    """Collapse repeated path segments caused by relative links."""
    parsed = urlparse(url)
    parts = [p for p in parsed.path.split("/") if p]
    cleaned: list[str] = []
    for part in parts:
        if not cleaned or cleaned[-1] != part:
            cleaned.append(part)
    path = "/" + "/".join(cleaned) if cleaned else "/"
    return urlunparse(parsed._replace(path=path, query="", fragment=""))


def clean_content(soup: BeautifulSoup, code_lang: str) -> str:
    node = soup.select_one("#content") or soup.select_one(".article-intro")
    if node is None:
        return ""
    for bad in node.select("script, style, .previous-next-links, .article-heading-ad, #ai-info, .comment-signarea"):
        bad.decompose()
    for tag in node.find_all(["h1", "h2", "h3", "h4", "pre"]):
        if tag.name == "pre":
            code = tag.get_text("\n", strip=False).strip()
            tag.replace_with(f"\n```{code_lang}\n{code}\n```\n")
        else:
            tag.insert_before("\n" + "#" * int(tag.name[1]) + " ")
    text = re.sub(r"\n{3,}", "\n\n", node.get_text("\n", strip=True))
    return text.strip()


def lang_for(url: str, languages: list[str]) -> str:
    return next((x for x in languages if f"/{x}/" in url), "code")


def fetch_page(url: str, languages: list[str], prefixes: tuple[str, ...], session: requests.Session):
    response = session.get(url, timeout=20)
    response.raise_for_status()
    response.encoding = response.apparent_encoding or "utf-8"
    soup = BeautifulSoup(response.text, "html.parser")
    title_tag = soup.find("title")
    title = title_tag.get_text(" ", strip=True).split("|")[0].strip() if title_tag else url
    lang = lang_for(url, languages)
    code_lang = {
        "cpp": "cpp", "c": "cpp", "python3": "python", "java": "java",
        "go": "go", "sql": "sql", "ds": "text",
    }.get(lang, "text")
    content = clean_content(soup, code_lang)
    record = None
    if len(content) >= 200:
        instruction = f"详细讲解菜鸟教程《{title}》这一节，并保留其中的示例代码。"
        text = f"### 指令:\n{instruction}\n\n### 回复:\n{content}\n<eos>"
        record = {"source": "runoob", "lang": lang, "url": url, "title": title, "text": text}
    links = []
    for anchor in soup.select("a[href]"):
        next_url = normalize_url(urljoin(url, anchor.get("href", "")))
        if allowed(next_url, prefixes):
            links.append(next_url)
    return url, record, links


def existing_urls(out_dir: Path) -> set[str]:
    urls: set[str] = set()
    for path in out_dir.glob("runoob-*.jsonl"):
        with path.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                try:
                    urls.add(json.loads(line).get("url", ""))
                except Exception:
                    continue
    return urls


def main() -> None:
    parser = argparse.ArgumentParser(description="并行抓取菜鸟教程作为微调语料")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "data" / "raw" / "runoob"))
    parser.add_argument("--target-bytes", default="30MB")
    parser.add_argument("--shard-bytes", default="8MB")
    parser.add_argument("--languages", default="cpp,python3,java,go,sql,c,ds")
    parser.add_argument("--max-pages", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--delay", type=float, default=0.1, help="每批请求后的等待秒数")
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    languages = [x.strip() for x in args.languages.split(",") if x.strip()]
    unknown = [x for x in languages if x not in SEEDS]
    if unknown:
        raise SystemExit(f"未知语言: {unknown}，可选: {list(SEEDS)}")

    target = parse_size(args.target_bytes)
    shard_target = parse_size(args.shard_bytes)
    prefixes = tuple(urlparse(SEEDS[lang]).path.rsplit("/", 1)[0] + "/" for lang in languages)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.reset:
        for path in out_dir.glob("runoob-*.jsonl"):
            path.unlink()

    written = sum(p.stat().st_size for p in out_dir.glob("runoob-*.jsonl"))
    visited = existing_urls(out_dir)
    state_path = out_dir / "runoob_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        frontier = [normalize_url(u) for u in state.get("frontier", [])]
        frontier = list(dict.fromkeys(u for u in frontier if u not in visited))
        seen = {normalize_url(u) for u in state.get("seen", [])} | visited
        print(f"恢复抓取状态：待抓 {len(frontier)} 页，已发现 {len(seen)} 页")
    else:
        frontier = [SEEDS[lang] for lang in languages]
        seen = set(frontier)

    session = requests.Session()
    session.headers.update({"User-Agent": "Mpple-Code-Dataset-Builder/2.0 (educational fine-tuning)"})
    shard_index = len(list(out_dir.glob("runoob-*.jsonl")))
    handle = (out_dir / f"runoob-{shard_index:05d}.jsonl").open("a", encoding="utf-8")
    pages = 0
    started = time.time()
    print(f"开始抓取：目标 {human_size(target)}，已有 {human_size(written)}，workers={args.workers}")

    try:
        while frontier and written < target and pages < args.max_pages:
            batch = frontier[: max(1, args.workers) * 3]
            frontier = frontier[len(batch):]
            results = []
            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                futures = {pool.submit(fetch_page, url, languages, prefixes, session): url for url in batch}
                for future in as_completed(futures):
                    url = futures[future]
                    try:
                        results.append(future.result())
                    except Exception as exc:
                        print(f"  跳过 {url}: {type(exc).__name__}: {exc}")
            for url, record, links in results:
                for next_url in links:
                    if next_url not in seen and next_url not in visited:
                        seen.add(next_url)
                        frontier.append(next_url)
                if record is None or url in visited:
                    continue
                visited.add(url)
                line = json.dumps(record, ensure_ascii=False) + "\n"
                handle.write(line)
                written += len(line.encode("utf-8"))
                pages += 1
                if handle.tell() >= shard_target:
                    handle.close()
                    shard_index += 1
                    handle = (out_dir / f"runoob-{shard_index:05d}.jsonl").open("a", encoding="utf-8")
                if written >= target or pages >= args.max_pages:
                    break
            if pages % 100 < len(results):
                print(f"  已抓 {pages} 页 / {human_size(written)}，用时 {time.time() - started:.1f}s")
            state_path.write_text(
                json.dumps({"frontier": frontier[:50000], "seen": sorted(seen)[:100000]}, ensure_ascii=False),
                encoding="utf-8",
            )
            time.sleep(args.delay)
    finally:
        handle.close()

    print(f"完成：抓取 {pages} 页，总大小 {human_size(written)}，目录 {out_dir}")


if __name__ == "__main__":
    main()
