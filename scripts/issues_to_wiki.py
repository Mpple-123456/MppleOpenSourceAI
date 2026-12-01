#!/usr/bin/env python3
"""Sync GitHub Issues to the repository Wiki.

Designed for GitHub Actions. Creates one Wiki page per issue plus an index page.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.github.com"


def api_get(path: str, token: str) -> list[dict]:
    url = f"{API}{path}"
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "User-Agent": "Mpple-Code-Issues-To-Wiki/1.0",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_issues(repo: str, token: str, state: str, limit: int) -> list[dict]:
    issues: list[dict] = []
    page = 1
    while len(issues) < limit:
        batch = api_get(
            f"/repos/{repo}/issues?state={state}&per_page=100&page={page}&sort=updated&direction=desc",
            token,
        )
        if not batch:
            break
        for issue in batch:
            if "pull_request" in issue:
                continue
            issues.append(issue)
            if len(issues) >= limit:
                break
        page += 1
    return issues


def slugify(text: str, max_len: int = 60) -> str:
    cleaned = re.sub(r"[^\w\u4e00-\u9fff]+", "-", text.strip(), flags=re.UNICODE)
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-")
    return (cleaned[:max_len] or "issue").strip("-")


def issue_page(issue: dict, repo: str) -> str:
    number = issue["number"]
    title = issue.get("title", "")
    state = issue.get("state", "")
    author = (issue.get("user") or {}).get("login", "unknown")
    labels = ", ".join(label["name"] for label in issue.get("labels", [])) or "无"
    created = issue.get("created_at", "")[:10]
    updated = issue.get("updated_at", "")[:10]
    body = issue.get("body") or "_（无正文）_"
    url = issue.get("html_url", f"https://github.com/{repo}/issues/{number}")
    return (
        f"# #{number} {title}\n\n"
        f"- 状态：{state}\n"
        f"- 作者：@{author}\n"
        f"- 标签：{labels}\n"
        f"- 创建：{created}\n"
        f"- 更新：{updated}\n"
        f"- 原文：[Issue #{number}]({url})\n\n"
        "---\n\n"
        f"{body}\n"
    )


def index_page(issues: list[dict], repo: str) -> str:
    lines = [
        "# Issues 索引",
        "",
        f"自动同步自 [{repo}](https://github.com/{repo}/issues)，共 {len(issues)} 条。",
        "",
    ]
    for issue in issues:
        number = issue["number"]
        title = issue.get("title", "")
        state = "已关闭" if issue.get("state") == "closed" else "开放"
        lines.append(f"- [#{number} {title}](Issues/{number:05d}-{slugify(title)}.md)（{state}）")
    lines.append("")
    return "\n".join(lines)


def run_git(args: list[str], cwd: Path, token: str, check: bool = True) -> subprocess.CompletedProcess:
    cmd = ["git"]
    if token:
        basic = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode("ascii")
        cmd += ["-c", f"http.extraheader=AUTHORIZATION: basic {basic}"]
    cmd += args
    return subprocess.run(cmd, cwd=cwd, check=check, text=True, capture_output=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="将 GitHub Issues 同步到 Wiki")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--token", default=os.environ.get("GITHUB_TOKEN", ""), help="GitHub API token")
    parser.add_argument("--wiki-token", default="", help="Wiki 推送 token；默认使用 WIKI_TOKEN 或 --token")
    parser.add_argument("--state", default="all", choices=["open", "closed", "all"])
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--wiki-dir", default="", help="本地 Wiki 仓库路径；默认使用临时目录")
    parser.add_argument("--dry-run", action="store_true", help="只生成页面到 wiki-preview，不推送")
    args = parser.parse_args()

    if not args.repo or not args.token:
        raise SystemExit("需要 GITHUB_REPOSITORY 和 GITHUB_TOKEN；或使用 --repo/--token 参数。")

    wiki_token = args.wiki_token or os.environ.get("WIKI_TOKEN", "") or args.token
    issues = fetch_issues(args.repo, args.token, args.state, args.limit)
    print(f"获取到 {len(issues)} 条 Issue")

    if args.dry_run:
        root = Path("wiki-preview")
        if root.exists():
            shutil.rmtree(root)
        (root / "Issues").mkdir(parents=True, exist_ok=True)
        temp_repo = root
    else:
        temp_repo = Path(args.wiki_dir) if args.wiki_dir else Path(".wiki-sync-tmp")
        if temp_repo.exists():
            shutil.rmtree(temp_repo)
        wiki_url = f"https://github.com/{args.repo}.wiki.git"
        try:
            run_git(["clone", wiki_url, str(temp_repo)], cwd=Path.cwd(), token=wiki_token)
        except subprocess.CalledProcessError as exc:
            raise SystemExit(
                "无法克隆 Wiki。请依次确认：\n"
                "1. 仓库已启用 Wikis；\n"
                "2. 已打开 Wiki 页面并创建第一个页面（未创建时 .wiki.git 可能不存在）；\n"
                "3. WIKI_TOKEN 具备 repo 或 Contents:write 权限。\n"
                f"{exc.stderr.strip()}"
            ) from exc
        (temp_repo / "Issues").mkdir(parents=True, exist_ok=True)

    issues_dir = temp_repo / "Issues"
    for old in issues_dir.glob("*.md"):
        old.unlink()
    for issue in issues:
        number = issue["number"]
        name = f"{number:05d}-{slugify(issue.get('title', ''))}.md"
        (issues_dir / name).write_text(issue_page(issue, args.repo), encoding="utf-8")
    (temp_repo / "Issues.md").write_text(index_page(issues, args.repo), encoding="utf-8")

    if args.dry_run:
        print(f"预览已写入 {temp_repo}")
        return

    run_git(["config", "user.name", "github-actions[bot]"], cwd=temp_repo, token="")
    run_git(["config", "user.email", "41898282+github-actions[bot]@users.noreply.github.com"], cwd=temp_repo, token="")
    run_git(["add", "-A"], cwd=temp_repo, token="")
    status = run_git(["status", "--porcelain"], cwd=temp_repo, token="")
    if not status.stdout.strip():
        print("Wiki 无变化，跳过提交。")
        return
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    run_git(["commit", "-m", f"Sync issues to wiki ({stamp})"], cwd=temp_repo, token="")
    branch = run_git(["symbolic-ref", "--short", "HEAD"], cwd=temp_repo, token="").stdout.strip() or "master"
    try:
        run_git(["push", "origin", f"HEAD:{branch}"], cwd=temp_repo, token=wiki_token)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            "推送 Wiki 失败。默认 GITHUB_TOKEN 通常不能写入 Wiki，请添加仓库 Secret WIKI_TOKEN。\n"
            f"{exc.stderr.strip()}"
        ) from exc
    print("Wiki 同步完成。")


if __name__ == "__main__":
    try:
        main()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        print(f"GitHub API 错误 {exc.code}: {detail}", file=sys.stderr)
        raise SystemExit(1)
