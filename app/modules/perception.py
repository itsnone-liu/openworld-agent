"""
perception.py — 信息感知模块
提供 RSS 采集、网页搜索、本地文件读取三种信息输入方式。
"""

import os
import re
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

import feedparser
import httpx
import yaml


CONFIG_PATH = Path("/root/tools/owagent/config/sources.yaml")
WORKSPACE = Path("/root/tools/owagent")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_config() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def collect_rss() -> list[dict[str, Any]]:
    """
    读取 config/sources.yaml 中的 RSS 源，用 feedparser 抓取最新条目。
    返回结构化 dict 列表，每个 dict 含 timestamp、source、content。
    """
    config = _load_config()
    rss_sources = config.get("sources", {}).get("rss", [])
    results: list[dict[str, Any]] = []

    for src in rss_sources:
        if not src.get("enabled", True):
            continue
        url = src.get("url")
        name = src.get("name", url)
        if not url:
            continue

        try:
            parsed = feedparser.parse(url)
            for entry in parsed.entries[:5]:  # 每个源取最新 5 条
                content_parts = [
                    entry.get("title", ""),
                    entry.get("summary", ""),
                    entry.get("link", ""),
                ]
                content = "\n".join(p for p in content_parts if p).strip()
                results.append(
                    {
                        "timestamp": _now(),
                        "source": f"rss:{name}",
                        "content": content,
                    }
                )
        except Exception as exc:  # pragma: no cover
            results.append(
                {
                    "timestamp": _now(),
                    "source": f"rss:{name}",
                    "content": f"[ERROR] Failed to fetch {url}: {exc}",
                }
            )

    return results


def search_web(query: str) -> list[dict[str, Any]]:
    """
    使用 DuckDuckGo HTML 端点进行简单网页搜索。
    返回结构化 dict 列表，每个 dict 含 timestamp、source、content。
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/115.0.0.0 Safari/537.36"
        )
    }
    results: list[dict[str, Any]] = []

    try:
        with httpx.Client(timeout=30, follow_redirects=True) as client:
            resp = client.get(
                "https://html.duckduckgo.com/html/",
                params={"q": query},
                headers=headers,
            )
            resp.raise_for_status()
            html = resp.text

        snippets = re.findall(
            r'<a[^>]+class="result__a"[^>]*>(.*?)</a>.*?<a[^>]+class="result__snippet"[^>]*>(.*?)</a>',
            html,
            re.S | re.I,
        )

        for idx, (title, snippet) in enumerate(snippets[:10], start=1):
            clean_title = re.sub(r"<[^>]+>", "", title).strip()
            clean_snippet = re.sub(r"<[^>]+>", "", snippet).strip()
            results.append(
                {
                    "timestamp": _now(),
                    "source": f"web:duckduckgo",
                    "content": f"[{idx}] {clean_title}\n{clean_snippet}",
                }
            )

        if not results:
            results.append(
                {
                    "timestamp": _now(),
                    "source": "web:duckduckgo",
                    "content": "[INFO] No results found.",
                }
            )

    except Exception as exc:
        results.append(
            {
                "timestamp": _now(),
                "source": "web:duckduckgo",
                "content": f"[ERROR] Search failed: {exc}",
            }
        )

    return results


def read_local_file(path: str) -> list[dict[str, Any]]:
    """
    读取 data/notes/ 或 data/reports/ 下的本地文件。
    返回结构化 dict 列表，每个 dict 含 timestamp、source、content。
    """
    config = _load_config()
    local_cfg = config.get("sources", {}).get("local", {})
    notes_dir = WORKSPACE / local_cfg.get("notes_dir", "data/notes")
    reports_dir = WORKSPACE / local_cfg.get("reports_dir", "data/reports")

    target = Path(path).expanduser().resolve()

    # 安全检查：只允许读取 notes_dir 或 reports_dir 下的文件
    allowed_roots = {notes_dir.resolve(), reports_dir.resolve()}
    is_allowed = any(
        target == root or root in target.parents for root in allowed_roots
    )

    if not is_allowed:
        return [
            {
                "timestamp": _now(),
                "source": f"local:{path}",
                "content": (
                    f"[ERROR] Access denied. Path must be inside "
                    f"{notes_dir} or {reports_dir}."
                ),
            }
        ]

    if not target.exists():
        return [
            {
                "timestamp": _now(),
                "source": f"local:{path}",
                "content": "[ERROR] File not found.",
            }
        ]

    try:
        text = target.read_text(encoding="utf-8")
        return [
            {
                "timestamp": _now(),
                "source": f"local:{path}",
                "content": text,
            }
        ]
    except Exception as exc:
        return [
            {
                "timestamp": _now(),
                "source": f"local:{path}",
                "content": f"[ERROR] Failed to read file: {exc}",
            }
        ]


def fetch_github_trending() -> list[dict[str, Any]]:
    headers = {"Accept": "application/vnd.github.v3+json"}
    results = []
    try:
        since = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%d")
        url = f"https://api.github.com/search/repositories?q=created:>{since}&sort=stars&order=desc&per_page=10"
        import httpx
        with httpx.Client(timeout=15) as client:
            resp = client.get(url, headers=headers)
            data = resp.json()
        for item in data.get("items", [])[:10]:
            results.append({"timestamp": _now(), "source": "github_trending", "content": f"[GitHub] {item['full_name']} ({item['language'] or '?'}): {item.get('description','') or 'no desc'} ★{item['stargazers_count']}"})
    except Exception as exc:
        results.append({"timestamp": _now(), "source": "github_trending", "content": f"[ERROR] {exc}"})
    return results

def collect_all() -> list[dict[str, Any]]:
    results = collect_rss()
    try:
        results.extend(fetch_github_trending())
    except Exception as e:
        results.append({"timestamp": _now(), "source": "github_trending", "content": f"[ERROR] {e}"})
    return results
