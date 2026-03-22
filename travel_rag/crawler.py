import asyncio
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List
from urllib.parse import urlparse

from travel_rag.config import DEFAULT_CONFIG

_crawl4ai_base_directory = DEFAULT_CONFIG.storage_dir / "crawl4ai_runtime"
_crawl4ai_base_directory.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("CRAWL4_AI_BASE_DIRECTORY", str(_crawl4ai_base_directory))

from crawl4ai import AsyncWebCrawler, CrawlerRunConfig


def parse_urls(raw_text: str) -> List[str]:
    urls = []
    for line in raw_text.splitlines():
        candidate = line.strip()
        if not candidate or candidate.startswith("#"):
            continue
        urls.append(candidate)
    return urls


def slugify(value: str) -> str:
    lowered = value.strip().lower()
    normalized = re.sub(r"[^a-z0-9]+", "-", lowered)
    return normalized.strip("-") or "travel-note"


def build_filename(url: str, title: str) -> str:
    parsed = urlparse(url)
    host = slugify(parsed.netloc or "source")
    title_slug = slugify(title)
    return f"{host}-{title_slug}.md"


def extract_markdown(result: object) -> str:
    candidates = [
        getattr(result, "markdown", None),
        getattr(getattr(result, "markdown_v2", None), "raw_markdown", None),
        getattr(getattr(result, "markdown_v2", None), "fit_markdown", None),
    ]
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return ""


def extract_title(markdown: str, url: str) -> str:
    for line in markdown.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    parsed = urlparse(url)
    fallback = parsed.path.rsplit("/", 1)[-1].replace("-", " ").replace("_", " ").strip()
    return fallback.title() or parsed.netloc or url


def escape_metadata(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def serialize_markdown_document(title: str, url: str, markdown: str) -> str:
    crawled_at = datetime.now(timezone.utc).isoformat()
    metadata = "\n".join(
        [
            "---",
            f'title: "{escape_metadata(title)}"',
            f'source_url: "{escape_metadata(url)}"',
            f'crawled_at: "{crawled_at}"',
            "---",
            "",
        ]
    )
    return f"{metadata}{markdown.strip()}\n"


@dataclass
class CrawlResult:
    url: str
    path: Path
    title: str


async def _crawl_all(urls: Iterable[str], docs_dir: Path) -> List[CrawlResult]:
    docs_dir.mkdir(parents=True, exist_ok=True)
    saved_files: List[CrawlResult] = []
    async with AsyncWebCrawler() as crawler:
        for url in urls:
            result = await crawler.arun(url=url, config=CrawlerRunConfig())
            success = bool(getattr(result, "success", False))
            if not success:
                error_message = getattr(result, "error_message", "Unknown crawl error")
                raise RuntimeError(f"Failed to crawl {url}: {error_message}")

            markdown = extract_markdown(result)
            if not markdown:
                raise RuntimeError(f"Failed to extract markdown from {url}")

            title = extract_title(markdown, url)
            file_path = docs_dir / build_filename(url, title)
            file_path.write_text(
                serialize_markdown_document(title=title, url=url, markdown=markdown),
                encoding="utf-8",
            )
            saved_files.append(CrawlResult(url=url, path=file_path, title=title))
    return saved_files


async def crawl_urls(urls: Iterable[str], docs_dir: Path) -> List[CrawlResult]:
    """Crawl URLs and save to docs_dir. Must be awaited or wrapped with asyncio.run()."""
    return await _crawl_all(urls=urls, docs_dir=docs_dir)


def crawl_urls_sync(urls: Iterable[str], docs_dir: Path) -> List[CrawlResult]:
    """Synchronous wrapper for crawl_urls - use only in CLI contexts."""
    return asyncio.run(crawl_urls(urls=urls, docs_dir=docs_dir))
