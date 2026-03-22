import argparse
from pathlib import Path

from travel_rag.config import DEFAULT_CONFIG
from travel_rag.crawler import crawl_urls_sync, parse_urls
from travel_rag.indexer import TravelIndex
from travel_rag.ui import launch_app


def _read_sources_from_file(path: Path) -> list[str]:
    return parse_urls(path.read_text(encoding="utf-8"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline travel RAG")
    subparsers = parser.add_subparsers(dest="command", required=True)

    crawl_parser = subparsers.add_parser("crawl", help="Crawl URLs into docs/")
    crawl_parser.add_argument("urls", nargs="*", help="URLs to crawl")
    crawl_parser.add_argument(
        "--sources-file",
        type=Path,
        default=Path("travel_sources.txt"),
        help="Optional file containing one URL per line.",
    )

    subparsers.add_parser("reindex", help="Rebuild the Chroma index from docs/")
    subparsers.add_parser("status", help="Show current index status")

    serve_parser = subparsers.add_parser("serve", help="Launch the Gradio app")
    serve_parser.add_argument("--host", default=DEFAULT_CONFIG.host)
    serve_parser.add_argument("--port", type=int, default=DEFAULT_CONFIG.port)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "crawl":
        urls = list(args.urls)
        if args.sources_file.exists():
            urls.extend(_read_sources_from_file(args.sources_file))
        unique_urls = list(dict.fromkeys(urls))
        if not unique_urls:
            raise SystemExit("No URLs provided. Pass URLs directly or populate travel_sources.txt.")
        results = crawl_urls_sync(unique_urls, DEFAULT_CONFIG.docs_dir)
        index = TravelIndex(DEFAULT_CONFIG)
        index.ensure_index(force_rebuild=True)
        print(f"Crawled {len(results)} URL(s) and rebuilt the index.")
        return

    if args.command == "reindex":
        index = TravelIndex(DEFAULT_CONFIG)
        state = index.ensure_index(force_rebuild=True)
        print(
            f"Indexed {state.doc_count} markdown file(s) into {state.chunk_count} chunk(s)."
        )
        return

    if args.command == "status":
        index = TravelIndex(DEFAULT_CONFIG)
        print(index.get_status())
        return

    if args.command == "serve":
        launch_app(host=args.host, port=args.port)
