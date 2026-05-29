"""CLI entry point.

Examples:
    python -m ingestion.cli --url https://example.com/a --url https://example.com/b
    python -m ingestion.cli --urls-file urls.txt --sink azure-search --tenant demo
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .models import Source
from .pipeline import Pipeline, PipelineConfig
from .sinks import AzureAISearchSink, InMemorySink


def _build_sink(name: str):
    if name == "inmemory":
        return InMemorySink()
    if name == "azure-search":
        return AzureAISearchSink()
    raise ValueError(f"Unknown sink: {name}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run the RAG ingestion pipeline.")
    p.add_argument("--url", action="append", default=[], help="Web URL via LangChain WebBaseLoader (repeatable).")
    p.add_argument("--urls-file", type=Path, help="File with one URL per line (--url style).")
    p.add_argument("--file", action="append", default=[], help="Local file (.txt or .pdf, repeatable).")
    p.add_argument("--http", action="append", default=[], help="HTTP(S) URL fetched via httpx; auto-routes PDFs (repeatable).")
    p.add_argument("--http-file", type=Path, help="File with one HTTP URL per line (--http style).")
    p.add_argument("--blob", action="append", default=[], help="Azure Blob prefix URI: https://<acct>.blob.core.windows.net/<container>/<prefix> (repeatable).")
    p.add_argument("--sink", default="inmemory", choices=["inmemory", "azure-search"])
    p.add_argument("--tenant", default="default", help="tenant_id stamped on every chunk.")
    p.add_argument("--chunk-size", type=int, default=500)
    p.add_argument("--chunk-overlap", type=int, default=50)
    p.add_argument("--pdf-min-chars", type=int, default=200, help="If PyMuPDF returns fewer chars, fall back to Azure DI.")
    p.add_argument("--no-di-fallback", action="store_true", help="Disable Azure Document Intelligence fallback for scanned PDFs.")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    urls = list(args.url)
    if args.urls_file:
        urls.extend(
            u.strip() for u in args.urls_file.read_text(encoding="utf-8").splitlines()
            if u.strip() and not u.startswith("#")
        )
    https = list(args.http)
    if args.http_file:
        https.extend(
            u.strip() for u in args.http_file.read_text(encoding="utf-8").splitlines()
            if u.strip() and not u.startswith("#")
        )
    meta = {"tenant_id": args.tenant}
    sources = [Source(kind="web", uri=u, metadata=meta) for u in urls]
    sources += [Source(kind="file", uri=f, metadata=meta) for f in args.file]
    sources += [Source(kind="http", uri=u, metadata=meta) for u in https]
    sources += [Source(kind="blob", uri=b, metadata=meta) for b in args.blob]
    if not sources:
        p.error("Provide at least one --url, --urls-file, --file, --http, --http-file, or --blob.")

    cfg = PipelineConfig(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        cache_path=None if args.no_cache else ".cache/embeddings.jsonl",
        pdf_fallback_min_chars=args.pdf_min_chars,
        pdf_allow_di_fallback=not args.no_di_fallback,
    )
    pipe = Pipeline(cfg, sink=_build_sink(args.sink))
    n = pipe.run(sources)
    print(f"Indexed {n} chunks into sink={args.sink}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
