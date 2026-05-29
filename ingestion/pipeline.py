"""Pipeline orchestrator: wires Phases 1-4 into one call.

Usage:
    from ingestion import Pipeline, PipelineConfig, Source

    sources = [Source(kind="web", uri=u, metadata={"tenant_id": "demo"})
               for u in URLS]
    pipe = Pipeline(PipelineConfig())
    n = pipe.run(sources)
    print(f"Indexed {n} chunks")
"""
from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import islice
from typing import Iterator

from .chunkers import RecursiveChunker, chunk_stream
from .embedders import FileEmbeddingCache, embed_stream
from .loaders import load
from .models import EmbeddedChunk, Source
from .parsers import parse_stream
from .sinks import InMemorySink, Sink

log = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    chunk_size: int = 500
    chunk_overlap: int = 50
    embed_batch_size: int = 16
    upsert_batch_size: int = 100
    cache_path: str | None = ".cache/embeddings.jsonl"
    pdf_fallback_min_chars: int = 200
    pdf_allow_di_fallback: bool = True
    sink_factory: callable = field(default_factory=lambda: InMemorySink)


def _batched(it: Iterable[EmbeddedChunk], n: int) -> Iterator[list[EmbeddedChunk]]:
    it = iter(it)
    while batch := list(islice(it, n)):
        yield batch


class Pipeline:
    def __init__(self, config: PipelineConfig | None = None, sink: Sink | None = None) -> None:
        self.config = config or PipelineConfig()
        self.sink: Sink = sink if sink is not None else self.config.sink_factory()
        self._chunker = RecursiveChunker(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        self._cache = (
            FileEmbeddingCache(self.config.cache_path) if self.config.cache_path else None
        )

    def run(self, sources: Iterable[Source]) -> int:
        raws = (raw for src in sources for raw in load(src))
        parsed = parse_stream(
            raws,
            pdf_fallback_min_chars=self.config.pdf_fallback_min_chars,
            pdf_allow_di_fallback=self.config.pdf_allow_di_fallback,
        )
        chunks = chunk_stream(parsed, self._chunker)
        embedded = embed_stream(
            chunks, batch_size=self.config.embed_batch_size, cache=self._cache
        )
        total = 0
        for batch in _batched(embedded, self.config.upsert_batch_size):
            n = self.sink.upsert(batch)
            total += n
            log.info("Upserted %d (total=%d)", n, total)
        return total
