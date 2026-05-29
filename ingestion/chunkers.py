"""Phase 2 — Chunking.

Default: tiktoken-aware recursive splitter, ~500 tokens / 50 overlap.
Mirrors the existing prototype's choice; tune via PipelineConfig.
"""
from __future__ import annotations

from collections.abc import Iterable

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .models import Chunk, ParsedDoc


class RecursiveChunker:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50) -> None:
        self._splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )

    def split(self, doc: ParsedDoc) -> Iterable[Chunk]:
        for i, text in enumerate(self._splitter.split_text(doc.text)):
            yield Chunk(
                id=Chunk.make_id(doc.source_uri, i, text),
                text=text,
                source_uri=doc.source_uri,
                metadata={**doc.metadata, "title": doc.title, "ordinal": i},
            )


def chunk_stream(docs: Iterable[ParsedDoc], chunker: RecursiveChunker) -> Iterable[Chunk]:
    for doc in docs:
        yield from chunker.split(doc)
