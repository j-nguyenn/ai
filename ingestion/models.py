"""Typed records that flow between pipeline phases.

Each stage of the pipeline produces a narrower, more processed shape:
    Source     -> what to fetch
    RawDoc     -> bytes/text + provenance (Phase 1)
    ParsedDoc  -> clean text + structured metadata (Phase 1)
    Chunk      -> retrieval unit (Phase 2)
    EmbeddedChunk -> chunk + vector (Phase 3) -> sink (Phase 4)
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal


SourceKind = Literal["web", "blob", "sharepoint", "file", "parquet", "http"]


@dataclass(frozen=True)
class Source:
    """A pointer to something to ingest. The loader chosen by `kind`."""

    kind: SourceKind
    uri: str
    # Optional caller-supplied metadata propagated to every produced chunk
    # (tenant_id, acl_groups, tags, etc.). Keep keys lowercase + ascii.
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RawDoc:
    """Output of a loader: untyped bytes/text plus origin.

    Text loaders populate `content`. Binary loaders (PDFs, etc.) populate
    `content_bytes` and leave `content` empty; the parser dispatches on
    `content_type`.
    """

    source_uri: str
    content: str = ""
    content_type: str = "text/plain"
    content_bytes: bytes | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedDoc:
    """Output of a parser: clean text with structural + provenance metadata."""

    source_uri: str
    text: str
    title: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


@dataclass
class Chunk:
    """A retrieval unit. `id` is deterministic so re-runs are idempotent."""

    id: str
    text: str
    source_uri: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def make_id(source_uri: str, ordinal: int, text: str) -> str:
        h = hashlib.sha256(f"{source_uri}|{ordinal}|{text}".encode()).hexdigest()
        return h[:32]


@dataclass
class EmbeddedChunk:
    chunk: Chunk
    vector: list[float]
    embedded_at: datetime = field(default_factory=datetime.utcnow)
