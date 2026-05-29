"""Phase 3 — Embedding.

Batches calls to Azure OpenAI (via `common.config.embeddings`) and caches by
content hash so reindex runs don't re-pay for unchanged chunks.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from common.config import embeddings as default_embeddings

from .models import Chunk, EmbeddedChunk


class FileEmbeddingCache:
    """Tiny on-disk content-hash -> vector cache. JSONL, append-only."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._mem: dict[str, list[float]] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line:
                    continue
                rec = json.loads(line)
                self._mem[rec["k"]] = rec["v"]

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get(self, text: str) -> list[float] | None:
        return self._mem.get(self.key(text))

    def put(self, text: str, vector: list[float]) -> None:
        k = self.key(text)
        if k in self._mem:
            return
        self._mem[k] = vector
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"k": k, "v": vector}) + "\n")


def _batches(it: Iterable[Chunk], size: int) -> Iterator[list[Chunk]]:
    buf: list[Chunk] = []
    for c in it:
        buf.append(c)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf


def embed_stream(
    chunks: Iterable[Chunk],
    *,
    batch_size: int = 16,
    cache: FileEmbeddingCache | None = None,
    embedder=default_embeddings,
) -> Iterable[EmbeddedChunk]:
    for batch in _batches(chunks, batch_size):
        to_embed_idx: list[int] = []
        vectors: list[list[float] | None] = [None] * len(batch)
        if cache is not None:
            for i, ch in enumerate(batch):
                cached = cache.get(ch.text)
                if cached is None:
                    to_embed_idx.append(i)
                else:
                    vectors[i] = cached
        else:
            to_embed_idx = list(range(len(batch)))

        if to_embed_idx:
            texts = [batch[i].text for i in to_embed_idx]
            fresh = embedder.embed_documents(texts)
            for i, v in zip(to_embed_idx, fresh):
                vectors[i] = v
                if cache is not None:
                    cache.put(batch[i].text, v)

        for ch, v in zip(batch, vectors):
            assert v is not None
            yield EmbeddedChunk(chunk=ch, vector=v)
