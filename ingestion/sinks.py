"""Phase 4 — Sinks (where embedded chunks land).

Two sinks shipped:
    * InMemorySink       — LangChain InMemoryVectorStore (matches today's prototype).
    * AzureAISearchSink  — push API for an HNSW + scalar-quantized index
                           (matches the plan's recommended upgrade path).

AzureAISearchSink is a thin wrapper around the REST push API. It does NOT
create the index for you — provision the schema (see the plan) once via
Bicep/portal/CLI, then point this sink at it.
"""
from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Protocol

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

from common.config import embeddings as default_embeddings

from .models import EmbeddedChunk


class Sink(Protocol):
    def upsert(self, batch: Iterable[EmbeddedChunk]) -> int: ...


class InMemorySink:
    """For dev/test. Returns a live InMemoryVectorStore via `.store`."""

    def __init__(self, embedder=default_embeddings) -> None:
        self.store = InMemoryVectorStore(embedding=embedder)

    def upsert(self, batch: Iterable[EmbeddedChunk]) -> int:
        docs: list[Document] = []
        ids: list[str] = []
        vectors: list[list[float]] = []
        for ec in batch:
            docs.append(
                Document(
                    page_content=ec.chunk.text,
                    metadata={"source_uri": ec.chunk.source_uri, **ec.chunk.metadata},
                )
            )
            ids.append(ec.chunk.id)
            vectors.append(ec.vector)
        # InMemoryVectorStore lacks a "use these precomputed vectors" path in
        # all LC versions, so we add documents and let it re-embed only if
        # needed. For the in-memory dev sink this is acceptable.
        self.store.add_documents(docs, ids=ids)
        return len(ids)


class AzureAISearchSink:
    """Push embedded chunks to an existing Azure AI Search index.

    Auth: Entra ID via DefaultAzureCredential (assign `Search Index Data
    Contributor` to your identity on the service).

    Field mapping assumes the schema in the plan: id, chunk, chunk_vector,
    source_uri, title, tenant_id, tags, updated_at.
    """

    def __init__(
        self,
        endpoint: str | None = None,
        index_name: str | None = None,
    ) -> None:
        try:
            from azure.identity import DefaultAzureCredential
            from azure.search.documents import SearchClient
        except ImportError as e:  # pragma: no cover - optional dep
            raise ImportError(
                "Install azure-search-documents and azure-identity: "
                "pip install azure-search-documents azure-identity"
            ) from e

        self._endpoint = endpoint or os.environ["AZURE_SEARCH_ENDPOINT"]
        self._index = index_name or os.environ["AZURE_SEARCH_INDEX_NAME"]
        self._client = SearchClient(
            endpoint=self._endpoint,
            index_name=self._index,
            credential=DefaultAzureCredential(),
        )

    def upsert(self, batch: Iterable[EmbeddedChunk]) -> int:
        actions: list[dict] = []
        for ec in batch:
            md = ec.chunk.metadata
            actions.append(
                {
                    "@search.action": "mergeOrUpload",
                    "id": ec.chunk.id,
                    "chunk": ec.chunk.text,
                    "chunk_vector": ec.vector,
                    "source_uri": ec.chunk.source_uri,
                    "title": md.get("title") or "",
                    "tenant_id": md.get("tenant_id") or "default",
                    "tags": md.get("tags") or [],
                }
            )
            if "updated_at" in md:
                actions[-1]["updated_at"] = md["updated_at"]
        if not actions:
            return 0
        results = self._client.upload_documents(documents=actions)
        failed = [r for r in results if not r.succeeded]
        if failed:
            raise RuntimeError(f"{len(failed)}/{len(actions)} docs failed to index")
        return len(actions)
