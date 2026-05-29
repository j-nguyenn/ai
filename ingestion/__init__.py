"""Ingestion pipeline scaffold.

Implements Phases 1-4 of the retrieval walkthrough:
    Ingest -> Parse -> Chunk -> Embed -> Index.

Each phase is a swappable component. The default wiring mirrors the existing
prototype (web loader -> recursive splitter -> Azure OpenAI embeddings ->
InMemoryVectorStore) so this can run today; the AzureAISearchSink is the
upgrade path documented in the plan.
"""
from .models import Chunk, EmbeddedChunk, ParsedDoc, RawDoc, Source
from .pipeline import Pipeline, PipelineConfig

__all__ = [
    "Chunk",
    "EmbeddedChunk",
    "ParsedDoc",
    "Pipeline",
    "PipelineConfig",
    "RawDoc",
    "Source",
]
