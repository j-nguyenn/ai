# Ingestion Pipeline (Scaffold)

Implements **Phases 1–4** of the retrieval walkthrough (`plan-retrievalSystemWalkthrough.prompt.md`).

```
Source -> [load] -> RawDoc -> [parse] -> ParsedDoc -> [chunk] -> Chunk -> [embed] -> EmbeddedChunk -> [sink] -> index
         Phase 1                Phase 1               Phase 2              Phase 3                  Phase 4
```

## Layout

| File           | Phase | Responsibility                                                            |
| -------------- | ----- | ------------------------------------------------------------------------- |
| `models.py`    | —     | Typed records (`Source`, `RawDoc`, `ParsedDoc`, `Chunk`, `EmbeddedChunk`) |
| `loaders.py`   | 1a    | Pluggable loaders (`web` shipped; `blob`/`sharepoint`/`parquet` stubs)    |
| `parsers.py`   | 1b    | Whitespace normalize + content-hash dedup                                 |
| `chunkers.py`  | 2     | `RecursiveChunker` (tiktoken-aware, 500/50 default)                       |
| `embedders.py` | 3     | Batched Azure OpenAI embeddings + on-disk content-hash cache              |
| `sinks.py`     | 4     | `InMemorySink` (dev) and `AzureAISearchSink` (push API)                   |
| `pipeline.py`  | —     | Orchestrator (`Pipeline` + `PipelineConfig`)                              |
| `cli.py`       | —     | `python -m ingestion.cli ...`                                             |

## Quick start

```powershell
# In-memory sink (no Azure setup needed beyond AOAI)
python -m ingestion.cli `
  --url https://lilianweng.github.io/posts/2024-11-28-reward-hacking/ `
  --tenant demo
```

## Pushing to Azure AI Search

1. Provision the index using the schema in the plan (Section "Step 2 — Design the index schema").
2. Set env vars:
   ```powershell
   $env:AZURE_SEARCH_ENDPOINT = "https://<svc>.search.windows.net"
   $env:AZURE_SEARCH_INDEX_NAME = "rag-chunks"
   ```
3. Grant your identity `Search Index Data Contributor` on the service.
4. Install: `pip install azure-search-documents azure-identity`.
5. Run:
   ```powershell
   python -m ingestion.cli --urls-file urls.txt --sink azure-search --tenant demo
   ```

## Extending

- **New source type** → add a loader to `LOADERS` in `loaders.py`.
- **Layout-aware chunking** → add a new chunker class implementing `.split(ParsedDoc) -> Iterable[Chunk]`.
- **Different vector store** → implement `Sink.upsert` (see `sinks.Sink` protocol).
- **Tenant isolation** → the CLI stamps `tenant_id` from `--tenant`; the `AzureAISearchSink` writes it as a filterable field. Build the read-side filter inside your retriever (see Multi-Tenant section of the plan).

## PDF Ingestion

PDFs are extracted with **PyMuPDF** (fast, local). If a PDF yields fewer than
`--pdf-min-chars` characters (default 200), the pipeline falls back to **Azure
Document Intelligence** (`prebuilt-layout`) to OCR scanned pages.

```powershell
# Local PDF
python -m ingestion.cli --file .\paper.pdf --tenant demo -v

# HTTP-hosted PDF (auto-detected via Content-Type)
python -m ingestion.cli --http https://arxiv.org/pdf/2310.06770 --tenant demo

# Azure Blob prefix (lists + downloads all blobs under the prefix)
python -m ingestion.cli --blob https://myacct.blob.core.windows.net/docs/pdfs/ --tenant demo

# Skip the DI fallback (PyMuPDF only)
python -m ingestion.cli --file .\paper.pdf --no-di-fallback
```

**Setup:**

- `pip install pymupdf httpx`
- For DI fallback: `pip install azure-ai-documentintelligence`, set
  `AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT`, and grant your identity
  **Cognitive Services User** on the DI resource.
- For `--blob`: `pip install azure-storage-blob` and grant **Storage Blob
  Data Reader** on the container/account.

## Not Yet Implemented (intentional)

- Near-duplicate dedup across runs (MinHash/SimHash).
- Change-detection / incremental ingest (use an Azure AI Search **indexer** instead for pull-mode).
- Delete propagation (soft-delete via `tombstone` flag or use indexer change tracking).
