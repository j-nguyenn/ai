"""Retriever for SEC EDGAR filings stored locally as parquet.

Builds an in-memory vector store from ``sec_edgar_sample.parquet`` (or the
HuggingFace dataset ``TeraflopAI/SEC-EDGAR`` as a fallback). Supports
metadata filtering by ticker, CIK, fiscal year, fiscal quarter, and form
type.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Iterable, Optional

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common.config import embeddings

DEFAULT_PARQUET = Path(__file__).resolve().parent.parent / "sec_edgar_sample.parquet"
VECTORSTORE_CACHE = (
    Path(__file__).resolve().parent.parent / ".cache" / "sec_edgar_vectorstore.json"
)

# Batch size for embedding calls — keep small to stay under 429s on low-TPM
# Azure OpenAI embedding deployments. Override with SEC_EDGAR_EMBED_BATCH.
EMBED_BATCH_SIZE = int(os.environ.get("SEC_EDGAR_EMBED_BATCH", "16"))
# Cap on how many chunks we ingest. Override with SEC_EDGAR_MAX_CHUNKS.
MAX_CHUNKS = int(os.environ.get("SEC_EDGAR_MAX_CHUNKS", "500"))

# Candidate column names in the SEC-EDGAR dataset; we pick whichever exist.
_TEXT_COLUMNS = ("text", "content", "body", "document")
_METADATA_COLUMNS = (
    "ticker",
    "cik",
    "company",
    "company_name",
    "filing_date",
    "filing_type",
    "form_type",
    "year",
    "fiscal_year",
    "quarter",
    "fiscal_quarter",
    "accession_number",
    "url",
    "id",
)


def _load_rows(parquet_path: Path) -> list[dict[str, Any]]:
    """Load parquet rows as dicts, falling back to streaming the HF dataset."""
    if parquet_path.exists():
        try:
            import pandas as pd  # type: ignore

            df = pd.read_parquet(parquet_path)
            return df.to_dict(orient="records")
        except ImportError:
            import pyarrow.parquet as pq  # type: ignore

            return pq.read_table(parquet_path).to_pylist()

    # Fallback: stream a small slice of the HF dataset on first use.
    from datasets import load_dataset  # type: ignore
    import itertools

    ds = load_dataset(
        "TeraflopAI/SEC-EDGAR", split="train", streaming=True
    )
    sample_size = int(os.environ.get("SEC_EDGAR_SAMPLE_SIZE", "100"))
    return [dict(r) for r in itertools.islice(ds, sample_size)]


def _pick_text_column(row: dict[str, Any]) -> Optional[str]:
    for col in _TEXT_COLUMNS:
        if col in row and isinstance(row[col], str) and row[col].strip():
            return col
    return None


def _row_to_document(row: dict[str, Any], text_col: str) -> Document:
    metadata = {
        col: row[col]
        for col in _METADATA_COLUMNS
        if col in row and row[col] is not None
    }
    return Document(page_content=row[text_col], metadata=metadata)


def _build_retriever_from_parquet(
    parquet_path: Path = DEFAULT_PARQUET,
) -> Any:
    rows = _load_rows(parquet_path)
    if not rows:
        raise RuntimeError(
            f"No rows loaded from {parquet_path}. Re-run the data pull."
        )
    text_col = _pick_text_column(rows[0])
    if text_col is None:
        raise RuntimeError(
            "Could not find a text column. Looked for: "
            f"{_TEXT_COLUMNS}. Got columns: {list(rows[0].keys())}"
        )

    docs = [_row_to_document(r, text_col) for r in rows if r.get(text_col)]

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=800, chunk_overlap=120
    )
    chunks = splitter.split_documents(docs)
    if len(chunks) > MAX_CHUNKS:
        print(
            f"[fa_retriever] capping chunks {len(chunks)} -> {MAX_CHUNKS} "
            f"(set SEC_EDGAR_MAX_CHUNKS to override)"
        )
        chunks = chunks[:MAX_CHUNKS]

    vectorstore = InMemoryVectorStore(embedding=embeddings)
    _add_documents_with_backoff(vectorstore, chunks)
    return vectorstore


def _add_documents_with_backoff(
    vectorstore: InMemoryVectorStore, chunks: list[Document]
) -> None:
    """Embed in small batches with exponential backoff on 429s."""
    total = len(chunks)
    for start in range(0, total, EMBED_BATCH_SIZE):
        batch = chunks[start : start + EMBED_BATCH_SIZE]
        delay = 2.0
        for attempt in range(6):
            try:
                vectorstore.add_documents(batch)
                break
            except Exception as exc:  # noqa: BLE001 - want to inspect message
                msg = str(exc).lower()
                if "429" in msg or "rate limit" in msg or "too many requests" in msg:
                    print(
                        f"[fa_retriever] 429 on batch {start}/{total}, "
                        f"sleeping {delay:.1f}s (attempt {attempt + 1})"
                    )
                    time.sleep(delay)
                    delay = min(delay * 2, 60.0)
                    continue
                raise
        else:
            raise RuntimeError(
                f"Repeated 429s embedding batch starting at {start}; "
                "reduce SEC_EDGAR_MAX_CHUNKS or raise the deployment quota."
            )


def _load_cached_vectorstore() -> Optional[Any]:
    if not VECTORSTORE_CACHE.exists():
        return None
    try:
        return InMemoryVectorStore.load(str(VECTORSTORE_CACHE), embeddings)
    except Exception as exc:  # noqa: BLE001
        print(f"[fa_retriever] cache load failed ({exc}); rebuilding.")
        return None


def _save_cache(vectorstore: InMemoryVectorStore) -> None:
    VECTORSTORE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    try:
        vectorstore.dump(str(VECTORSTORE_CACHE))
    except Exception as exc:  # noqa: BLE001
        print(f"[fa_retriever] cache save failed: {exc}")


_vectorstore: Any | None = None


def _get_vectorstore() -> Any:
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore
    cached = _load_cached_vectorstore()
    if cached is not None:
        print(f"[fa_retriever] loaded cached vector store from {VECTORSTORE_CACHE}")
        _vectorstore = cached
        return _vectorstore
    _vectorstore = _build_retriever_from_parquet()
    _save_cache(_vectorstore)
    return _vectorstore


def _matches_filters(meta: dict[str, Any], filters: dict[str, Any]) -> bool:
    for key, want in filters.items():
        if want is None:
            continue
        # Map our logical keys to possible underlying metadata keys.
        candidates: Iterable[str]
        if key == "ticker":
            candidates = ("ticker",)
        elif key == "cik":
            candidates = ("cik",)
        elif key == "year":
            candidates = ("year", "fiscal_year")
        elif key == "quarter":
            candidates = ("quarter", "fiscal_quarter")
        elif key == "form_type":
            candidates = ("form_type", "filing_type")
        else:
            candidates = (key,)

        got = next(
            (meta[c] for c in candidates if c in meta and meta[c] is not None),
            None,
        )
        if got is None:
            continue  # Filter is best-effort; skip when metadata missing.
        if str(got).lower() != str(want).lower():
            return False
    return True


def search_filings(
    query: str,
    *,
    ticker: Optional[str] = None,
    cik: Optional[str] = None,
    year: Optional[int] = None,
    quarter: Optional[str] = None,
    form_type: Optional[str] = None,
    k: int = 6,
) -> list[Document]:
    """Vector search SEC filings with optional metadata post-filtering."""
    vs = _get_vectorstore()
    # Over-fetch then post-filter to keep the in-memory store simple.
    raw = vs.similarity_search(query, k=max(k * 4, k))
    filters = {
        "ticker": ticker,
        "cik": cik,
        "year": year,
        "quarter": quarter,
        "form_type": form_type,
    }
    filtered = [d for d in raw if _matches_filters(d.metadata, filters)]
    return (filtered or raw)[:k]


def format_chunks(docs: list[Document]) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        parts.append(
            f"[{i}] metadata={d.metadata}\n{d.page_content}"
        )
    return "\n\n".join(parts)


@tool
def retrieve_filings(
    query: str,
    ticker: Optional[str] = None,
    year: Optional[int] = None,
    quarter: Optional[str] = None,
    form_type: Optional[str] = None,
) -> str:
    """Search SEC EDGAR filings for the given query and optional filters."""
    docs = search_filings(
        query,
        ticker=ticker,
        year=year,
        quarter=quarter,
        form_type=form_type,
    )
    return format_chunks(docs)
