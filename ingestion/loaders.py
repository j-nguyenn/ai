"""Phase 1a — Loaders.

A loader turns a `Source` into one or more `RawDoc`s. Add new loaders by
registering them in `LOADERS`. Each loader is responsible for its own
authentication; this scaffold uses LangChain community loaders by default.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from pathlib import Path
from urllib.parse import urlparse

from langchain_community.document_loaders import WebBaseLoader

from .models import RawDoc, Source

log = logging.getLogger(__name__)

_PDF_SUFFIXES = {".pdf"}


def load_web(source: Source) -> Iterable[RawDoc]:
    for doc in WebBaseLoader(source.uri).load():
        yield RawDoc(
            source_uri=source.uri,
            content=doc.page_content,
            content_type="text/html",
            metadata={**doc.metadata, **source.metadata},
        )


def load_file(source: Source) -> Iterable[RawDoc]:
    path = Path(source.uri)
    if path.suffix.lower() in _PDF_SUFFIXES:
        yield RawDoc(
            source_uri=source.uri,
            content_bytes=path.read_bytes(),
            content_type="application/pdf",
            metadata=dict(source.metadata),
        )
        return
    yield RawDoc(
        source_uri=source.uri,
        content=path.read_text(encoding="utf-8"),
        content_type="text/plain",
        metadata=dict(source.metadata),
    )


def load_http(source: Source) -> Iterable[RawDoc]:
    """GET an HTTP(S) URL. Routes to PDF if Content-Type or extension says so."""
    import httpx  # lazy

    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        resp = client.get(source.uri)
        resp.raise_for_status()
        ctype = resp.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        path_suffix = Path(urlparse(source.uri).path).suffix.lower()
        is_pdf = ctype == "application/pdf" or path_suffix in _PDF_SUFFIXES
        if is_pdf:
            yield RawDoc(
                source_uri=source.uri,
                content_bytes=resp.content,
                content_type="application/pdf",
                metadata=dict(source.metadata),
            )
            return
        yield RawDoc(
            source_uri=source.uri,
            content=resp.text,
            content_type=ctype or "text/html",
            metadata=dict(source.metadata),
        )


def load_blob(source: Source) -> Iterable[RawDoc]:
    """List + download blobs under a prefix using DefaultAzureCredential.

    URI form: https://<account>.blob.core.windows.net/<container>/<prefix>
    """
    from azure.identity import DefaultAzureCredential  # lazy
    from azure.storage.blob import BlobServiceClient  # lazy

    parsed = urlparse(source.uri)
    if not parsed.netloc or "blob.core.windows.net" not in parsed.netloc:
        raise ValueError(
            f"--blob URI must be https://<acct>.blob.core.windows.net/<container>/<prefix>, got {source.uri!r}"
        )
    parts = parsed.path.lstrip("/").split("/", 1)
    if not parts or not parts[0]:
        raise ValueError(f"Blob URI missing container: {source.uri!r}")
    container = parts[0]
    prefix = parts[1] if len(parts) > 1 else ""

    account_url = f"{parsed.scheme}://{parsed.netloc}"
    svc = BlobServiceClient(account_url=account_url, credential=DefaultAzureCredential())
    container_client = svc.get_container_client(container)

    for blob in container_client.list_blobs(name_starts_with=prefix):
        blob_client = container_client.get_blob_client(blob.name)
        data = blob_client.download_blob().readall()
        ctype = (
            (blob.content_settings.content_type if blob.content_settings else None)
            or ("application/pdf" if blob.name.lower().endswith(".pdf") else "application/octet-stream")
        ).lower()
        blob_uri = f"{account_url}/{container}/{blob.name}"
        log.info("Loaded blob %s (%d bytes, %s)", blob.name, len(data), ctype)
        if ctype == "application/pdf" or blob.name.lower().endswith(".pdf"):
            yield RawDoc(
                source_uri=blob_uri,
                content_bytes=data,
                content_type="application/pdf",
                metadata=dict(source.metadata),
            )
        else:
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                log.warning("Skipping non-PDF, non-UTF8 blob: %s", blob.name)
                continue
            yield RawDoc(
                source_uri=blob_uri,
                content=text,
                content_type=ctype,
                metadata=dict(source.metadata),
            )


def load_sharepoint(source: Source) -> Iterable[RawDoc]:
    raise NotImplementedError("SharePoint loader not implemented yet.")


def load_parquet(source: Source) -> Iterable[RawDoc]:
    # See tools/fa_retriever.py for the metadata-filtered retriever pattern.
    raise NotImplementedError("Parquet loader not implemented yet.")


LOADERS: dict[str, Callable[[Source], Iterable[RawDoc]]] = {
    "web": load_web,
    "file": load_file,
    "http": load_http,
    "blob": load_blob,
    "sharepoint": load_sharepoint,
    "parquet": load_parquet,
}


def load(source: Source) -> Iterable[RawDoc]:
    try:
        loader = LOADERS[source.kind]
    except KeyError as e:
        raise ValueError(f"No loader registered for kind={source.kind!r}") from e
    yield from loader(source)
