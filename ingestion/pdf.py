"""PDF text extraction with PyMuPDF default + Azure Document Intelligence fallback.

PyMuPDF handles text-based PDFs cheaply. When it returns suspiciously little
text (likely a scanned/image PDF), we fall back to Azure Document Intelligence
Layout, which runs OCR + layout analysis.
"""
from __future__ import annotations

import logging
import os
from functools import lru_cache

log = logging.getLogger(__name__)


def extract_with_pymupdf(data: bytes) -> str:
    import fitz  # lazy import; PyMuPDF

    parts: list[str] = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            parts.append(page.get_text("text"))
    return "\n".join(parts)


@lru_cache(maxsize=1)
def _di_client():
    from azure.ai.documentintelligence import DocumentIntelligenceClient
    from azure.identity import DefaultAzureCredential

    endpoint = os.environ.get("AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT")
    if not endpoint:
        raise RuntimeError(
            "AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT not set; cannot use Azure DI fallback."
        )
    return DocumentIntelligenceClient(endpoint=endpoint, credential=DefaultAzureCredential())


def extract_with_azure_di(data: bytes) -> str:
    from azure.ai.documentintelligence.models import AnalyzeDocumentRequest

    client = _di_client()
    poller = client.begin_analyze_document(
        "prebuilt-layout",
        AnalyzeDocumentRequest(bytes_source=data),
    )
    result = poller.result()
    return result.content or ""


def parse_pdf(
    data: bytes,
    *,
    fallback_min_chars: int = 200,
    allow_di_fallback: bool = True,
) -> str:
    """Extract text from a PDF. Tries PyMuPDF first; falls back to Azure DI on low yield."""
    try:
        text = extract_with_pymupdf(data)
    except Exception as e:
        log.warning("PyMuPDF extraction failed (%s); attempting Azure DI fallback.", e)
        text = ""

    if len(text) >= fallback_min_chars or not allow_di_fallback:
        log.info("pymupdf extracted %d chars", len(text))
        return text

    log.info(
        "pymupdf returned %d chars (< %d), falling back to Azure Document Intelligence",
        len(text),
        fallback_min_chars,
    )
    try:
        di_text = extract_with_azure_di(data)
    except Exception as e:
        log.warning("Azure DI fallback failed: %s", e)
        return text
    log.info("azure-di extracted %d chars", len(di_text))
    return di_text if len(di_text) > len(text) else text
