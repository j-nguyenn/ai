"""Phase 1b — Parsing & normalization.

Strip boilerplate, collapse whitespace, attach provenance metadata.
Dedup across the run via content hash. PDFs are routed through
`ingestion.pdf.parse_pdf` (PyMuPDF + optional Azure Document Intelligence).
"""
from __future__ import annotations

import re
from collections.abc import Iterable

from .models import ParsedDoc, RawDoc
from .pdf import parse_pdf

_WS = re.compile(r"\s+")


def _normalize(text: str) -> str:
    return _WS.sub(" ", text).strip()


def parse(
    raw: RawDoc,
    *,
    pdf_fallback_min_chars: int = 200,
    pdf_allow_di_fallback: bool = True,
) -> ParsedDoc | None:
    if raw.content_type == "application/pdf":
        if not raw.content_bytes:
            return None
        text = _normalize(
            parse_pdf(
                raw.content_bytes,
                fallback_min_chars=pdf_fallback_min_chars,
                allow_di_fallback=pdf_allow_di_fallback,
            )
        )
    else:
        text = _normalize(raw.content)
    if not text:
        return None
    return ParsedDoc(
        source_uri=raw.source_uri,
        text=text,
        title=raw.metadata.get("title"),
        metadata=dict(raw.metadata),
    )


def parse_stream(
    raws: Iterable[RawDoc],
    *,
    pdf_fallback_min_chars: int = 200,
    pdf_allow_di_fallback: bool = True,
) -> Iterable[ParsedDoc]:
    """Parse + in-run dedup by content hash."""
    seen: set[str] = set()
    for raw in raws:
        parsed = parse(
            raw,
            pdf_fallback_min_chars=pdf_fallback_min_chars,
            pdf_allow_di_fallback=pdf_allow_di_fallback,
        )
        if parsed is None:
            continue
        if parsed.content_hash in seen:
            continue
        seen.add(parsed.content_hash)
        yield parsed
