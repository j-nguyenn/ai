"""Pydantic schemas for the financial earnings call analyzer."""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class FilingQuery(BaseModel):
    """Rewritten search query plus structured metadata filters."""

    search_query: str = Field(
        description=(
            "Keyword-rich search query expanding the user's question with "
            "domain synonyms (e.g. 'logistics', 'shipping delays', 'chip "
            "shortage', 'inventory' for supply chain)."
        )
    )
    ticker: Optional[str] = Field(
        default=None, description="Company ticker symbol, if specified."
    )
    cik: Optional[str] = Field(
        default=None, description="SEC CIK identifier, if specified."
    )
    year: Optional[int] = Field(
        default=None, description="Fiscal year mentioned in the question."
    )
    quarter: Optional[str] = Field(
        default=None,
        description="Fiscal quarter (e.g. 'Q1', 'Q2', 'Q3', 'Q4') if specified.",
    )
    form_type: Optional[str] = Field(
        default=None, description="SEC form type (e.g. '10-K', '10-Q', '8-K')."
    )


class GradeRelevance(BaseModel):
    """Binary relevance grade for retrieved filings."""

    binary_score: str = Field(
        description="'yes' if the chunks contain relevant numeric data or "
        "risk discussion; otherwise 'no'."
    )
    reason: str = Field(default="", description="Short justification.")


class ExtractedMetric(BaseModel):
    """Structured numeric data point pulled from a filing."""

    metric: str = Field(description="Name of the metric (e.g. 'Revenue').")
    value: Optional[float] = Field(
        default=None, description="Numeric value of the metric."
    )
    unit: Optional[str] = Field(
        default=None,
        description="Unit such as 'Million', 'Billion', 'percent', 'bps'.",
    )
    currency: Optional[str] = Field(
        default=None, description="ISO currency code if applicable, e.g. 'USD'."
    )
    period: Optional[str] = Field(
        default=None, description="Reporting period, e.g. 'Q3 FY24'."
    )
    speaker: Optional[str] = Field(
        default=None, description="Who stated this (CEO, CFO, analyst, etc.)."
    )
    source_snippet: Optional[str] = Field(
        default=None, description="Verbatim quote supporting the metric."
    )


class ExtractionResult(BaseModel):
    """Collection of metrics extracted from a set of retrieved chunks."""

    metrics: List[ExtractedMetric] = Field(default_factory=list)
    risks: List[str] = Field(
        default_factory=list,
        description="Plain-text risk factors mentioned in the chunks.",
    )


class ValidationIssue(BaseModel):
    """A single discrepancy detected across extracted metrics."""

    metric: str
    description: str = Field(
        description="Explanation of the discrepancy or inconsistency."
    )
    speakers: List[str] = Field(default_factory=list)


class ValidationReport(BaseModel):
    """Cross-reference validation result."""

    is_consistent: bool = Field(
        description="True when no material discrepancies were detected."
    )
    issues: List[ValidationIssue] = Field(default_factory=list)
