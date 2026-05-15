"""Graph nodes for the financial earnings call analyzer.

Mirrors ``nodes.py`` (the agentic RAG workflow) but adds domain-specific
stages:

- ``query_analyzer``: rewrites the user question with domain synonyms and
  pulls structured filters (ticker, year, quarter, form type).
- ``retriever_node``: fetches chunks from ``sec_edgar_sample.parquet`` via
  the parquet-backed vector store, applying the metadata filters.
- ``relevance_grader``: quality control. If the chunks contain numeric
  data / risk factors -> ``data_extractor``. Otherwise loop back to
  ``query_analyzer`` (bounded by ``MAX_RETRIEVAL_ATTEMPTS``).
- ``data_extractor``: forces the LLM to emit ``ExtractionResult`` JSON.
- ``validator``: cross-references extracted metrics for discrepancies
  (e.g. CEO vs CFO numbers).
- ``generate_answer``: composes the final investor-facing answer.
"""
from __future__ import annotations

from typing import Annotated, Any, List, Literal, Optional, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.graph.message import add_messages

from common.config import model
from models.financial import (
    ExtractionResult,
    FilingQuery,
    GradeRelevance,
    ValidationReport,
)
from prompts.fa_prompts import (
    EXTRACT_PROMPT,
    GENERATE_PROMPT,
    GRADE_PROMPT,
    QUERY_ANALYZER_PROMPT,
    VALIDATE_PROMPT,
)
from tools.fa_retriever import format_chunks, search_filings


class FAState(TypedDict, total=False):
    """State carried through the financial analyzer graph.

    Structured outputs are stored as plain ``dict`` (not Pydantic model
    instances) so LangGraph's checkpointer / dev UI can serialize them
    cleanly.
    """

    messages: Annotated[List[AnyMessage], add_messages]
    question: str
    query: Optional[dict]
    retrieved_context: str
    retrieval_attempts: int
    extraction: Optional[dict]
    validation: Optional[dict]


MAX_RETRIEVAL_ATTEMPTS = 3


def _latest_user_question(state: FAState) -> str:
    if state.get("question"):
        return state["question"]
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return message.content
        if isinstance(message, dict) and message.get("role") == "user":
            return message.get("content", "")
    msgs = state.get("messages", [])
    return msgs[0].content if msgs else ""


def query_analyzer(state: FAState) -> dict[str, Any]:
    """Rewrite the user question into a search query + metadata filters."""
    question = _latest_user_question(state)
    prompt = QUERY_ANALYZER_PROMPT.format(question=question)
    query: FilingQuery = model.with_structured_output(FilingQuery).invoke(
        [{"role": "user", "content": prompt}]
    )
    return {"question": question, "query": query.model_dump()}


def retriever_node(state: FAState) -> dict[str, Any]:
    """Fetch chunks from the parquet-backed vector store."""
    query = state.get("query")
    if not query:
        question = _latest_user_question(state)
        docs = search_filings(question)
    else:
        docs = search_filings(
            query.get("search_query") or _latest_user_question(state),
            ticker=query.get("ticker"),
            cik=query.get("cik"),
            year=query.get("year"),
            quarter=query.get("quarter"),
            form_type=query.get("form_type"),
        )

    attempts = state.get("retrieval_attempts", 0) + 1
    return {
        "retrieved_context": format_chunks(docs),
        "retrieval_attempts": attempts,
    }


def relevance_grader(
    state: FAState,
) -> Literal["data_extractor", "query_analyzer", "generate_answer"]:
    """Quality control: do the chunks actually answer the question?"""
    question = _latest_user_question(state)
    context = state.get("retrieved_context", "")

    if not context.strip():
        if state.get("retrieval_attempts", 0) >= MAX_RETRIEVAL_ATTEMPTS:
            return "generate_answer"
        return "query_analyzer"

    prompt = GRADE_PROMPT.format(question=question, context=context)
    grade = model.with_structured_output(GradeRelevance).invoke(
        [{"role": "user", "content": prompt}]
    )
    if grade.binary_score.lower().startswith("y"):
        return "data_extractor"
    if state.get("retrieval_attempts", 0) >= MAX_RETRIEVAL_ATTEMPTS:
        return "generate_answer"
    return "query_analyzer"


def data_extractor(state: FAState) -> dict[str, Any]:
    """Force the LLM to emit structured ExtractionResult JSON."""
    question = _latest_user_question(state)
    context = state.get("retrieved_context", "")
    prompt = EXTRACT_PROMPT.format(question=question, context=context)
    extraction: ExtractionResult = model.with_structured_output(
        ExtractionResult
    ).invoke([{"role": "user", "content": prompt}])
    return {"extraction": extraction.model_dump()}


def validator(state: FAState) -> dict[str, Any]:
    """Cross-reference extracted metrics for discrepancies."""
    import json

    extraction = state.get("extraction") or {}
    metrics_json = json.dumps(extraction, indent=2, default=str)
    prompt = VALIDATE_PROMPT.format(metrics_json=metrics_json)
    validation: ValidationReport = model.with_structured_output(
        ValidationReport
    ).invoke([{"role": "user", "content": prompt}])
    return {"validation": validation.model_dump()}


def generate_answer(state: FAState) -> dict[str, Any]:
    """Compose the final investor-friendly answer."""
    import json

    question = _latest_user_question(state)
    context = state.get("retrieved_context", "")
    extraction = state.get("extraction") or {}
    validation = state.get("validation") or {}
    extraction_json = json.dumps(extraction, indent=2, default=str)
    validation_json = json.dumps(validation, indent=2, default=str)
    prompt = GENERATE_PROMPT.format(
        question=question,
        extraction_json=extraction_json,
        validation_json=validation_json,
        context=context,
    )
    response = model.invoke([{"role": "user", "content": prompt}])
    if not isinstance(response, AIMessage):
        response = AIMessage(content=getattr(response, "content", str(response)))
    return {"messages": [response]}