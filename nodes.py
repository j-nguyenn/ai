"""Graph node functions for the agentic RAG workflow."""
from __future__ import annotations

from typing import Literal

from langchain_core.messages import HumanMessage
from langgraph.graph import MessagesState

from common.config import model
from models.document import GradeDocuments
from prompts.rag_prompts import GENERATE_PROMPT, GRADE_PROMPT, REWRITE_PROMPT
from tools import retriever_tool


def _latest_user_question(state: MessagesState) -> str:
    """Return the content of the most recent HumanMessage in the thread."""
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            return message.content
        # Fallback for dict-style messages
        if isinstance(message, dict) and message.get("role") == "user":
            return message.get("content", "")
    return state["messages"][0].content


def generate_query_or_respond(state: MessagesState):
    """Decide whether to call the retriever tool or respond directly."""
    response = model.bind_tools([retriever_tool]).invoke(state["messages"])
    return {"messages": [response]}


def grade_documents(
    state: MessagesState,
) -> Literal["generate_answer", "rewrite_question"]:
    """Determine whether the retrieved documents are relevant to the question."""
    question = _latest_user_question(state)
    context = state["messages"][-1].content

    prompt = GRADE_PROMPT.format(question=question, context=context)
    response = model.with_structured_output(GradeDocuments).invoke(
        [{"role": "user", "content": prompt}]
    )
    return "generate_answer" if response.binary_score == "yes" else "rewrite_question"


def rewrite_question(state: MessagesState):
    """Rewrite the most recent user question to improve retrieval."""
    question = _latest_user_question(state)
    prompt = REWRITE_PROMPT.format(question=question)
    response = model.invoke([{"role": "user", "content": prompt}])
    return {"messages": [HumanMessage(content=response.content)]}


def generate_answer(state: MessagesState):
    """Generate the final answer from retrieved context."""
    question = _latest_user_question(state)
    context = state["messages"][-1].content
    prompt = GENERATE_PROMPT.format(question=question, context=context)
    response = model.invoke([{"role": "user", "content": prompt}])
    return {"messages": [response]}
