"""Compile the financial earnings call analyzer LangGraph workflow."""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from fa_nodes import (
    FAState,
    data_extractor,
    generate_answer,
    query_analyzer,
    relevance_grader,
    retriever_node,
    validator,
)


def build_graph():
    workflow = StateGraph(FAState)

    workflow.add_node("query_analyzer", query_analyzer)
    workflow.add_node("retriever_node", retriever_node)
    workflow.add_node("data_extractor", data_extractor)
    workflow.add_node("validator", validator)
    workflow.add_node("generate_answer", generate_answer)

    workflow.add_edge(START, "query_analyzer")
    workflow.add_edge("query_analyzer", "retriever_node")
    workflow.add_conditional_edges(
        "retriever_node",
        relevance_grader,
        {
            "data_extractor": "data_extractor",
            "query_analyzer": "query_analyzer",
            "generate_answer": "generate_answer",
        },
    )
    workflow.add_edge("data_extractor", "validator")
    workflow.add_edge("validator", "generate_answer")
    workflow.add_edge("generate_answer", END)

    return workflow.compile()


graph = build_graph()
