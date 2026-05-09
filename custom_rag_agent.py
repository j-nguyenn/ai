"""Entry point: run the agentic RAG graph and visualize it.

Usage
-----
Run the demo query::

    python custom_rag.py

Launch the LangGraph dev UI (browser-based devui)::

    langgraph dev

Render the graph as a Mermaid diagram in a Jupyter / IPython notebook::

    from custom_rag import show_graph
    show_graph()
"""
from __future__ import annotations

from pathlib import Path

from graphs.rag_graph import graph

DEFAULT_QUESTION = "What does Lilian Weng say about types of reward hacking?"


def show_graph():
    """Render the compiled graph as a Mermaid diagram inside IPython/Jupyter.

    Falls back to writing ``graph.png`` to disk when not running in IPython.
    """
    png_bytes = graph.get_graph().draw_mermaid_png()
    try:
        from IPython.display import Image, display  # type: ignore

        display(Image(png_bytes))
    except ImportError:
        out = Path("graph.png")
        out.write_bytes(png_bytes)
        print(f"IPython not available; wrote diagram to {out.resolve()}")


def print_mermaid():
    """Print the raw Mermaid source for the graph."""
    print(graph.get_graph().draw_mermaid())


def run(question: str = DEFAULT_QUESTION) -> None:
    for chunk in graph.stream({"messages": [{"role": "user", "content": question}]}):
        for node, update in chunk.items():
            print("Update from node", node)
            update["messages"][-1].pretty_print()
            print("\n")


if __name__ == "__main__":
    # print_mermaid()
    # print()
    run()
