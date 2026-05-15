

"""Entry point: run the financial earnings call analyzer graph.

Usage
-----
Run the demo query::

    python fa.py

Launch the LangGraph dev UI::

    langgraph dev

Render the graph as a Mermaid diagram::

    from fa import show_graph
    show_graph()
"""
from __future__ import annotations

from pathlib import Path

from graphs.fa_graph import graph

DEFAULT_QUESTION = (
    "What were the major risks mentioned regarding supply chain issues "
    "in recent 10-Q filings?"
)


def show_graph() -> None:
    """Render the compiled graph as a Mermaid diagram in IPython, else PNG."""
    png_bytes = graph.get_graph().draw_mermaid_png()
    try:
        from IPython.display import Image, display  # type: ignore

        display(Image(png_bytes))
    except ImportError:
        out = Path("fa_graph.png")
        out.write_bytes(png_bytes)
        print(f"IPython not available; wrote diagram to {out.resolve()}")


def print_mermaid() -> None:
    print(graph.get_graph().draw_mermaid())


def run(question: str = DEFAULT_QUESTION) -> None:
    for chunk in graph.stream(
        {"messages": [{"role": "user", "content": question}]}
    ):
        for node, update in chunk.items():
            print(f"--- Update from node: {node} ---")
            if "messages" in update and update["messages"]:
                update["messages"][-1].pretty_print()
            else:
                for k, v in update.items():
                    print(f"{k}: {v}")
            print()


if __name__ == "__main__":
    run() 
