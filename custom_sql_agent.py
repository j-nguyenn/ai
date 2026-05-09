"""Entry point: run the custom SQL agent graph."""
from __future__ import annotations

from graphs.sql_graph import agent

DEFAULT_QUESTION = "Which genre on average has the longest tracks?"


def run(question: str = DEFAULT_QUESTION) -> None:
    for step in agent.stream(
        {"messages": [{"role": "user", "content": question}]},
        stream_mode="values",
    ):
        step["messages"][-1].pretty_print()


if __name__ == "__main__":
    run()
