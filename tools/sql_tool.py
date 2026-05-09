"""SQL database connection and toolkit for the SQL agent.

Downloads the Chinook sample SQLite database (if missing) and exposes the
LangChain ``SQLDatabaseToolkit`` tools.
"""
from __future__ import annotations

import pathlib

import requests
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase

from common.config import model

_CHINOOK_URL = "https://storage.googleapis.com/benchmarks-artifacts/chinook/Chinook.db"
_LOCAL_PATH = pathlib.Path("Chinook.db")


def _ensure_chinook_db() -> None:
    if _LOCAL_PATH.exists():
        return
    response = requests.get(_CHINOOK_URL)
    response.raise_for_status()
    _LOCAL_PATH.write_bytes(response.content)


_ensure_chinook_db()

db = SQLDatabase.from_uri(f"sqlite:///{_LOCAL_PATH}")

toolkit = SQLDatabaseToolkit(db=db, llm=model)
tools = toolkit.get_tools()

get_schema_tool = next(t for t in tools if t.name == "sql_db_schema")
run_query_tool = next(t for t in tools if t.name == "sql_db_query")
list_tables_tool = next(t for t in tools if t.name == "sql_db_list_tables")
