import os
import sys
from mcp.server.fastmcp import FastMCP

# Define common path to the repo locally
PATH = os.path.dirname(os.path.abspath(__file__))
mcp = FastMCP("LangGraph-Docs-MCP-Server")

# Global placeholders
_retriever = None

def get_retriever():
    """Lazy-load the retriever only when needed."""
    global _retriever
    if _retriever is None:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        from langchain_community.vectorstores import SKLearnVectorStore
        
        print("Loading embeddings and retriever (first time use)...", file=sys.stderr)
        embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-large-en-v1.5")
        _retriever = SKLearnVectorStore(
            embedding=embeddings,
            persist_path=os.path.join(PATH, "sklearn_vectorstore.parquet"),
            serializer="parquet",
        ).as_retriever(search_kwargs={"k": 3})
    return _retriever

@mcp.tool()
def langgraph_query_tool(query: str):
    """Query the LangGraph documentation using a retriever."""
    # This will be slow only on the very first query
    retriever = get_retriever()
    relevant_docs = retriever.invoke(query)
    
    print(f"Retrieved {len(relevant_docs)} relevant documents", file=sys.stderr)
    formatted_context = "\n\n".join([
        f"==DOCUMENT {i+1}==\n{doc.page_content}" 
        for i, doc in enumerate(relevant_docs)
    ])
    return formatted_context


# The @mcp.resource() decorator is meant to map a URI pattern to a function that provides the resource content
@mcp.resource("docs://langgraph/full")
def get_all_langgraph_docs() -> str:
    """
    Get all the LangGraph documentation. Returns the contents of the file llms_full.txt,
    which contains a curated set of LangGraph documentation (~300k tokens). This is useful
    for a comprehensive response to questions about LangGraph.

    Args: None

    Returns:
        str: The contents of the LangGraph documentation
    """

    # Local path to the LangGraph documentation
    doc_path = os.path.join(PATH, "llms_full.txt")
    try:
        with open(doc_path, 'r') as file:
            return file.read()
    except Exception as e:
        return f"Error reading log file: {str(e)}"

if __name__ == "__main__":
    # Initialize and run the server
    mcp.run(transport='stdio')