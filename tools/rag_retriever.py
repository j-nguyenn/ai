"""Retriever tool backed by an in-memory vector store of blog posts."""
from __future__ import annotations

from langchain.tools import tool
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common.config import embeddings

URLS = [
    "https://lilianweng.github.io/posts/2024-11-28-reward-hacking/",
    "https://lilianweng.github.io/posts/2024-07-07-hallucination/",
    "https://lilianweng.github.io/posts/2024-04-12-diffusion-video/",
]


def _build_retriever(urls: list[str]):
    docs = [WebBaseLoader(url).load() for url in urls]
    docs_list = [item for sublist in docs for item in sublist]

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=100, chunk_overlap=50
    )
    doc_splits = text_splitter.split_documents(docs_list)

    vectorstore = InMemoryVectorStore.from_documents(
        documents=doc_splits, embedding=embeddings
    )
    return vectorstore.as_retriever()

def _build_retriever_from_parquet(datapath: str):

    # TODO: implement
    return 

_retriever = _build_retriever(URLS)


@tool
def retriever_tool(query: str) -> str:
    """Search and return information about Lilian Weng blog posts."""
    docs = _retriever.invoke(query)
    return "\n\n".join(doc.page_content for doc in docs)

@tool
def retrieve_filings(datapath: str, query:str) -> str:
    """Retrieve filing from the datapath"""
    retriever = _build_retriever_from_parquet(datapath)
    docs = retriever.invoke(query)
    return "\n\n".join(doc.page_content for doc in docs)