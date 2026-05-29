import hashlib
import tempfile
from pathlib import Path

import streamlit as st
from ingestion import Pipeline, PipelineConfig, Source

st.set_page_config(page_title="RAG Query", layout="wide")


@st.cache_resource(show_spinner="Ingesting source...")
def build_pipeline_from_web(url: str):
    pipe = Pipeline(PipelineConfig())
    pipe.run([Source(kind="web", uri=url, metadata={"tenant_id": "demo"})])
    return pipe


@st.cache_resource(show_spinner="Ingesting upload...")
def build_pipeline_from_file(file_key: str, path: str, display_name: str):
    # file_key (content hash) drives cache invalidation; path is the temp file to read.
    pipe = Pipeline(PipelineConfig())
    pipe.run(
        [Source(kind="file", uri=path, metadata={"tenant_id": "demo", "display_name": display_name})]
    )
    return pipe


tab_url, tab_upload = st.tabs(["URL", "Upload document"])

with tab_url:
    url = st.text_input(
        "Source URL", "https://lilianweng.github.io/posts/2024-11-28-reward-hacking/"
    )
    use_url = st.button("Use URL", type="primary")

with tab_upload:
    uploaded = st.file_uploader("Upload a document", type=["pdf", "txt", "md"])

pipe = None
if uploaded is not None:
    data = uploaded.getvalue()
    file_key = hashlib.sha256(data).hexdigest()
    tmp_path = Path(tempfile.gettempdir()) / f"rag_{file_key}_{uploaded.name}"
    if not tmp_path.exists():
        tmp_path.write_bytes(data)
    pipe = build_pipeline_from_file(file_key, str(tmp_path), uploaded.name)
elif use_url or "pipe_url" in st.session_state:
    st.session_state["pipe_url"] = url
    pipe = build_pipeline_from_web(st.session_state["pipe_url"])

if pipe is None:
    st.info("Provide a URL or upload a document to begin.")
    st.stop()

retriever = pipe.sink.store.as_retriever(search_kwargs={"k": 4})

q = st.text_input("Question", "What is this document about?")
if q:
    for i, doc in enumerate(retriever.invoke(q), 1):
        st.markdown(f"**{i}. {doc.metadata.get('source_uri')}**")
        st.write(doc.page_content[:600])
        st.divider()