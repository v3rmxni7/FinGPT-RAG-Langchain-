# app.py
"""FinGPT — Production-grade RAG chatbot for financial document analysis."""
import logging
import sys
import tempfile
from pathlib import Path

import streamlit as st
from langchain.memory import ConversationBufferWindowMemory

from config import RETRIEVAL_K, VECTOR_DIR, DATA_DIR
from src.retriever import get_retriever, load_vectorstore
from src.chain import create_chain

# --- Logging ---
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# --- Page Config ---
st.set_page_config(
    page_title="FinGPT — Financial Document Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================================
# Sidebar — Settings & Document Upload
# =====================================================================
with st.sidebar:
    st.header("FinGPT Settings")

    # Retrieval settings
    st.subheader("Retrieval")
    use_hybrid = st.toggle("Hybrid Search (FAISS + BM25)", value=True,
                           help="Combines semantic and keyword search for better recall")
    top_k = st.slider("Documents to retrieve", 2, 12, RETRIEVAL_K)

    st.divider()

    # Document upload
    st.subheader("Upload Documents")
    uploaded_files = st.file_uploader(
        "Add PDF documents to the knowledge base",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if uploaded_files and st.button("Ingest Uploaded Documents", type="primary"):
        with st.spinner("Processing documents..."):
            from src.ingest import load_pdfs, chunk_documents, build_vectorstore
            from langchain_huggingface import HuggingFaceEmbeddings
            from langchain_community.vectorstores import FAISS as FAISSStore
            from config import EMBEDDING_MODEL

            # Save uploaded files to temp dir
            tmp_dir = Path(tempfile.mkdtemp())
            for f in uploaded_files:
                (tmp_dir / f.name).write_bytes(f.read())

            try:
                docs = load_pdfs(tmp_dir)
                chunks = chunk_documents(docs)
                embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
                new_store = FAISSStore.from_documents(chunks, embeddings)

                # Merge with existing index if it exists
                if (VECTOR_DIR / "index.faiss").exists():
                    existing = load_vectorstore(VECTOR_DIR)
                    existing.merge_from(new_store)
                    existing.save_local(str(VECTOR_DIR))
                else:
                    new_store.save_local(str(VECTOR_DIR))

                # Clear cached retriever so it reloads
                st.cache_resource.clear()
                st.success(f"Ingested {len(chunks)} chunks from {len(uploaded_files)} files.")
            except Exception as e:
                st.error(f"Ingestion failed: {e}")
                logger.exception("Ingestion error")

    st.divider()

    # Info
    st.subheader("About")
    st.caption(
        "**FinGPT** is an AI-powered assistant for analyzing RBI financial "
        "documents using Retrieval-Augmented Generation (RAG).\n\n"
        "Built with LangChain | FAISS | HuggingFace | Streamlit"
    )

    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.session_state.memory = ConversationBufferWindowMemory(
            k=5, memory_key="chat_history", return_messages=True, output_key="answer"
        )
        st.rerun()

# =====================================================================
# Initialize session state
# =====================================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferWindowMemory(
        k=5, memory_key="chat_history", return_messages=True, output_key="answer"
    )


# =====================================================================
# Load resources (cached)
# =====================================================================
@st.cache_resource
def load_retriever(hybrid: bool, k: int):
    """Load retriever with caching."""
    try:
        return get_retriever(hybrid=hybrid, k=k)
    except Exception as e:
        logger.error("Failed to load retriever: %s", e)
        return None



# =====================================================================
# Main UI
# =====================================================================
st.title("📊 FinGPT — Financial Document Intelligence")
st.markdown("Ask questions about RBI annual reports, regulations, and financial guidelines.")

# Check if vector store exists
if not (VECTOR_DIR / "index.faiss").exists():
    st.warning(
        "No vector store found. Please upload PDF documents using the sidebar, "
        "or run `python -m src.ingest` to ingest documents from `data/raw/`."
    )
    st.stop()

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📄 Sources"):
                for i, src in enumerate(msg["sources"], 1):
                    st.markdown(f"**[{i}]** {src['file']} — p.{src['page']}")
                    st.caption(src["text"][:500])
                    st.divider()

# Chat input
if user_input := st.chat_input("Ask about RBI documents..."):
    # Display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Analyzing documents..."):
            try:
                chain = create_chain(
                    retriever=load_retriever(use_hybrid, top_k),
                    memory=st.session_state.memory,
                )

                result = chain.invoke({"question": user_input})
                answer = result.get("answer", "No answer generated.")
                source_docs = result.get("source_documents", [])

                st.markdown(answer)

                # Parse sources
                sources = []
                if source_docs:
                    with st.expander("📄 Sources"):
                        for i, doc in enumerate(source_docs, 1):
                            meta = doc.metadata
                            file_name = meta.get("source_file", meta.get("source", "Unknown"))
                            page = meta.get("page", "N/A")
                            st.markdown(f"**[{i}]** {file_name} — p.{page}")
                            st.caption(doc.page_content[:500])
                            st.divider()
                            sources.append({
                                "file": file_name,
                                "page": page,
                                "text": doc.page_content[:500],
                            })

                # Save to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })

            except Exception as e:
                error_msg = f"Error: {e}"
                st.error(error_msg)
                logger.exception("Chain execution error")
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg,
                })
