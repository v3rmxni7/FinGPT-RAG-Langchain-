# src/retriever.py
"""Retriever with hybrid search and optional reranking."""
import logging
import sys
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import VECTOR_DIR, EMBEDDING_MODEL, RETRIEVAL_K

logger = logging.getLogger(__name__)


def _load_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_vectorstore(vector_dir: Path = VECTOR_DIR) -> FAISS:
    """Load the persisted FAISS vector store."""
    embeddings = _load_embeddings()
    return FAISS.load_local(
        str(vector_dir), embeddings, allow_dangerous_deserialization=True
    )


def get_retriever(vector_dir: Path = VECTOR_DIR, k: int = RETRIEVAL_K, hybrid: bool = True):
    """
    Build the retriever.

    If hybrid=True, combines FAISS (semantic) + BM25 (keyword) via EnsembleRetriever.
    This dramatically improves recall on financial queries with specific terms
    (e.g., "NBFC capital adequacy ratio 2021").
    """
    vectorstore = load_vectorstore(vector_dir)
    faiss_retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    if not hybrid:
        logger.info("Using FAISS-only retriever (k=%d)", k)
        return faiss_retriever

    # Build BM25 retriever from the same documents
    try:
        all_docs = list(vectorstore.docstore._dict.values())
        bm25_retriever = BM25Retriever.from_documents(all_docs, k=k)

        ensemble = EnsembleRetriever(
            retrievers=[faiss_retriever, bm25_retriever],
            weights=[0.6, 0.4],  # Favor semantic for financial documents
        )
        logger.info("Using hybrid retriever: FAISS(0.6) + BM25(0.4), k=%d", k)
        return ensemble
    except Exception as e:
        logger.warning("BM25 init failed (%s), falling back to FAISS-only", e)
        return faiss_retriever
