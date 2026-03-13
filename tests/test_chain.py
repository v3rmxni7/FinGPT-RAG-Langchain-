# tests/test_chain.py
"""Smoke tests for the RAG pipeline components."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import VECTOR_DIR, DATA_DIR, EMBEDDING_MODEL


def test_config_paths_are_absolute():
    assert VECTOR_DIR.is_absolute()
    assert DATA_DIR.is_absolute()


def test_data_dir_has_pdfs():
    pdfs = list(DATA_DIR.glob("*.pdf"))
    assert len(pdfs) > 0, f"No PDFs found in {DATA_DIR}"


def test_vectorstore_exists():
    assert (VECTOR_DIR / "index.faiss").exists(), "FAISS index not found — run: python -m src.ingest"
    assert (VECTOR_DIR / "index.pkl").exists(), "FAISS pickle not found"


def test_embedding_model_name():
    assert "sentence-transformers" in EMBEDDING_MODEL


@pytest.mark.slow
def test_retriever_returns_docs():
    from src.retriever import get_retriever
    retriever = get_retriever(hybrid=False, k=2)
    docs = retriever.invoke("What is the capital adequacy ratio?")
    assert len(docs) > 0
    assert hasattr(docs[0], "page_content")


@pytest.mark.slow
def test_ingest_pipeline():
    from src.ingest import load_pdfs, chunk_documents
    docs = load_pdfs()
    assert len(docs) > 0
    chunks = chunk_documents(docs)
    assert len(chunks) > len(docs)  # Chunking should create more pieces
    assert all(len(c.page_content) <= 1400 for c in chunks)  # Within bounds
