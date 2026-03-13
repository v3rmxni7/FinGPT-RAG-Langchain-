# src/ingest.py
"""Document ingestion pipeline: PDF → chunks → FAISS vector store."""
import logging
import sys
from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DATA_DIR, VECTOR_DIR, EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP

logger = logging.getLogger(__name__)


def load_pdfs(data_dir: Path = DATA_DIR) -> list:
    """Load all PDFs from the data directory with metadata."""
    docs = []
    pdf_files = sorted(data_dir.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {data_dir}")

    for pdf_path in pdf_files:
        logger.info("Loading %s", pdf_path.name)
        loader = PyMuPDFLoader(str(pdf_path))
        loaded = loader.load()

        # Enrich metadata
        for doc in loaded:
            doc.metadata["source_file"] = pdf_path.name
            doc.metadata["file_size_mb"] = round(pdf_path.stat().st_size / 1e6, 1)

        docs.extend(loaded)
        logger.info("  → %d pages loaded", len(loaded))

    return docs


def chunk_documents(docs: list, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> list:
    """Split documents into chunks optimized for financial text."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", ", ", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(docs)
    logger.info("Split %d pages → %d chunks (size=%d, overlap=%d)",
                len(docs), len(chunks), chunk_size, chunk_overlap)
    return chunks


def build_vectorstore(chunks: list, save_path: Path = VECTOR_DIR) -> FAISS:
    """Create FAISS index from document chunks."""
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 64},
    )

    logger.info("Building FAISS index with %d chunks...", len(chunks))
    vectorstore = FAISS.from_documents(chunks, embeddings)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(save_path))
    logger.info("Saved FAISS index to %s", save_path)
    return vectorstore


def ingest(data_dir: Path = DATA_DIR, vector_dir: Path = VECTOR_DIR) -> int:
    """Full ingestion pipeline. Returns number of chunks created."""
    docs = load_pdfs(data_dir)
    chunks = chunk_documents(docs)
    build_vectorstore(chunks, vector_dir)
    return len(chunks)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    count = ingest()
    print(f"\nDone — {count} chunks ingested into FAISS.")
