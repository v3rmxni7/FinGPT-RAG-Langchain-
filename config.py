# config.py
import os
from pathlib import Path

# Project root
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data" / "raw"
VECTOR_DIR = ROOT_DIR / "data" / "vectorstore" / "faiss_index"

# Embedding model
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# LLM
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "huggingface")  # "huggingface" | "ollama" | "openai"
HF_MODEL_ID = os.getenv("HF_MODEL_ID", "mistralai/Mistral-7B-Instruct-v0.2")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# LLM parameters
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1024"))

# Chunking
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# Retrieval
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "6"))
RERANK_TOP_N = int(os.getenv("RERANK_TOP_N", "4"))

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
