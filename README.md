# FinGPT — Financial Document Intelligence (RAG)

AI-powered chatbot for analyzing RBI annual reports and financial regulatory documents using Retrieval-Augmented Generation.

## Architecture

```
PDF Documents → Chunking (1200 chars) → Embeddings (MiniLM-L6-v2) → FAISS Index
                                                                          ↓
User Query → Hybrid Retrieval (FAISS + BM25) → Financial Prompt + Context → LLM → Answer + Sources
                        ↑
              Conversation Memory (5 turns)
```

## Features

- **Hybrid Retrieval** — FAISS semantic search + BM25 keyword matching for better recall on financial terms
- **Financial Domain Prompts** — Tuned for RBI regulatory documents, prevents hallucination of figures
- **Conversation Memory** — Follow-up questions with 5-turn context window
- **Document Upload** — Add new PDFs via the UI, merges into existing knowledge base
- **Source Citations** — Every answer shows source file, page number, and context excerpt
- **Multi-LLM Support** — HuggingFace Hub, Ollama (local), or OpenAI
- **Docker Ready** — Single-command production deployment

## Setup Guide

### Prerequisites

- Python 3.10+
- 4GB+ RAM (for embeddings model)
- One of: HuggingFace API token, Ollama installed locally, or OpenAI API key

### Step 1: Clone and Install

```bash
git clone https://github.com/<your-org>/FinGPT-RAG-Langchain-.git
cd FinGPT-RAG-Langchain-

# Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Configure Environment

```bash
cp .env.example .env
```

Edit `.env` with your preferred LLM provider:

**Option A — HuggingFace Hub (default, free tier available):**
```env
LLM_PROVIDER=huggingface
HUGGINGFACEHUB_API_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxx
```

**Option B — Ollama (fully local, no API key needed):**
```bash
# Install Ollama first: https://ollama.com/download
ollama pull llama3
```
```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3
```

**Option C — OpenAI (best quality, paid):**
```env
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxx
OPENAI_MODEL=gpt-4o-mini
```

### Step 3: Ingest Documents

Place your PDF documents in `data/raw/`, then run:

```bash
python -m src.ingest
```

This creates the FAISS vector index in `data/vectorstore/faiss_index/`. Pre-built index is included for the 5 RBI reports in `data/raw/`.

### Step 4: Run the App

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Deployment Guide

### Docker (Recommended for Production)

```bash
# Build and run
docker compose up --build -d

# View logs
docker compose logs -f

# Stop
docker compose down
```

The app will be available at http://localhost:8501.

### Cloud Deployment

**Streamlit Community Cloud (Free):**
1. Push repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo, set `app.py` as main file
4. Add secrets in the Streamlit dashboard (Settings → Secrets):
   ```toml
   HUGGINGFACEHUB_API_TOKEN = "hf_xxx"
   LLM_PROVIDER = "huggingface"
   ```

**AWS EC2 / GCP / Azure VM:**
```bash
# On the VM:
git clone <repo-url> && cd FinGPT-RAG-Langchain-
cp .env.example .env && nano .env  # Configure
docker compose up -d

# (Optional) Set up nginx reverse proxy for HTTPS
```

**Railway / Render / Fly.io:**
- Set environment variables in the platform dashboard
- Use `streamlit run app.py --server.port $PORT --server.address 0.0.0.0` as start command

## Project Structure

```
├── app.py              # Streamlit chat UI with sidebar settings
├── config.py           # Centralized config from environment variables
├── src/
│   ├── __init__.py
│   ├── ingest.py       # PDF → chunks → FAISS pipeline
│   ├── retriever.py    # Hybrid retriever (FAISS + BM25 ensemble)
│   ├── chain.py        # Conversational RAG chain with memory
│   └── prompts.py      # Financial domain prompt templates
├── tests/
│   ├── __init__.py
│   └── test_chain.py   # Smoke + integration tests
├── data/
│   ├── raw/            # Source PDF documents
│   └── vectorstore/    # FAISS index (auto-generated)
├── .env.example        # Environment variable template
├── requirements.txt    # Python dependencies
├── Dockerfile
└── docker-compose.yml
```

## Configuration Reference

All settings via environment variables (see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `huggingface` | LLM backend: `huggingface`, `ollama`, `openai` |
| `HF_MODEL_ID` | `mistralai/Mistral-7B-Instruct-v0.2` | HuggingFace model repo |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model name |
| `OLLAMA_MODEL` | `llama3` | Ollama model name |
| `CHUNK_SIZE` | `1200` | Document chunk size in characters |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `RETRIEVAL_K` | `6` | Number of documents to retrieve |
| `LLM_TEMPERATURE` | `0.2` | LLM sampling temperature |
| `LLM_MAX_TOKENS` | `1024` | Max tokens in LLM response |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |

## Testing

```bash
# Fast tests (no model loading)
pytest tests/ -m "not slow"

# Full integration tests (loads models, requires FAISS index)
pytest tests/ -v
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `No vector store found` | Run `python -m src.ingest` or upload PDFs via sidebar |
| `HUGGINGFACEHUB_API_TOKEN not set` | Set in `.env` or `export HUGGINGFACEHUB_API_TOKEN=hf_xxx` |
| Out of memory | Reduce `RETRIEVAL_K` or use `all-MiniLM-L6-v2` (384-dim, lightweight) |
| Slow first query | Normal — embedding model loads on first request, cached after |
| BM25 fallback warning | `rank-bm25` not installed; run `pip install rank-bm25` |
