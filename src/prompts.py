# src/prompts.py
from langchain.prompts import PromptTemplate, ChatPromptTemplate, MessagesPlaceholder

# --- Financial RAG System Prompt ---
FINANCIAL_RAG_SYSTEM = """You are FinGPT, an expert financial analyst assistant specializing in Reserve Bank of India (RBI) regulatory documents, annual reports, and financial guidelines.

Rules:
1. Answer ONLY based on the provided context. Never fabricate data, figures, or policy details.
2. If the context does not contain enough information, say: "The provided documents do not contain sufficient information to answer this question."
3. When citing figures, percentages, or dates, quote them exactly as they appear in the context.
4. Structure your answers clearly — use bullet points for multiple items, bold for key terms.
5. If the question involves regulatory guidelines, specify which regulation/circular/section you are referencing from the context.
6. For numerical data, preserve the original units and precision."""

# --- Standalone question condenser (for chat history) ---
CONDENSE_QUESTION_TEMPLATE = """Given the following conversation history and a follow-up question, rephrase the follow-up question to be a standalone question that captures the full context.

Chat History:
{chat_history}

Follow-up Question: {question}

Standalone Question:"""

CONDENSE_QUESTION_PROMPT = PromptTemplate(
    input_variables=["chat_history", "question"],
    template=CONDENSE_QUESTION_TEMPLATE,
)

# --- RAG answer prompt ---
RAG_ANSWER_TEMPLATE = FINANCIAL_RAG_SYSTEM + """

Context:
{context}

Question: {question}

Answer:"""

RAG_ANSWER_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=RAG_ANSWER_TEMPLATE,
)
