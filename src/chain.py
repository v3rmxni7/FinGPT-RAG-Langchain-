# src/chain.py
"""RAG chain with conversation memory, streaming, and multi-LLM support."""
import logging
import sys
from pathlib import Path

from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    LLM_PROVIDER, HF_MODEL_ID, OLLAMA_MODEL, OPENAI_MODEL,
    LLM_TEMPERATURE, LLM_MAX_TOKENS,
)
from src.prompts import CONDENSE_QUESTION_PROMPT, RAG_ANSWER_PROMPT
from src.retriever import get_retriever

logger = logging.getLogger(__name__)


def get_llm(provider: str = LLM_PROVIDER):
    """Initialize LLM based on configured provider."""
    if provider == "huggingface":
        from langchain_community.llms import HuggingFaceHub
        return HuggingFaceHub(
            repo_id=HF_MODEL_ID,
            model_kwargs={
                "temperature": LLM_TEMPERATURE,
                "max_new_tokens": LLM_MAX_TOKENS,
            },
        )
    elif provider == "ollama":
        from langchain_community.llms import Ollama
        return Ollama(
            model=OLLAMA_MODEL,
            temperature=LLM_TEMPERATURE,
            num_predict=LLM_MAX_TOKENS,
        )
    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=OPENAI_MODEL,
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
            streaming=True,
        )
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")


def create_chain(retriever=None, memory=None):
    """
    Build a ConversationalRetrievalChain with:
    - Financial domain prompt
    - Conversation memory (last 5 turns)
    - Question condensing for follow-ups
    """
    if retriever is None:
        retriever = get_retriever()

    if memory is None:
        memory = ConversationBufferWindowMemory(
            k=5,
            memory_key="chat_history",
            return_messages=True,
            output_key="answer",
        )

    llm = get_llm()

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        condense_question_prompt=CONDENSE_QUESTION_PROMPT,
        combine_docs_chain_kwargs={"prompt": RAG_ANSWER_PROMPT},
        return_source_documents=True,
        verbose=False,
    )
    return chain
