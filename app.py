# app.py
import streamlit as st
from langchain.chains import RetrievalQA
from langchain_community.llms import HuggingFaceHub
from src.retriever import get_retriever

# ---------------------------
# Streamlit page setup
# ---------------------------
st.set_page_config(page_title="RAG Chatbot", page_icon="🤖", layout="wide")
st.title("🔎 AI-Powered Document Q&A (RAG)")

# ---------------------------
# Load retriever
# ---------------------------
@st.cache_resource
def load_retriever():
    return get_retriever()

retriever = load_retriever()

# ---------------------------
# Load LLM from Hugging Face
# ---------------------------
@st.cache_resource
def load_llm():
    # ⚠️ You must set your Hugging Face API key in terminal before running:
    # export HUGGINGFACEHUB_API_TOKEN="your_api_key"
    return HuggingFaceHub(
        repo_id="mistralai/Mistral-7B-Instruct-v0.2",
        model_kwargs={"temperature": 0.3, "max_new_tokens": 512}
    )

llm = load_llm()

# ---------------------------
# Create the RAG chain
# ---------------------------
@st.cache_resource
def create_qa_chain():
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )

qa_chain = create_qa_chain()

# ---------------------------
# Streamlit UI
# ---------------------------
st.write("Ask any question about the ingested documents 👇")

user_query = st.text_input("Your question:", placeholder="e.g., What is the main conclusion of the report?")
if user_query:
    with st.spinner("Generating answer..."):
        result = qa_chain(user_query)
        answer = result["result"]
        sources = result["source_documents"]

    # Display answer
    st.markdown("### 🧠 Answer")
    st.write(answer)

    # Display retrieved context
    with st.expander("📄 View retrieved context"):
        for i, doc in enumerate(sources):
            st.markdown(f"**Chunk {i+1}:**")
            st.write(doc.page_content[:1000] + "...")
            st.markdown("---")

st.markdown("---")
st.caption("Built with LangChain ⚡ | FAISS | Hugging Face | Streamlit")
