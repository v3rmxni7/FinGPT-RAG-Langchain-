# src/rag_chain.py
from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama  # or OpenAI
from langchain.prompts import PromptTemplate
from retriever import get_retriever

def create_rag_chain():
    retriever = get_retriever()

    # Load your LLM
    llm = Ollama(model="llama3")  # Or use OpenAI(model="gpt-4o")

    template = """
    You are an assistant answering based on RBI documents.
    Use the context below to answer the question accurately.
    If not found, say "The answer is not in the provided documents."

    Context:
    {context}

    Question: {question}
    Answer:
    """
    prompt = PromptTemplate(template=template, input_variables=["context", "question"])

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt}
    )
    return qa_chain


if __name__ == "__main__":
    rag = create_rag_chain()
    query = "What are the RBI guidelines for NBFCs related to capital adequacy?"
    response = rag.run(query)
    print("💬 Answer:\n", response)
