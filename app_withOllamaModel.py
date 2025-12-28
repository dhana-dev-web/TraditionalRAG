import streamlit as st
import tempfile
import re
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage

st.set_page_config(page_title="Offline RAG 2025", layout="wide")
st.title("🧠 Offline RAG + Hallucination Detection")

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file and st.session_state.vectorstore is None:
    with st.spinner("Indexing PDF..."):
        # Use LangChain's native loader for better metadata handling
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name

        loader = PyPDFLoader(tmp_path)
        pages = loader.load()
        os.remove(tmp_path) # Clean up

        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
        chunks = splitter.split_documents(pages)

        # 2025 Best Practice: Use langchain-huggingface partner package
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        
        st.session_state.vectorstore = FAISS.from_documents(chunks, embeddings)
    st.success("PDF indexed successfully")

question = st.text_input("Ask a question")

if question and st.session_state.vectorstore:
    with st.spinner("Answering..."):
        docs_and_scores = st.session_state.vectorstore.similarity_search_with_score(question, k=3)
        docs, scores = zip(*docs_and_scores)
        context = "\n\n".join([doc.page_content for doc in docs])

        # FIX: Ensure model exists locally with validate_model_on_init (new in 2025)
        llm = ChatOllama(model="llama3", temperature=0.7, validate_model_on_init=True)

        answer_prompt = f"Answer using only this context:\n{context}\n\nQuestion: {question}"
        
        # FIX: Use .invoke() instead of calling the object directly
        response = llm.invoke([HumanMessage(content=answer_prompt)])
        answer = response.content

        # --- Hallucination Detection ---
        risk_score = 0
        reasons = []

        if (sum(scores) / len(scores)) > 0.6:
            risk_score += 2
            reasons.append("Retrieved context weakly related.")

        judge = ChatOllama(model="llama3", temperature=0)
        judge_prompt = f"Context: {context}\n\nAnswer: {answer}\n\nReply only SUPPORTED or NOT SUPPORTED."
        
        # FIX: Use .invoke() for the judge model as well
        judge_response = judge.invoke([HumanMessage(content=judge_prompt)]).content

        if "NOT SUPPORTED" in judge_response.upper():
            risk_score += 3
            reasons.append("Answer not fully grounded in context.")

        numbers = re.findall(r"\d+", answer)
        for n in numbers:
            if n not in context:
                risk_score += 1
                reasons.append(f"Number '{n}' not found in context.")

        risk_level = "🔴 HIGH" if risk_score >= 4 else "🟠 MEDIUM" if risk_score >= 2 else "🟢 LOW"

    st.subheader("🤖 Answer")
    st.write(answer)
    st.subheader(f"🚨 Hallucination Risk: {risk_level}")
    for r in reasons:
        st.markdown(f"- {r}")
