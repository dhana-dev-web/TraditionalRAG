import streamlit as st
import tempfile
import re
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
# Change 1: Import from langchain_openai
from langchain_openai import ChatOpenAI 
from langchain_core.messages import HumanMessage

st.set_page_config(page_title="RAG with OpenAI 2025", layout="wide")
st.title("🧠 Traditional RAG + Hallucination Detection (OpenAI)")

# Securely handle your API Key
openai_api_key = st.sidebar.text_input("OpenAI API Key", type="password")

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file and st.session_state.vectorstore is None:
    with st.spinner("Indexing PDF..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name

        loader = PyPDFLoader(tmp_path)
        pages = loader.load()
        os.remove(tmp_path)

        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
        chunks = splitter.split_documents(pages)

        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        st.session_state.vectorstore = FAISS.from_documents(chunks, embeddings)
        st.success("PDF indexed successfully")

# Add a button to clear the index if you want to upload a NEW file
if st.sidebar.button("Clear Indexed PDF"):
    st.session_state.vectorstore = None
    st.rerun()

question = st.text_input("Ask a question")

if question and st.session_state.vectorstore:
    if not openai_api_key:
        st.error("Please enter an OpenAI API Key in the sidebar.")
    else:
        with st.spinner("Answering..."):
            docs_and_scores = st.session_state.vectorstore.similarity_search_with_score(question, k=3)
            docs, scores = zip(*docs_and_scores)
            context = "\n\n".join([doc.page_content for doc in docs])

            # Change 2: Use ChatOpenAI with your API key
            llm = ChatOpenAI(
                model="gpt-4o-mini", 
                temperature=0.7, 
                api_key=openai_api_key
            )

            answer_prompt = f"Answer using only this context:\n{context}\n\nQuestion: {question}"
            # Still use .invoke()
            answer = llm.invoke([HumanMessage(content=answer_prompt)]).content

            # --- Hallucination Detection ---
            risk_score = 0
            reasons = []

            if (sum(scores) / len(scores)) > 0.6:
                risk_score += 2
                reasons.append("Retrieved context weakly related.")

            # Change 3: Judge model also uses ChatOpenAI
            judge = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=openai_api_key)
            judge_prompt = f"Context: {context}\n\nAnswer: {answer}\n\nReply only SUPPORTED or NOT SUPPORTED."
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
