import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM

DB_PATH = "db"

# Load DB
@st.cache_resource
def load_db():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
    return db

db = load_db()

# UI
st.title("Basic Document Q&A Bot")

query = st.text_input("Ask a question:")

if st.button("Submit"):

    if not query:
        st.warning("Please enter a question")

    else:
        
        docs = db.max_marginal_relevance_search(query, k=5, fetch_k=10)

        if not docs:
            st.error("No relevant info found")

        else:
            
            context = ""
            for doc in docs:
                context += doc.page_content[:500] + "\n\n"

            
            prompt = f"""
You are a strict question-answering assistant.

RULES:
1. Answer ONLY from the provided context
2. Do NOT use external knowledge
3. If answer not found, say: "I could not find the answer in the provided documents."

Context:
{context}

Question:
{query}

Answer:
"""

           
            llm = OllamaLLM(model="llama3")
            response = llm.invoke(prompt)

            st.subheader("Answer")
            st.write(response)

            st.subheader("Sources")

            unique_sources = set()

            for doc in docs:
                source = doc.metadata.get("source", "Unknown")

                # Handle page safely
                page = doc.metadata.get("page")
                if page is None or page == 0:
                    page = 1

                unique_sources.add(f"{source} (page {page})")

            for i, s in enumerate(sorted(unique_sources), 1):
                st.write(f"Source {i}: {s}")