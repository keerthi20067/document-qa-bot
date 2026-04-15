import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

from dotenv import load_dotenv
load_dotenv()

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM

DB_PATH = "db"


def load_db():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
    return db


def ask_question(query):
    db = load_db()

    
    docs = db.max_marginal_relevance_search(query, k=5, fetch_k=10)

    if not docs:
        print("No relevant info found in documents.")
        return

    context = ""
    sources = []

    
    for doc in docs:
        context += doc.page_content[:500] + "\n\n"

        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "1")

        sources.append(f"{source} (page {page})")

    llm = OllamaLLM(model="llama3")

    prompt = f"""
You are a strict question-answering system.

INSTRUCTIONS:
- Use ONLY the given context
- Extract the exact answer from context
- DO NOT add extra explanations
- DO NOT use outside knowledge
- If answer not clearly present, say:
  "I could not find the answer in the provided documents."

Context:
{context}

Question:
{query}

Answer in 2-3 lines maximum:
"""

    response = llm.invoke(prompt)

    print("\n💡 Answer:\n", response)

    print("\n📄 Sources:")
    for s in set(sources):
        print("-", s)


if __name__ == "__main__":
    while True:
        query = input("\nAsk a question (or type 'exit'): ")

        if query.lower() == "exit":
            break

        ask_question(query)