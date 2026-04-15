# RAG-Based Question Answering System

## Overview

This project implements a Retrieval-Augmented Generation (RAG) pipeline that allows users to ask questions based on a collection of documents and receive accurate, grounded answers with source citations.

The system processes multiple documents, converts them into embeddings, stores them in a vector database, and retrieves relevant information to generate answers using a language model.

---

## Features

* Supports document ingestion from PDF, TXT, and CSV files
* Splits documents into smaller chunks with overlap to preserve context
* Generates embeddings using a HuggingFace model
* Stores embeddings in a FAISS vector database
* Retrieves the most relevant chunks for a given query
* Uses a local LLM (Llama3 via Ollama) to generate answers
* Provides source citations (filename and page number)
* Runs as a simple command-line chatbot

---

## Tech Stack

* Python 3.11
* LangChain
* FAISS (vector database)
* HuggingFace Embeddings (all-MiniLM-L6-v2)
* Ollama (Llama3 model)
* sentence-transformers
* python-dotenv
* pypdf

---

## Architecture Overview

The system follows a standard Retrieval-Augmented Generation (RAG) pipeline:

User Query → Query Embedding → Vector Search (FAISS) → Retrieve Top-k Chunks → Pass Context to LLM → Generate Answer with Citations

1. Documents are ingested and split into smaller chunks
2. Each chunk is converted into embeddings using a HuggingFace model
3. Embeddings are stored in a FAISS vector database
4. When a user asks a question, the query is embedded
5. The system retrieves the most relevant chunks using similarity search
6. The LLM generates an answer strictly based on the retrieved context

---

## How It Works

1. Document Ingestion: Documents are loaded from the /data folder. PDF files are parsed using document loaders.
2. Chunking: Documents are split into smaller chunks using a recursive character-based splitter.
3. Embedding: Each chunk is converted into a vector representation using a HuggingFace embedding model.
4. Vector Storage: All embeddings are stored in a FAISS database, saved locally.
5. Retrieval: The system retrieves the most relevant chunks using similarity search.
6. Answer Generation: The retrieved chunks are passed to Llama3 via Ollama to generate grounded answers.

---

## Chunking Strategy

I used a recursive character-based chunking strategy with:

* Chunk size: 500
* Overlap: 50

This approach balances context retention and retrieval efficiency. The overlap ensures that important information at chunk boundaries is preserved, improving answer quality.

---

## Setup Instructions

1. Clone the repository
   git clone <your-repo-url>
   cd rag-bot

2. Create and activate virtual environment
   python -m venv .venv
   .venv\Scripts\activate

3. Install dependencies
   pip install -r requirements.txt

4. Install Ollama
   Download from: https://ollama.com

5. Pull the model
   ollama pull llama3

---

## Running the Project

Step 1: Ingest documents
python src/ingest.py

Step 2: Start the chatbot
python src/query.py

---

## Environment Variables

This project uses a .env file to manage environment configurations.

Currently, no external API keys are required because the system uses a local LLM (Llama3 via Ollama).

If extended in the future:
OPENAI_API_KEY=your_api_key_here
HUGGINGFACE_API_KEY=your_api_key_here

Note: The .env file is not committed to the repository.

---

## Example Queries

* What is artificial intelligence? → Returns definition from AI documents
* What is machine learning? → Retrieves ML concepts
* What is generative AI? → Uses PDF context
* What is prompt engineering? → Explains prompt design
* Who is Elon Musk? → "I could not find the answer in the provided documents."

---

## Known Limitations

* Depends on quality of input documents
* Some answers may miss context across chunks
* Local LLM may be slower than cloud models
* Retrieval may not always perfectly match intent

---

## Project Structure

rag-bot/
│── data/                # Input documents
│── db/                  # Vector database
│── src/
│   ├── ingest.py        # Indexing
│   ├── query.py         # Query handling
│── requirements.txt
│── README.md
│── .env

---

## Conclusion

This project demonstrates a complete end-to-end RAG pipeline combining retrieval with language model generation.

The system is designed to minimize hallucination by strictly restricting the model to retrieved context only.
