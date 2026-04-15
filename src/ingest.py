import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DATA_PATH = "data"
DB_PATH = "db"


def load_documents():
    documents = []

    for file in os.listdir(DATA_PATH):
        file_path = os.path.join(DATA_PATH, file)

        print(f"Loading: {file}")

        try:
            if file.endswith(".pdf"):
                loader = PyPDFLoader(file_path)
            elif file.endswith(".txt"):
                loader = TextLoader(file_path)
            elif file.endswith(".csv"):
                loader = CSVLoader(file_path)
            else:
                continue

            docs = loader.load()
            print(f"Loaded {len(docs)} pages/chunks")

    
            for doc in docs:
                doc.metadata["source"] = file

            documents.extend(docs)

        except Exception as e:
            print(f"Skipping {file}: {e}")

    print(f"\nTotal documents loaded: {len(documents)}")
    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,   
        chunk_overlap=80  
    )
    chunks = splitter.split_documents(documents)

    print(f"Total chunks created: {len(chunks)}")
    return chunks


def create_vector_db(chunks):
    if not chunks:
        print("No chunks found. Add valid documents.")
        return

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(DB_PATH)

    print("Vector DB created and saved!")


if __name__ == "__main__":
    docs = load_documents()
    chunks = split_documents(docs)
    create_vector_db(chunks)

    print("Documents processed successfully!")