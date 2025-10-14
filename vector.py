# vector.py

import os
import hashlib
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- Configuration ---
pdf_folder = "./pdfs" 
db_location = "./chroma_langchain_db"
collection_name = "college_policies"

os.makedirs(pdf_folder, exist_ok=True)
os.makedirs(db_location, exist_ok=True)

# --- Helper function: generate file hash ---
def file_hash(filepath):
    """Generate a hash for a PDF to detect changes."""
    with open(filepath, "rb") as f:
        data = f.read()
    return hashlib.md5(data).hexdigest()

# --- Initialize Embeddings ---
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# --- Initialize Chroma Vector Store ---
vector_store = Chroma(
    collection_name=collection_name,
    persist_directory=db_location,
    embedding_function=embeddings
)

# --- Load existing metadata safely ---
existing_docs = vector_store.get(include=["metadatas"])
existing_hashes = set()
metadatas = existing_docs.get("metadatas", []) if existing_docs else []
for meta in metadatas:
    if meta and "file_hash" in meta:
        existing_hashes.add(meta["file_hash"])

# --- Load new PDFs and prepare documents ---
all_documents = []

for filename in os.listdir(pdf_folder):
    if filename.endswith(".pdf"):
        pdf_path = os.path.join(pdf_folder, filename)
        fhash = file_hash(pdf_path)

        if fhash not in existing_hashes:
            print(f"📄 New or updated file detected: {filename}")

            loader = PyPDFLoader(pdf_path)
            pages = loader.load()

            # Split long pages into bigger chunks for better context
            splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
            docs = splitter.split_documents(pages)

            # Add metadata
            for d in docs:
                d.metadata["source"] = filename
                d.metadata["file_hash"] = fhash

            all_documents.extend(docs)
        else:
            print(f"✅ Skipping already indexed file: {filename}")

# --- Add only new documents ---
if all_documents:
    vector_store.add_documents(all_documents)
    print(f"✅ Added {len(all_documents)} new chunks to Chroma.")
else:
    print("📦 No new PDFs to embed. Using existing database.")

# --- Create Retriever ---
retriever = vector_store.as_retriever(search_kwargs={"k": 10})  # increased k for better accuracy
