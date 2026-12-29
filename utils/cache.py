
import streamlit as st
import hashlib
import re

from rank_bm25 import BM25Okapi
from utils.extract_pdf import extract_text


# Generate PDF hash
def get_file_hash(pdf_path):

    with open(pdf_path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


# Extract PDF and create chunks
@st.cache_data # it remembers the result of a function so that when you call the same function again with the same inputs, it can return the previous result instead of executing the function again.
def load_chunks(pdf_path, file_hash):

    data = extract_text(pdf_path)

    chunks = []
    start = 0

    while start < len(data):
        end = start + 1000
        chunks.append(data[start:end])
        start = end - 200

    return chunks


# Generate and cache embeddings
@st.cache_resource # it remembers the result of a function so that when you call the same function again with the same inputs, it can return the previous result instead of executing the function again.
def load_embeddings(_model, chunks):

    embedded_chunks = []

    for i, chunk in enumerate(chunks):

        vector = _model.encode(chunk).tolist()

        embedded_chunks.append({
            "id": str(i),
            "text": chunk,
            "embedding": vector
        })

    return embedded_chunks


# Create and cache BM25 index
@st.cache_resource # it remembers the result of a function so that when you call the same function again with the same inputs, it can return the previous result instead of executing the function again.
def load_bm25(chunks):
    tokenized_docs = [
        re.findall(r"\b\w+\b", doc.lower())
        for doc in chunks
    ]
    bm25 = BM25Okapi(tokenized_docs)

    return bm25


# Insert only when the PDF is not already indexed
def ingest_pdf(collection, embedded_chunks, file_hash):

    existing = collection.get(
        where={"file_hash": file_hash},
        include=[]
    )

    if existing["ids"]:
        return False

    ids = []
    documents = []
    embeddings = []
    metadatas = []

    for item in embedded_chunks:

        ids.append(f"{file_hash}_{item['id']}")
        documents.append(item["text"])
        embeddings.append(item["embedding"])
        metadatas.append({
            "source": "ipl_wikipedia.pdf",
            "file_hash": file_hash,
            "chunk_id": item["id"]
        })

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return True
