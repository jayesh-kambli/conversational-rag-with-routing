
import os
import json

import chromadb
from dotenv import load_dotenv
from openai import OpenAI


# ==============================
# Configuration
# ==============================

CHUNKS_PATH = "chunks.json"

DATABASE_PATH = "./chroma_db"
COLLECTION_NAME = "ipl_information"

EMBEDDING_MODEL = "text-embedding-3-small"
BATCH_SIZE = 100


# ==============================
# Load Chunks
# ==============================

def load_chunks():

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        raise ValueError("No chunks found in chunks.json")

    for chunk in chunks:

        if "id" not in chunk or not chunk.get("text"):
            raise ValueError("Chunk is missing ID or text.")

    return chunks


# ==============================
# Generate Embeddings
# ==============================

def generate_embeddings(client, documents):

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=documents
    )

    # Preserve original input order
    ordered_data = sorted(
        response.data,
        key=lambda item: item.index
    )

    return [
        item.embedding
        for item in ordered_data
    ]


# ==============================
# Connect ChromaDB
# ==============================

def connect_database():

    dbclient = chromadb.PersistentClient(
        path=DATABASE_PATH
    )

    collection = dbclient.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    return collection


# ==============================
# Prepare Metadata
# ==============================

def prepare_metadata(chunk):

    chunk_metadata = chunk.get("metadata", {})

    headings = chunk_metadata.get("headings", [])
    pages = chunk_metadata.get("pages", [])

    return {
        "headings": " > ".join(
            str(heading) for heading in headings
        ),

        "pages": ", ".join(
            str(page) for page in pages
        )
    }


# ==============================
# Main Ingestion
# ==============================

def main():

    load_dotenv()

    api_key = (
        os.getenv("OPENAI_API_KEY")
        or os.getenv("OPEN_AI_API_KEY")
    )

    if not api_key:
        raise ValueError("OpenAI API key is missing.")

    client = OpenAI(api_key=api_key)

    print("1. Loading chunks...")

    chunks = load_chunks()

    total_chunks = len(chunks)

    print(f"Total chunks: {total_chunks}")

    print("\n2. Connecting to ChromaDB...")

    collection = connect_database()

    print("\n3. Generating embeddings and storing vectors...")

    for start in range(0, total_chunks, BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]

        documents = [
            chunk["text"]
            for chunk in batch
        ]

        ids = [
            str(chunk["id"])
            for chunk in batch
        ]

        print(
            f"\nProcessing batch "
            f"{start // BATCH_SIZE + 1}..."
        )

        # Generate embeddings
        embeddings = generate_embeddings(
            client,
            documents
        )

        # Prepare metadata
        metadatas = [
            prepare_metadata(chunk)
            for chunk in batch
        ]

        # Insert or update records
        collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

        print(
            f"Stored: {min(start + len(batch), total_chunks)}"
            f"/{total_chunks}"
        )

    print("\n================================")
    print("INGESTION COMPLETED SUCCESSFULLY")
    print("================================")

    print(f"Chunks processed: {total_chunks}")
    print(f"Total vectors in DB: {collection.count()}")


if __name__ == "__main__":
    main()
