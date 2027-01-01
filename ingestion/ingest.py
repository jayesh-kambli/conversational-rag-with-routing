
import os
import json

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

from ingestion.chunking import create_chunks


# Configuration
SECTIONS_PATH = "selected_sections.json"
CHUNKS_PATH = "chunks.json"

DATABASE_PATH = "./chroma_db"
COLLECTION_NAME = "ipl_information"

EMBEDDING_MODEL = "text-embedding-3-small"
BATCH_SIZE = 100


def load_sections():

    with open(SECTIONS_PATH, "r", encoding="utf-8") as file:
        sections = json.load(file)

    if not sections:
        raise ValueError("No selected sections found.")

    return sections


def generate_embeddings(client, documents):

    all_embeddings = []

    for start in range(0, len(documents), BATCH_SIZE):

        batch = documents[start:start + BATCH_SIZE]

        print(
            f"Embedding batch "
            f"{start // BATCH_SIZE + 1}..."
        )

        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch
        )

        # Preserve the original input order.
        ordered_data = sorted(
            response.data,
            key=lambda item: item.index
        )

        all_embeddings.extend(
            item.embedding for item in ordered_data
        )

    return all_embeddings


def save_chunks(chunks):

    with open(CHUNKS_PATH, "w", encoding="utf-8") as file:
        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=2
        )

    print(f"Chunks saved to {CHUNKS_PATH}")


def recreate_collection(dbclient):

    existing_names = [
        item if isinstance(item, str) else item.name
        for item in dbclient.list_collections()
    ]

    if COLLECTION_NAME in existing_names:
        dbclient.delete_collection(
            name=COLLECTION_NAME
        )

    return dbclient.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )


def main():

    load_dotenv()

    api_key = os.getenv("OPEN_AI_API_KEY")

    if not api_key:
        raise ValueError("OPEN_AI_API_KEY is missing.")

    client = OpenAI(api_key=api_key)

    print("1. Loading selected sections...")

    sections = load_sections()

    print(f"Selected sections: {len(sections)}")

    print("\n2. Creating chunks...")

    chunks = create_chunks(sections)

    if not chunks:
        raise ValueError("No chunks were generated.")

    documents = [
        chunk["text"]
        for chunk in chunks
    ]

    print(f"Total chunks: {len(chunks)}")

    print("\n3. Saving chunks...")

    save_chunks(chunks)

    print("\n4. Generating OpenAI embeddings...")

    embeddings = generate_embeddings(
        client,
        documents
    )

    print("\n5. Connecting to ChromaDB...")

    dbclient = chromadb.PersistentClient(
        path=DATABASE_PATH
    )

    collection = recreate_collection(dbclient)

    print("\n6. Storing vectors in ChromaDB...")

    collection.add(
        ids=[chunk["id"] for chunk in chunks],
        documents=documents,
        embeddings=embeddings,
        metadatas=[
            {
                "sections": ", ".join(chunk["sections"]),
                "token_count": chunk["tokens"]
            }
            for chunk in chunks
        ]
    )

    print("\nIngestion completed successfully!")
    print(f"Sections processed: {len(sections)}")
    print(f"Chunks created: {len(chunks)}")
    print(f"Vectors stored: {collection.count()}")


if __name__ == "__main__":
    main()
