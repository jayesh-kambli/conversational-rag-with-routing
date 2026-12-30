import sys
import pysqlite3
# Must run before chromadb is imported: Streamlit Cloud's built-in SQLite can be too old
sys.modules['sqlite3'] = pysqlite3

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from utils.prompt import rag_prompt, rewrite_query, classify_query
from sentence_transformers import SentenceTransformer
import os
import chromadb
from utils.cache import (
    get_file_hash,
    load_chunks,
    load_embeddings,
    load_bm25,
    ingest_pdf
)
from utils.bm25_search import search_bm25
import re

load_dotenv()

st.header('Third Umpire')
st.caption('Let me check the footage before you argue. (RAG)')
st.markdown(
    "Ask me anything about the "
    "[Indian Premier League](https://en.wikipedia.org/w/index.php?title=Indian_Premier_League&oldid=1393118851) "
    "article on Wikipedia "
    "([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/))."
)
client = OpenAI(api_key=os.getenv('OPEN_AI_API_KEY'))
model = SentenceTransformer('all-MiniLM-L6-v2')
dbclient = chromadb.PersistentClient(path='./chroma_db')
collection = dbclient.get_or_create_collection(name='ipl_information')

prompt = st.chat_input('Question')

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []
# Initial State:
# st.session_state = {}
#
# Once Chat starts
# {
#     "messages": []
# }

# Display previous messages - flooding
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


pdf_path = 'Indian_Premier_League.pdf'

# Identify the PDF version
file_hash = get_file_hash(pdf_path)

# Load cached chunks and embeddings
chunks = load_chunks(pdf_path, file_hash)


embedded_chunks = load_embeddings(model, chunks)

# Build BM25 index (cached)
bm25 = load_bm25(chunks)

# Ingest only if this PDF version is not already indexed
inserted = ingest_pdf(
    collection,
    embedded_chunks,
    file_hash
)

if inserted:
    st.success("PDF indexed successfully.")



if prompt:

    # 1. Get previous conversation
    history = st.session_state.messages[-6:]

    # 2. Rewrite question if conversation history exists
    final_question = prompt

    history_text = "\n".join(
        f"{msg['role']}: {msg['content']}"
        for msg in history
    )

    route = classify_query(
        client,
        prompt,
        history_text
    )

    # 3. Save original user question
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.write(prompt)
        st.caption(f"Route: {route}")

    answer = ""
    documents = []
    combined_docs = []

    if route == "HISTORY":
        response = client.chat.completions.create(
            model="gpt-6-luna",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer using the conversation history. "
                        "Do not invent information."
                    )
                },
                *history,
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        answer = response.choices[0].message.content

    # ROUTE 2: Direct response without RAG
    elif route == "DIRECT":

        response = client.chat.completions.create(
            model="gpt-6-luna",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        answer = response.choices[0].message.content

    # ROUTE 3: Retrieve information from documents
    else:

        final_question = prompt
        # Rewrite only when previous conversation is needed
        if route == "BOTH":
            final_question = rewrite_query(
                client,
                prompt,
                history_text
            )


        # Generate embedding
        query_vector = model.encode(final_question).tolist()

        # Search ChromaDB
        result = collection.query(
            query_embeddings=[query_vector],
            n_results=3
        )

        documents = result["documents"][0] or []
        distances = result["distances"][0]
        

        threshold = 0.5
        filtered_docs = [
            doc
            for doc, distance in zip(documents, distances)
            if distance <= threshold
        ] or []
        # filtered_docs Ready

        # BM25 Context
        bm25_results = search_bm25(
            bm25,
            query=final_question,
            documents=chunks,
            top_k=3
        )

        bm25_docs = [
            doc for doc, score in bm25_results
        ]

        # bm25_docs Ready 
        combined_docs = list(dict.fromkeys(filtered_docs + bm25_docs)) # converted to dict to avoid same chunks (saves input credits)
        data = "\n\n".join(combined_docs) # send filtered_docs & bm25_docs as similar context to LLM

        # Generate final answer
        final_prompt = rag_prompt(data, final_question)

        response = client.chat.completions.create(
            model="gpt-6-luna",
            messages=[
                {
                    "role": "user",
                    "content": final_prompt
                }
            ]
        )

        answer = response.choices[0].message.content


     # 4. Display answer and sources
    with st.chat_message("assistant"):
        st.write(answer)

        if combined_docs:
            with st.expander("View Sources", expanded=False):
                for i, doc in enumerate(combined_docs):
                    with st.expander(f"Source {i+1}", expanded=False):
                        st.write(doc)

    # 5. Save assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })