import sys
import pysqlite3
# Must run before chromadb is imported: Streamlit Cloud's built-in SQLite can be too old
sys.modules['sqlite3'] = pysqlite3

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from utils.prompt import rag_prompt, rewrite_query, classify_query
# from sentence_transformers import SentenceTransformer
import os
import chromadb
from utils.cache import (
    load_chunks,
    load_bm25
)
from utils.bm25_search import search_bm25
from utils.rrf import reciprocal_rank_fusion
from utils.deduplication import remove_duplicate_content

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
dbclient = chromadb.PersistentClient(path='./chroma_db')
collection = dbclient.get_collection(name='ipl_information')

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

chunks = load_chunks()

bm25_documents = [
    chunk["text"]
    for chunk in chunks
]

bm25 = load_bm25(bm25_documents)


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
    combined_final_docs = []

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
        embedding_response = client.embeddings.create(
            model="text-embedding-3-small",
            input=final_question
        )

        query_vector = embedding_response.data[0].embedding

        # Search ChromaDB
        result = collection.query(
            query_embeddings=[query_vector],
            n_results=10,
            include=["documents", "distances"]
        )

        documents = result["documents"][0] or []
        distances = result["distances"][0] or []
        ids = result["ids"][0] or []

        threshold = 0.5

        # Preserve chunk IDs while filtering
        filtered_docs = [
            (str(doc_id), doc)
            for doc_id, doc, distance in zip(ids, documents, distances)
            if distance <= threshold
        ] or []
        # filtered_docs Ready

        # BM25 Context
        bm25_results = search_bm25(
            bm25,
            query=final_question,
            documents=bm25_documents,
            top_k=10
        )

        # Map document text to chunk IDs
        text_to_id = {
            chunk["text"]: str(chunk["id"])
            for chunk in chunks
        }

        bm25_results = [
            (text_to_id[doc], doc, score)
            for doc, score in bm25_results
            if doc in text_to_id
        ]

        # combined_docs = list(dict.fromkeys(filtered_docs + bm25_docs)) # converted to dict to avoid same chunks (saves input credits)
        combined_docs = reciprocal_rank_fusion(
            filtered_docs,
            bm25_results,
            top_k=15
        )

        combined_final_docs = remove_duplicate_content(
            combined_docs,
            threshold=90
        )[:10]

        if not combined_final_docs:
            answer = "I couldn't find relevant information in the IPL document to answer this question."
        else :
            data = "\n\n".join(combined_final_docs) # send filtered_docs & bm25_docs as similar context to LLM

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
        st.markdown(answer)

        if combined_final_docs:
            with st.expander("View Sources", expanded=False):
                for i, doc in enumerate(combined_final_docs):
                    with st.expander(f"Source {i+1}", expanded=False):
                        st.markdown(doc)

    # 5. Save assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })