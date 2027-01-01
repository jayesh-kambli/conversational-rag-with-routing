import sys
import pysqlite3
# Must run before chromadb is imported: Streamlit Cloud's built-in SQLite can be too old
sys.modules['sqlite3'] = pysqlite3

import os

import chromadb
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from utils import ui
from utils.bm25_search import search_bm25
from utils.cache import load_bm25, load_chunks
from utils.deduplication import remove_duplicate_content
from utils.prompt import classify_query, rag_prompt, rewrite_query
from utils.rrf import reciprocal_rank_fusion

MODEL = "gpt-6-luna"
EMBEDDING_MODEL = "text-embedding-3-small"
NOT_FOUND = "I couldn't find relevant information in the IPL document to answer this question."

st.set_page_config(
    page_title="Third Umpire",
    page_icon=":material/sports_cricket:",
)

load_dotenv()


# Opened once and shared, instead of on every message
@st.cache_resource
def load_collection():
    dbclient = chromadb.PersistentClient(path='./chroma_db')
    return dbclient.get_collection(name='ipl_information')


def complete(client, messages):
    response = client.chat.completions.create(model=MODEL, messages=messages)
    return response.choices[0].message.content


def search_passages(client, question):
    """Search by meaning and by exact words, then merge both rankings."""

    # Search ChromaDB by meaning
    embedding_response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=question
    )
    result = collection.query(
        query_embeddings=[embedding_response.data[0].embedding],
        n_results=10,
        include=["documents", "distances"]
    )

    # Preserve chunk IDs while filtering
    threshold = 0.5
    vector_results = [
        (str(doc_id), doc)
        for doc_id, doc, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["distances"][0]
        )
        if distance <= threshold
    ]

    # Search BM25 by exact words, then map document text to chunk IDs
    bm25_results = [
        (str(chunk_by_text[doc]["id"]), doc, score)
        for doc, score in search_bm25(
            bm25,
            query=question,
            documents=bm25_documents,
            top_k=10
        )
    ]

    # Merge the two rankings and remove near-duplicates
    combined_docs = reciprocal_rank_fusion(
        vector_results,
        bm25_results,
        top_k=15
    )
    final_docs = remove_duplicate_content(combined_docs, threshold=90)[:10]

    return final_docs, vector_results, bm25_results


def describe_passage(doc, vector_results, bm25_results):
    """Collect what the UI shows about one passage."""

    metadata = chunk_by_text.get(doc, {}).get("metadata", {})
    by_meaning = doc in [text for _, text in vector_results]
    by_words = doc in [text for _, text, _ in bm25_results]

    if by_meaning and by_words:
        found_by = "meaning and exact words"
    elif by_meaning:
        found_by = "meaning"
    else:
        found_by = "exact words"

    return {
        "text": doc,
        "title": " > ".join(metadata.get("headings", [])) or "Introduction",
        "pages": metadata.get("pages", []),
        "found_by": found_by,
    }


def answer_question(client, question, history, status):
    """Pick a route, run it, and return the answer with its review details."""

    history_text = "\n".join(
        f"{msg['role']}: {msg['content']}"
        for msg in history
    )

    route = classify_query(client, question, history_text)
    status.write(ui.ROUTE_STEPS[route])

    review = {"route": route, "question": question}

    # ROUTE 1: Answer from the conversation
    if route == "HISTORY":
        answer = complete(client, [
            {
                "role": "system",
                "content": (
                    "Answer using the conversation history. "
                    "Do not invent information."
                )
            },
            *history,
            {"role": "user", "content": question}
        ])
        return answer, review

    # ROUTE 2: Direct response without RAG
    if route == "DIRECT":
        answer = complete(client, [{"role": "user", "content": question}])
        return answer, review

    # ROUTE 3: Retrieve information from documents
    final_question = question

    # Rewrite only when previous conversation is needed
    if route == "BOTH":
        final_question = rewrite_query(client, question, history_text)
        status.write(f"Searching for: {ui.escape_dollars(final_question)}")

    docs, vector_results, bm25_results = search_passages(client, final_question)
    status.write(
        f"Found {len(vector_results)} passages by meaning and "
        f"{len(bm25_results)} by exact words. Keeping {len(docs)}."
    )

    review.update(
        searched_for=final_question,
        meaning_count=len(vector_results),
        word_count=len(bm25_results),
        passages=[
            describe_passage(doc, vector_results, bm25_results)
            for doc in docs
        ],
    )

    if not docs:
        return NOT_FOUND, review

    status.write("Writing the answer")
    answer = complete(client, [
        {"role": "user", "content": rag_prompt("\n\n".join(docs), final_question)}
    ])
    return answer, review


if "messages" not in st.session_state:
    st.session_state.messages = []

collection = load_collection()
chunks = load_chunks()
chunk_by_text = {chunk["text"]: chunk for chunk in chunks}
bm25_documents = [chunk["text"] for chunk in chunks]
bm25 = load_bm25(bm25_documents)

ui.render_sidebar(len(chunks))
ui.render_header()

api_key = os.getenv('OPEN_AI_API_KEY')
if not api_key:
    st.error(
        "The OpenAI key is missing. Add `OPEN_AI_API_KEY` to your `.env` file, "
        "or to Secrets on Streamlit Cloud, then restart the app.",
        icon=":material/key_off:",
    )
    st.stop()

client = OpenAI(api_key=api_key)

typed_question = st.chat_input("Ask about the IPL")
question = typed_question or st.session_state.pop("pending_question", None)

for message in st.session_state.messages:
    ui.render_message(message)

if question:
    user_message = {"role": "user", "content": question}
    ui.render_message(user_message)

    # The API accepts only role and content, so leave out the review details
    history = [
        {"role": msg["role"], "content": msg["content"]}
        for msg in st.session_state.messages[-6:]
    ]

    with st.chat_message("assistant", avatar=ui.AVATARS["assistant"]):
        with st.status("Decision pending", expanded=True) as status:
            try:
                answer, review = answer_question(client, question, history, status)
            except OpenAIError as error:
                print(f"OpenAI request failed: {error}", file=sys.stderr)
                status.update(label="No decision", state="error")
                st.error(
                    "OpenAI didn't answer. Check your connection, API key and "
                    "credit, then ask again."
                )
                st.stop()

    st.session_state.messages += [
        user_message,
        {"role": "assistant", "content": answer, "review": review},
    ]
    st.rerun()

elif not st.session_state.messages:
    ui.render_starters()
