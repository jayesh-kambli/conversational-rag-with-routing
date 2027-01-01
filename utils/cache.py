
import json
import streamlit as st

from rank_bm25 import BM25Okapi
from utils.bm25_search import tokenize


# Load preprocessed chunks from JSON
@st.cache_data
def load_chunks():

    with open("chunks.json", "r", encoding="utf-8") as file:
        chunks = json.load(file)

    return chunks


# Build BM25 index once
@st.cache_resource
def load_bm25(chunks):

    tokenized_docs = [
        tokenize(doc)
        for doc in chunks
    ]

    bm25 = BM25Okapi(tokenized_docs)

    return bm25
