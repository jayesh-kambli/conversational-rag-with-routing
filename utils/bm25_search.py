
import re
from rank_bm25 import BM25Okapi


def tokenize(text):
    # Convert text to lowercase words
    return re.findall(r"\b\w+\b", text.lower())


def search_bm25(bm25, query, documents, top_k=3):

    # Tokenize user query
    tokenized_query = tokenize(query)

    # Calculate BM25 scores
    scores = bm25.get_scores(tokenized_query)

    # Get indices of top matching documents
    top_indices = scores.argsort()[::-1][:top_k]

    # Return documents with their scores
    results = [
        (documents[i], scores[i])
        for i in top_indices
        if scores[i] > 0
    ]

    return results
