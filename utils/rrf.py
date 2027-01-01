
def reciprocal_rank_fusion(
    chroma_results,
    bm25_results,
    top_k=4,
    k=60
):

    scores = {}
    documents = {}

    # ChromaDB rankings
    for rank, (doc_id, doc) in enumerate(
        chroma_results, start=1
    ):

        if doc_id not in scores:
            scores[doc_id] = 0
            documents[doc_id] = doc

        scores[doc_id] += 1 / (k + rank)

    # BM25 rankings
    for rank, (doc_id, doc, _) in enumerate(
        bm25_results, start=1
    ):

        if doc_id not in scores:
            scores[doc_id] = 0
            documents[doc_id] = doc

        scores[doc_id] += 1 / (k + rank)

    # Sort by combined RRF score
    ranked_ids = sorted(
        scores,
        key=lambda doc_id: scores[doc_id],
        reverse=True
    )

    # Return top unique documents
    return [
        documents[doc_id]
        for doc_id in ranked_ids[:top_k]
    ]
