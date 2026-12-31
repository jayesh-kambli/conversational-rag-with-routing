
def reciprocal_rank_fusion(
    chroma_results,
    bm25_results,
    top_k=4,
    k=60
):
    scores = {}

    # Process ChromaDB rankings
    for rank, doc in enumerate(chroma_results, start=1):
        scores[doc] = scores.get(doc, 0) + (1 / (k + rank))

    # Process BM25 rankings
    for rank, (doc, _) in enumerate(bm25_results, start=1):
        scores[doc] = scores.get(doc, 0) + (1 / (k + rank))

    # Sort documents by combined RRF score
    ranked_docs = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    # Return the top-ranked documents
    return [doc for doc, score in ranked_docs[:top_k]]
