
from rapidfuzz.fuzz import ratio


def remove_duplicate_content(
    documents,
    threshold=90
):

    unique_docs = []

    for doc in documents:

        is_duplicate = False

        for existing_doc in unique_docs:

            similarity = ratio(
                doc,
                existing_doc
            )

            if similarity >= threshold:
                is_duplicate = True
                break

        if not is_duplicate:
            unique_docs.append(doc)

    return unique_docs
