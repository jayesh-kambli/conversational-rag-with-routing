# Conversational RAG with Query Routing

A small learning project: a chatbot that answers questions about the Indian Premier League (IPL) from a PDF.

I built it in rounds. Each round fixed a problem I found in the one before it.

## Round 1: Simple RAG

RAG is like an open-book exam. The LLM finds the right page first, then answers.

1. Split the PDF text into chunks.
2. Convert each chunk into a vector (embedding) and store it in ChromaDB.
3. Convert the user's question into a vector.
4. Use similarity search to find the closest chunks.
5. Send those chunks and the question to the LLM to get the answer.

**Problem:** people ask incomplete questions. After talking about a player, they ask "How many runs did he score?" The search doesn't know who "he" is.

## Round 2: Conversational RAG

Before searching, the LLM reads the recent chat and rewrites the question so that it makes sense on its own.

> "How many runs did he score in IPL 2024?" becomes "How many runs did Virat Kohli score in IPL 2024?"

**Problem:** now every message goes through a search, even "hi".

## Round 3: Intelligent routing

The LLM first looks at the message and picks one of four routes.

| Route | When it is used | What happens |
| --- | --- | --- |
| `DIRECT` | Greetings and casual chat | The LLM replies directly |
| `HISTORY` | The answer is already in the chat | The LLM answers from the recent chat |
| `RAG` | The question is clear and needs the document | Search, then answer |
| `BOTH` | The question needs the chat and the document | Rewrite the question, search, then answer |

If the router returns anything else, the app falls back to `RAG`.

```mermaid
flowchart TD
    Q[User question] --> R{Router}
    R -->|DIRECT| L[LLM]
    R -->|HISTORY| H[Recent chat] --> L
    R -->|BOTH| W[Rewrite question] --> S[Search the document]
    R -->|RAG| S
    S --> C[Relevant chunks] --> L
    L --> A[Answer]
```

## Round 4: Hybrid search and caching

- **Hybrid search:** vector search matches by meaning, while BM25 matches exact words such as names and years. The app is designed to take up to 3 chunks from each, remove duplicates, and send the rest to the LLM.
- **Caching:** Streamlit reruns the whole script on every message. The chunks, embeddings and BM25 index are cached so they aren't rebuilt each time.
- **PDF hash:** a SHA-256 hash identifies the PDF, so the same file is not added to ChromaDB twice.

## Tech used

| Part | Tool |
| --- | --- |
| UI | Streamlit |
| LLM | OpenAI API |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector database | ChromaDB |
| Keyword search | rank-bm25 |
| PDF reading | pypdf |

## Project structure

```text
app.py                  Chat UI and the four routes
utils/prompt.py         Answer prompt, question rewriter and router
utils/bm25_search.py    Keyword search
utils/cache.py          Chunking, embeddings, caching and indexing
utils/extract_pdf.py    Reads text from the PDF
```

## Run it

1. Install the packages:

   ```bash
   pip install streamlit python-dotenv openai sentence-transformers chromadb rank-bm25 pypdf pysqlite3
   ```

2. Create a `.env` file with your own key:

   ```text
   OPEN_AI_API_KEY=your_key_here
   ```

3. In `app.py`, change `pdf_path` to where the PDF is on your computer.

4. Start the app:

   ```bash
   streamlit run app.py
   ```

## Known issues

This is a work in progress.

- `RAG` and `BOTH` stop with an error, because `app.py` passes the question and the chunks to `search_bm25` in the wrong order.
- `DIRECT` and `HISTORY` show the answer and then an error, because `combined_docs` is only created on the document routes.

## What I learned

Finding the answer is only half the job. The other half is understanding what the user meant.

## Data source

`Indian_Premier_League.pdf` is a copy of the [Indian Premier League](https://en.wikipedia.org/w/index.php?title=Indian_Premier_League&oldid=1393118851) article by Wikipedia contributors, available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
