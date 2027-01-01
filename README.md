# Third Umpire: conversational RAG with query routing

A chatbot that answers questions about the Indian Premier League (IPL) from a PDF, and shows the passages behind each answer.

In cricket, the third umpire checks the replay before giving a decision. This bot checks the document before giving an answer.

## What it does

- **Decides where to look.** Each question is sent to the article, the chat so far, both, or neither.
- **Understands follow-ups.** "And what does the runner-up get?" is rewritten as a full question before searching.
- **Searches in two ways.** It looks for passages by meaning and by exact words, then merges the results.
- **Shows its evidence.** Under each answer from the article, you can open the passages, with page numbers and how each one was found.

## How a question is answered

```mermaid
flowchart TD
    Q[User question] --> R{Router}
    R -->|DIRECT| L[LLM]
    R -->|HISTORY| H[Recent chat] --> L
    R -->|BOTH| W[Rewrite question] --> S[Search]
    R -->|RAG| S
    S --> V[By meaning: ChromaDB]
    S --> B[By exact words: BM25]
    V --> F[Merge rankings with RRF]
    B --> F
    F --> D[Remove near-duplicates]
    D --> L
    L --> A[Answer and evidence]
```

| Route | When it is used | What happens |
| --- | --- | --- |
| `DIRECT` | Greetings and casual chat | The LLM replies directly |
| `HISTORY` | The answer is already in the chat | The LLM answers from the recent chat |
| `RAG` | The question is clear and needs the document | Search, then answer |
| `BOTH` | The question needs the chat and the document | Rewrite the question, search, then answer |

If the router returns anything else, the app falls back to `RAG`.

## How I built it

I built it in rounds, each one improving on the last.

### Round 1: Simple RAG

RAG is like an open-book exam. The LLM finds the right page first, then answers.

**Problem:** people ask incomplete questions. After talking about a player, they ask "How many runs did he score?" The search doesn't know who "he" is.

### Round 2: Conversational RAG

Before searching, the LLM reads the recent chat and rewrites the question so that it makes sense on its own.

> "How many runs did he score in IPL 2024?" becomes "How many runs did Virat Kohli score in IPL 2024?"

**Problem:** now every message goes through a search, even "hi".

### Round 3: Query routing

The LLM first looks at the message and picks one of the four routes above.

### Round 4: Hybrid search

Vector search matches by meaning. BM25 matches exact words, such as names and years. Using both covers the gaps in each.

### Round 5: Better ranking

- **Merging:** the two searches score results on different scales, so the scores can't be compared directly. Reciprocal Rank Fusion (RRF) uses each passage's position in the two lists instead.
- **Removing repeats:** passages that are at least 90% similar are dropped, so the LLM doesn't read the same text twice.
- **Ready-made index:** the passages and their embeddings are created ahead of time, so the app doesn't process the PDF when it starts.

### Round 6: A UI that explains itself

The app shows each step while it works, then lets you open the evidence. The UI uses only Streamlit, with no custom HTML or CSS.

The version before this redesign is on the [`before-ui-redesign`](https://github.com/jayesh-kambli/conversational-rag-with-routing/tree/before-ui-redesign) branch.

## Search settings

| Setting | Value |
| --- | --- |
| Passages in the index | 170 |
| Results from each search | Up to 10 |
| Maximum cosine distance for vector results | 0.5 |
| RRF constant (`k`) | 60 |
| Near-duplicate threshold | 90% similar |
| Passages sent to the LLM | Up to 10 |
| Chat messages the bot remembers | Last 6 |

## Tech used

| Part | Tool |
| --- | --- |
| UI | Streamlit |
| LLM | OpenAI `gpt-6-luna` |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector database | ChromaDB |
| Keyword search | rank-bm25 |
| Duplicate removal | RapidFuzz |
| PDF reading | Docling (only needed to process the PDF again) |

## Project structure

```text
app.py                         Routes, search and chat flow
utils/ui.py                    Everything shown on screen
utils/prompt.py                Answer prompt, question rewriter and router
utils/bm25_search.py           Keyword search
utils/rrf.py                   Merges the two rankings
utils/deduplication.py         Removes near-duplicate passages
utils/cache.py                 Loads the passages and keyword index once
utils/extract_pdf.py           Reads the PDF with Docling
ingestion/ingest_vectors.py    Embeds chunks.json and stores it in ChromaDB
ingestion/                     Also holds section selection and chunking experiments
chunks.json                    The passages, with headings and page numbers
chroma_db/                     The ready-made vector index
.streamlit/config.toml         Colours and fonts
```

## Run it

1. Install the packages:

   ```bash
   pip install -r requirements.txt
   ```

2. Create a `.env` file with your own key:

   ```text
   OPEN_AI_API_KEY=your_key_here
   ```

3. Start the app:

   ```bash
   streamlit run app.py
   ```

The index is included, so there is nothing to build first. If you change `chunks.json`, update the index with:

```bash
python ingestion/ingest_vectors.py
```

On Streamlit Cloud, add `OPEN_AI_API_KEY` under Secrets instead of using a `.env` file.

## Known limitations

- It only knows what is in this copy of the article, so it has no live scores or later changes.
- The index still includes the article's reference list, so some evidence passages are citations.
- The script that created the current `chunks.json` is not in the repo yet.
- There is no automated evaluation of answer quality yet.

## What I learned

Finding the answer is only half the job. The other half is understanding what the user meant.

## Data source

`Indian_Premier_League.pdf` is a copy of the [Indian Premier League](https://en.wikipedia.org/w/index.php?title=Indian_Premier_League&oldid=1393118851) article by Wikipedia contributors, available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
