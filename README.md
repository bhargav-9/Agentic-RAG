# Agentic Self-Correcting RAG

A retrieval-augmented generation (RAG) project that compares a standard **Vanilla RAG** pipeline against a **self-correcting Agentic RAG** pipeline on the same documents and model. The agentic pipeline expands the query, retrieves with hybrid search, pulls in neighbouring chunks, and loops through a judge agent that rejects weak answers and drives a new round of retrieval.

LLM calls go to [Groq](https://console.groq.com/) (default model `openai/gpt-oss-120b`).

## Features

- Ingest PDF and DOCX documents (text and DOCX tables)
- Overlapping chunking (800 characters, 150 overlap)
- Hybrid retrieval on Pinecone: semantic search (Pinecone-hosted `llama-text-embed-v2` embeddings) + BM25 full-text search, fused with Reciprocal Rank Fusion (RRF)
- Multi-query expansion: the LLM writes 3 alternative phrasings of each query
- Depth retrieval: each top chunk is returned with its previous and next chunk, and contiguous chunks are merged
- Self-correcting judge loop: a judge agent checks the answer against the context; on rejection its critique is used to generate new, targeted queries (up to 3 iterations by default, 1–5 in the UI)
- RAG triad scores (LLM-rated): context recall, context precision, context relevancy
- Streamlit comparison dashboard with latency, LLM call counts, context size, RRF scores and a per-iteration trace
- Automatic retry with exponential backoff on rate limits (HTTP 429)
- Pinecone index, or a local JSON index (`local_index.json`, keyword search only) when no Pinecone credentials are set

## How the two pipelines differ

| Step | Vanilla RAG | Agentic RAG |
|---|---|---|
| Query | Original query only | Original + 3 LLM-generated variants |
| Retrieval | Hybrid search, top 3 chunks + neighbours | Hybrid search per query, top 3 fused chunks + neighbours |
| Answer | Generated once | Regenerated each iteration on accumulated context |
| Judge | Run once, for scoring only | Decides whether to stop or retry with new queries |

## Requirements

- Python 3.11+ recommended
- A Groq API key
- A Pinecone account (free plan is enough) for semantic search
- Packages in `requirements.txt`

## Pinecone setup

Create an index in the Pinecone console (**Database → Create index**):

- **Name:** lowercase letters, numbers and hyphens, e.g. `rag-index`
- **Capacity:** Serverless, AWS `us-east-1`, read capacity On-demand
- **Schema:** a string field named `chunk_text` with **Dense embedding** (`llama-text-embed-v2`, cosine) and **Full-text search** (English) enabled

Pinecone embeds the chunk text itself and runs the keyword search, so no embedding model is needed locally. The app stores chunks in the `documents` namespace with the extra fields `doc_id`, `chunk_index` and `title`. When Pinecone mode is active, nothing is written to `local_index.json`.

## Installation

1. Create a virtual environment:

   ```bash
   python -m venv .venv
   ```

2. Activate it:

   ```powershell
   # Windows PowerShell
   .\.venv\Scripts\Activate.ps1
   ```

   ```bash
   # macOS / Linux
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Environment variables

Create a `.env` file in the project root:

```bash
# Required: used for query expansion, answers, the judge and triad scoring
GROQ_API_KEY=your_groq_api_key

# Pinecone (leave blank to use the local, keyword-only index)
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=rag-index
```

All three values can also be entered in the Streamlit sidebar, which overrides `.env` for that session. If Pinecone is selected but the credentials are wrong, the index doesn't exist, or its schema lacks a `chunk_text` field with dense embedding and full-text search, the app falls back to the local index and shows the reason in the sidebar.

## Running the Streamlit app

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal.

1. **Sidebar:** enter your `GROQ_API_KEY`, optionally change the generation model, and choose *Local In-Memory Fallback* or *Pinecone Index*. The sidebar shows the number of indexed chunks and documents, and has a **Purge All Chunks** button (tick *Confirm database wipe* first) that empties the active store.
2. **Upload & Ingest tab:** upload PDF/DOCX files and click **Index Selected Files**. In Pinecone mode the chunks are uploaded to Pinecone; Pinecone applies uploads in the background, so use **Refresh** in the sidebar if new chunks don't show straight away. Uploading a file with the same name again replaces its earlier chunks.
3. **Comparative Search tab:** pick a mode (*Compare Both Side-by-Side*, *Vanilla RAG Only* or *Agentic RAG Only*), set the maximum agentic iterations, enter a question and click **Execute Search**.

The comparison view shows both answers, the judge verdicts, a metrics matrix and an expandable step-by-step trace of the agentic run (expanded queries, retrieved context, answer, critique and stage timings per iteration).

### Metrics reported

| Metric | Meaning |
|---|---|
| Overall verdict | Whether the judge approved the final answer |
| Context recall | How much of the answer is supported by the retrieved context (LLM-rated, 0–100%) |
| Context precision | How relevant the retrieved blocks are to the query (LLM-rated) |
| Context relevancy | Share of the context that is relevant rather than noise (LLM-rated) |
| End-to-end latency | Wall-clock time, plus retrieval / generation / judge breakdown in the trace |
| LLM API call count | Calls used for expansion, generation and judging (triad scoring calls not included) |
| Context size | Words and characters passed to the model |
| Avg chunk RRF | Mean fused retrieval score of the top candidates |

Every query makes several LLM calls (5 for Vanilla; 3 per agentic iteration plus 3 for scoring; both when comparing), so free-tier rate limits are easy to hit. The retry logic waits and backs off automatically.

## Command-line usage

The CLI reads the same `.env` and uses Pinecone when both Pinecone values are set.

```bash
# Ingest a folder or individual files
python main.py ingest --dir path/to/documents
python main.py ingest --files file1.pdf file2.docx

# Ask a question (Agentic RAG)
python main.py query "What is your question?"
```

## Project files

| File | Purpose |
|---|---|
| `app.py` | Streamlit comparison dashboard |
| `main.py` | CLI for ingesting and querying |
| `rag_system.py` | Document parsing, chunking, Pinecone/local store, hybrid retrieval, judge loop and metrics |
| `local_index.json` | Local chunk index, created only in local mode |
| `requirements.txt` | Python dependencies |
| `.env` | API keys (not committed) |

## Current limitations

- **Local mode is keyword-only.** Without Pinecone, `get_embedding` returns zero vectors as a placeholder, so ranking comes from BM25 alone. Use Pinecone mode for semantic search.
- Document names in the sidebar come from chunk IDs, so in Pinecone mode non-ASCII characters in file names show as `_`.
- `.doc` files are routed to the DOCX parser but `python-docx` cannot read the legacy format; convert them to `.docx` first.

## Troubleshooting

- **"Please provide a valid GROQ_API_KEY"**: set the key in `.env` or the sidebar.
- **"The vector index is empty"**: ingest documents first in the Upload & Ingest tab.
- **Long pauses with `[Warning] API quota exhausted or rate limit hit`** in the terminal: Groq rate limit reached; the app retries up to 5 times with backoff starting at 10 s.
- **Pinecone connection failed** in the sidebar: check the key and index name; the app keeps working on the local index.
- After editing `.env`, restart the app.

