# Travel RAG

Offline travel-blog RAG built with Crawl4AI, LlamaIndex, ChromaDB, Ollama, and a local FastAPI browser UI.

## What it does

1. Crawl4AI scrapes travel blog URLs and saves them as markdown files in `docs/`.
2. LlamaIndex chunks those markdown files and embeds them with `BAAI/bge-small-en-v1.5`.
3. ChromaDB stores the vectors on disk in `storage/chroma/`.
4. At query time, the app retrieves the 4 most relevant chunks and sends them to Ollama's `mistral` model with a strict `"I don't know"` prompt.
5. FastAPI serves the local chat UI at `http://127.0.0.1:7860`.

## Project layout

- `docs/`: crawled markdown files
- `storage/chroma/`: persisted ChromaDB data
- `storage/index_manifest.json`: hash manifest used to skip unnecessary re-indexing
- `travel_sources.txt`: optional URL list for the crawler

## Prerequisites

- Python 3.9+
- Python 3.9+
- Ollama installed locally
- The `mistral` model pulled into Ollama
- Internet access for the first `mistral` pull, the first HuggingFace embedding-model download, and any crawling you do

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e .
ollama pull mistral
```

Crawl4AI may also require a one-time browser setup depending on your local environment. If needed, run:

```bash
CRAWL4_AI_BASE_DIRECTORY="$(pwd)/storage/crawl4ai_runtime" crawl4ai-setup
```

## Add sources

Put one URL per line in `travel_sources.txt`, or pass URLs directly on the command line.

```bash
travel-rag crawl --sources-file travel_sources.txt
```

You can also pass URLs directly:

```bash
travel-rag crawl https://example.com/kyoto-guide https://example.com/japan-budget
```

## Run the app

```bash
travel-rag serve
```

Or:

```bash
python3 app.py
```

Then open `http://127.0.0.1:7860`.

## Reindex without crawling

If you manually edit or add markdown files inside `docs/`, rebuild the index with:

```bash
travel-rag reindex
```

## Notes

- The app keeps embeddings in `storage/chroma/`, so restarts do not re-index unchanged docs.
- Crawl4AI runtime data is kept under `storage/crawl4ai_runtime/.crawl4ai/` by the app.
- If the markdown files change, the manifest fingerprint changes and the collection is rebuilt automatically.
- If retrieved context does not support the answer, the assistant returns `I don't know.`
- The original Gradio plan is not installable on this machine's Python 3.9 environment because current Crawl4AI and Gradio releases require incompatible `aiofiles` versions, so the browser UI is implemented with FastAPI instead.
