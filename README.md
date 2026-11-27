# LearnLoop

Adaptive learning platform that ingests course PDFs, builds a prerequisite
knowledge graph, and generates adaptive tutoring + diagnostic quizzes.

## Features

- **PDF ingestion** - extract text, chunk it, and build a concept graph
- **Hybrid RAG + GraphRAG tutor** - combines semantic search with prerequisite
  context
- **Adaptive assessment** - diagnostic MCQs with per-student mastery tracking
- **OpenRouter LLM backend** - no local model server required
- **FastAPI API** (`main.py`) and **Streamlit UI** (`app.py`)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env and set OPENROUTER_API_KEY
```

Get a key at https://openrouter.ai/keys.

## Run

Streamlit UI:

```bash
streamlit run app.py
```

FastAPI API:

```bash
uvicorn main:app --reload
```

## Configuration

Environment variables (see `.env.example`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | - | OpenRouter API key (required) |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | OpenRouter API base URL |
| `LLM_MODEL` | `meta-llama/llama-3.1-8b-instruct` | Chat model ID |
| `CHROMADB_DIR` | `./chroma_db` | ChromaDB persistence directory |

Embeddings use a local deterministic hash encoder (OpenRouter does not expose
an embeddings endpoint), so no extra embedding API is needed.

## Notes

- `.env`, `.venv/`, `chroma_db/`, and `knowledge_graph.json` are gitignored.
- `knowledge_graph.json` is regenerated from ingested PDFs.
