# End-to-End RAG Chatbot (Vector DB Based)

This project provides an end-to-end RAG chatbot that:
- ingests local documents (`.txt` / `.md`),
- stores embeddings in a persistent **ChromaDB** vector database,
- retrieves top relevant chunks for each user query,
- answers using an LLM (OpenAI, if configured) or a retrieval-only fallback.

## Project structure

- `build_index.py` — builds/rebuilds the vector database index.
- `chat.py` — interactive terminal chatbot.
- `rag_chatbot/ingest.py` — document loading and chunking pipeline.
- `rag_chatbot/vector_store.py` — ChromaDB setup and query API.
- `rag_chatbot/chatbot.py` — retrieval + response generation logic.
- `docs/` — knowledge documents indexed into the vector DB.

## Quickstart

### 1) Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Add knowledge files

Place your `.txt` / `.md` knowledge files in `docs/`.

### 3) Build the vector database

```bash
python build_index.py
```

### 4) Run chatbot

```bash
python chat.py
```

## Optional OpenAI generation

If `OPENAI_API_KEY` is set (via environment variable or `.env`), the chatbot will use `gpt-4o-mini` for final answer generation grounded in retrieved context.

Without the key, it still performs vector retrieval and returns context-based fallback output.

## Notes

- Vector database path: `vector_store/`
- Embedding model: `all-MiniLM-L6-v2`
- Default retrieval size: top 4 chunks
