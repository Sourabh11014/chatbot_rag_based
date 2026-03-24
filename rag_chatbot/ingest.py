from __future__ import annotations

import hashlib
from pathlib import Path

from rag_chatbot.config import settings


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 120) -> list[str]:
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")

    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]


def load_documents(docs_dir: Path | None = None) -> list[tuple[str, str, dict]]:
    source_dir = docs_dir or settings.docs_dir
    all_docs: list[tuple[str, str, dict]] = []

    for path in sorted(source_dir.glob("**/*")):
        if not path.is_file() or path.suffix.lower() not in {".txt", ".md"}:
            continue

        text = path.read_text(encoding="utf-8")
        for idx, chunk in enumerate(chunk_text(text)):
            doc_id = hashlib.md5(f"{path}:{idx}".encode(), usedforsecurity=False).hexdigest()
            all_docs.append(
                (
                    doc_id,
                    chunk,
                    {
                        "source": str(path.relative_to(source_dir.parent)),
                        "chunk_index": idx,
                    },
                )
            )

    return all_docs


def build_index(reset: bool = True) -> int:
    from rag_chatbot.vector_store import VectorStore

    store = VectorStore()
    docs = load_documents()
    if reset:
        store.reset()
    store.add_documents(docs)
    return len(docs)


if __name__ == "__main__":
    count = build_index(reset=True)
    print(f"Indexed {count} chunks into vector database at {settings.persist_dir}")
