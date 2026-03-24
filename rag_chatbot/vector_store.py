from __future__ import annotations

from pathlib import Path
from typing import Iterable

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.utils import embedding_functions

from rag_chatbot.config import settings


class VectorStore:
    """Wrapper around ChromaDB for document ingestion and retrieval."""

    def __init__(self, persist_dir: Path | None = None, collection_name: str | None = None) -> None:
        self.persist_dir = persist_dir or settings.persist_dir
        self.collection_name = collection_name or settings.collection_name
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=settings.embedding_model
        )
        self.collection: Collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def reset(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(self, docs: Iterable[tuple[str, str, dict]]) -> None:
        ids, texts, metadatas = [], [], []
        for doc_id, text, metadata in docs:
            ids.append(doc_id)
            texts.append(text)
            metadatas.append(metadata)

        if not ids:
            raise ValueError("No documents found to index.")

        self.collection.add(ids=ids, documents=texts, metadatas=metadatas)

    def query(self, query_text: str, top_k: int | None = None) -> list[dict]:
        results = self.collection.query(query_texts=[query_text], n_results=top_k or settings.top_k)

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        output: list[dict] = []
        for doc, metadata, distance in zip(documents, metadatas, distances):
            output.append(
                {
                    "text": doc,
                    "metadata": metadata,
                    "distance": float(distance),
                }
            )
        return output
