from __future__ import annotations

from typing import Sequence

from openai import OpenAI

from rag_chatbot.config import settings
from rag_chatbot.vector_store import VectorStore


class RagChatbot:
    def __init__(self) -> None:
        self.store = VectorStore()
        self.client = OpenAI(api_key=settings.openai_api_key) if settings.openai_api_key else None

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict]:
        return self.store.query(query_text=query, top_k=top_k)

    def build_context(self, chunks: Sequence[dict]) -> str:
        context_parts = []
        for idx, chunk in enumerate(chunks, start=1):
            src = chunk.get("metadata", {}).get("source", "unknown")
            context_parts.append(f"[{idx}] Source: {src}\n{chunk['text']}")
        return "\n\n".join(context_parts)

    def generate_answer(self, query: str, chunks: Sequence[dict]) -> str:
        if not chunks:
            return "I couldn't find relevant information in the vector database."

        context = self.build_context(chunks)

        if self.client:
            prompt = (
                "You are a RAG assistant. Answer ONLY from provided context. "
                "If context does not contain answer, say you don't know.\n\n"
                f"Context:\n{context}\n\n"
                f"User question: {query}"
            )
            response = self.client.chat.completions.create(
                model=settings.openai_model,
                messages=[
                    {"role": "system", "content": "Be concise and factual."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
            )
            return response.choices[0].message.content or "No response produced."

        references = ", ".join(
            sorted({chunk.get("metadata", {}).get("source", "unknown") for chunk in chunks})
        )
        preview = "\n\n".join(chunk["text"] for chunk in chunks[:2])
        return (
            "OPENAI_API_KEY is not set, so this is a retrieval-only fallback response.\n"
            f"Most relevant sources: {references}.\n"
            f"Top context snippets:\n{preview}"
        )

    def ask(self, query: str, top_k: int | None = None) -> tuple[str, list[dict]]:
        chunks = self.retrieve(query, top_k=top_k)
        answer = self.generate_answer(query, chunks)
        return answer, chunks
