# RAG Chatbot Knowledge Base

A Retrieval-Augmented Generation (RAG) chatbot combines retrieval and generation.

1. User asks a question.
2. System embeds the question and searches a vector database.
3. Top chunks are injected as context into the LLM prompt.
4. LLM generates an answer grounded in those chunks.

This project uses ChromaDB as a local persistent vector database and Sentence Transformers embeddings.
