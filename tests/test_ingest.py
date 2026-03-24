from rag_chatbot.ingest import chunk_text


def test_chunk_text_overlap() -> None:
    text = "a" * 2000
    chunks = chunk_text(text, chunk_size=500, overlap=100)
    assert len(chunks) >= 4
    assert all(len(c) <= 500 for c in chunks)
