from rag_chatbot.ingest import build_index


if __name__ == "__main__":
    count = build_index(reset=True)
    print(f"Done. Indexed {count} chunks.")
