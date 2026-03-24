from __future__ import annotations

from dotenv import load_dotenv

from rag_chatbot.chatbot import RagChatbot


def main() -> None:
    load_dotenv()
    bot = RagChatbot()

    print("RAG Chatbot ready. Type 'exit' to quit.")
    while True:
        query = input("\nYou: ").strip()
        if query.lower() in {"exit", "quit"}:
            print("Bye!")
            break
        if not query:
            continue

        answer, chunks = bot.ask(query)
        print(f"\nBot: {answer}\n")
        if chunks:
            print("Retrieved chunks:")
            for idx, chunk in enumerate(chunks, start=1):
                src = chunk.get("metadata", {}).get("source", "unknown")
                score = 1 - chunk.get("distance", 0)
                print(f"  {idx}. {src} (similarity≈{score:.3f})")


if __name__ == "__main__":
    main()
