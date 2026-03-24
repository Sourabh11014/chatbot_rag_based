from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    project_root: Path = Path(__file__).resolve().parents[1]
    docs_dir: Path = project_root / "docs"
    persist_dir: Path = project_root / "vector_store"
    collection_name: str = "chatbot_knowledge"
    embedding_model: str = "all-MiniLM-L6-v2"
    top_k: int = 4
    openai_model: str = "gpt-4o-mini"

    @property
    def openai_api_key(self) -> str | None:
        return os.getenv("OPENAI_API_KEY")


settings = Settings()
