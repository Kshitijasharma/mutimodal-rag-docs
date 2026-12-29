"""Configuration and environment helpers for the Multimodal RAG application."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    azure_chat_api_key: str
    azure_chat_endpoint: str
    azure_chat_deployment: str
    azure_embedding_api_key: str
    azure_embedding_endpoint: str
    azure_embedding_deployment: str
    chroma_persist_directory: str
    chroma_collection_name: str
    tesseract_cmd: str
    default_top_k: int = 3
    max_characters: int = 3000
    new_after_n_chars: int = 2400
    combine_text_under_n_chars: int = 500


def load_settings(env_path: Path | None = None) -> Settings:
    """Load environment variables from .env and return a Settings instance."""
    dotenv_file = env_path or (PROJECT_ROOT / ".env")
    if dotenv_file.exists():
        load_dotenv(dotenv_file, override=True)
    else:
        load_dotenv(override=True)

    return Settings(
        azure_chat_api_key=os.getenv("AZURE_CHAT_API_KEY", ""),
        azure_chat_endpoint=os.getenv("AZURE_CHAT_ENDPOINT", ""),
        azure_chat_deployment=os.getenv("AZURE_CHAT_DEPLOYMENT", ""),
        azure_embedding_api_key=os.getenv("AZURE_EMBEDDING_API_KEY", ""),
        azure_embedding_endpoint=os.getenv("AZURE_EMBEDDING_ENDPOINT", ""),
        azure_embedding_deployment=os.getenv("AZURE_EMBEDDING_DEPLOYMENT", ""),
        chroma_persist_directory=os.getenv("CHROMA_PERSIST_DIRECTORY", "dbv2/chroma_db"),
        chroma_collection_name=os.getenv("CHROMA_COLLECTION_NAME", "langchain"),
        tesseract_cmd=os.getenv(
            "TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        ),
    )


def validate_env(settings: Settings) -> dict[str, bool]:
    """Return a status map of required Azure OpenAI environment variables."""
    return {
        "AZURE_CHAT_API_KEY": bool(settings.azure_chat_api_key),
        "AZURE_CHAT_ENDPOINT": bool(settings.azure_chat_endpoint),
        "AZURE_CHAT_DEPLOYMENT": bool(settings.azure_chat_deployment),
        "AZURE_EMBEDDING_API_KEY": bool(settings.azure_embedding_api_key),
        "AZURE_EMBEDDING_ENDPOINT": bool(settings.azure_embedding_endpoint),
        "AZURE_EMBEDDING_DEPLOYMENT": bool(settings.azure_embedding_deployment),
    }


def resolve_path(path_str: str) -> Path:
    """Resolve a relative path against the project root."""
    path = Path(path_str)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path
