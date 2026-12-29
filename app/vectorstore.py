"""ChromaDB vector store creation, loading, and retrieval."""

from __future__ import annotations

import re
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from app.config import PROJECT_ROOT, Settings, load_settings, resolve_path


def make_doc_persist_dir(pdf_path: str | Path) -> str:
    """Generate a dedicated ChromaDB directory path for a PDF document."""
    stem = Path(pdf_path).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "-", stem).strip("-") or "document"
    return f"dbs/{slug}/chroma_db"


def list_vector_stores(include_legacy: bool = False) -> list[str]:
    """List available ChromaDB directories (per-doc dbs/*, optionally legacy dbv*)."""
    stores: list[str] = []
    if include_legacy:
        for candidate in ("dbv1/chroma_db", "dbv2/chroma_db"):
            if resolve_path(candidate).exists():
                stores.append(candidate)

    dbs_root = PROJECT_ROOT / "dbs"
    if dbs_root.exists():
        for chroma_dir in sorted(dbs_root.glob("*/chroma_db")):
            if chroma_dir.is_dir():
                stores.append(str(chroma_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"))
    return stores


def get_embedding_model(settings: Settings | None = None) -> OpenAIEmbeddings:
    """Create an OpenAIEmbeddings client configured for Azure OpenAI."""
    active_settings = settings or load_settings()
    return OpenAIEmbeddings(
        model=active_settings.azure_embedding_deployment,
        api_key=active_settings.azure_embedding_api_key,
        base_url=active_settings.azure_embedding_endpoint,
    )


def _resolve_collection_name(persist_path: Path, requested_name: str | None) -> str:
    """Use the existing collection in persist_path if present, else requested_name."""
    if persist_path.exists():
        try:
            client = chromadb.PersistentClient(path=str(persist_path))
            existing = [col.name for col in client.list_collections()]
            if requested_name and requested_name in existing:
                return requested_name
            if "langchain" in existing:
                return "langchain"
            if existing:
                return existing[0]
        except Exception:
            pass
    return requested_name or "langchain"


def clear_vector_store(
    persist_directory: str | None = None,
    collection_name: str | None = None,
    settings: Settings | None = None,
) -> str:
    """Delete the existing ChromaDB collection in persist_directory if it exists."""
    active_settings = settings or load_settings()
    persist_path = resolve_path(
        persist_directory or active_settings.chroma_persist_directory
    )
    if not persist_path.exists():
        return collection_name or "langchain"

    col_name = _resolve_collection_name(
        persist_path, collection_name or active_settings.chroma_collection_name
    )
    client = chromadb.PersistentClient(path=str(persist_path))
    existing = [col.name for col in client.list_collections()]
    if col_name in existing:
        client.delete_collection(name=col_name)
    return col_name


def delete_source_from_vector_store(
    source_name: str,
    persist_directory: str | None = None,
    collection_name: str | None = None,
    settings: Settings | None = None,
) -> int:
    """Delete chunks matching a given source filename from the ChromaDB collection."""
    active_settings = settings or load_settings()
    persist_path = resolve_path(
        persist_directory or active_settings.chroma_persist_directory
    )
    if not persist_path.exists():
        return 0

    col_name = _resolve_collection_name(
        persist_path, collection_name or active_settings.chroma_collection_name
    )
    client = chromadb.PersistentClient(path=str(persist_path))
    existing = [col.name for col in client.list_collections()]
    if col_name not in existing:
        return 0

    collection = client.get_collection(name=col_name)
    matched = collection.get(where={"source": source_name}, include=[])
    ids = matched.get("ids", []) if matched else []
    if ids:
        collection.delete(ids=ids)
    return len(ids)


def release_chroma_handles(persist_directory: str | Path) -> None:
    """Stop cached ChromaDB system handles for a directory so Windows can delete it."""
    target = resolve_path(str(persist_directory)).resolve()
    try:
        from chromadb.api.client import SharedSystemClient

        for key, system in list(SharedSystemClient._identifier_to_system.items()):
            try:
                key_path = resolve_path(str(key)).resolve()
            except Exception:
                key_path = None
            if key_path == target or str(target).lower() in str(key).lower():
                try:
                    system.stop()
                except Exception:
                    pass
        SharedSystemClient.clear_system_cache()
    except Exception:
        pass


def clear_vector_store(
    persist_directory: str | None = None,
    collection_name: str | None = None,
    settings: Settings | None = None,
) -> str:
    """Delete the existing ChromaDB collection in persist_directory if it exists."""
    active_settings = settings or load_settings()
    persist_path = resolve_path(
        persist_directory or active_settings.chroma_persist_directory
    )
    if not persist_path.exists():
        return collection_name or "langchain"

    col_name = _resolve_collection_name(
        persist_path, collection_name or active_settings.chroma_collection_name
    )
    client = chromadb.PersistentClient(path=str(persist_path))
    existing = [col.name for col in client.list_collections()]
    if col_name in existing:
        client.delete_collection(name=col_name)
    return col_name


def delete_source_from_vector_store(
    source_name: str,
    persist_directory: str | None = None,
    collection_name: str | None = None,
    settings: Settings | None = None,
) -> int:
    """Delete chunks matching a given source filename from the ChromaDB collection."""
    active_settings = settings or load_settings()
    persist_path = resolve_path(
        persist_directory or active_settings.chroma_persist_directory
    )
    if not persist_path.exists():
        return 0

    col_name = _resolve_collection_name(
        persist_path, collection_name or active_settings.chroma_collection_name
    )
    client = chromadb.PersistentClient(path=str(persist_path))
    existing = [col.name for col in client.list_collections()]
    if col_name not in existing:
        return 0

    collection = client.get_collection(name=col_name)
    matched = collection.get(where={"source": source_name}, include=[])
    ids = matched.get("ids", []) if matched else []
    if ids:
        collection.delete(ids=ids)
    return len(ids)


def release_chroma_handles(persist_directory: str | Path) -> None:
    """Stop cached ChromaDB system handles for a directory so Windows can delete it."""
    target = resolve_path(str(persist_directory)).resolve()
    try:
        from chromadb.api.client import SharedSystemClient

        for key, system in list(SharedSystemClient._identifier_to_system.items()):
            try:
                key_path = resolve_path(str(key)).resolve()
            except Exception:
                key_path = None
            if key_path == target or str(target).lower() in str(key).lower():
                try:
                    system.stop()
                except Exception:
                    pass
        SharedSystemClient.clear_system_cache()
    except Exception:
        pass


def create_vector_store(
    documents: list[Document],
    persist_directory: str | None = None,
    collection_name: str | None = None,
    settings: Settings | None = None,
    reset: bool = False,
) -> Chroma:
    """Create and persist a ChromaDB vector store from LangChain documents."""
    active_settings = settings or load_settings()
    persist_path = resolve_path(
        persist_directory or active_settings.chroma_persist_directory
    )
    persist_path.mkdir(parents=True, exist_ok=True)
    col_name = collection_name or "langchain"

    if reset:
        col_name = clear_vector_store(
            persist_directory=str(persist_path),
            collection_name=col_name,
            settings=active_settings,
        )

    embedding_model = get_embedding_model(active_settings)
    return Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        persist_directory=str(persist_path),
        collection_name=col_name,
        collection_metadata={"hnsw:space": "cosine"},
    )


def load_vector_store(
    persist_directory: str | None = None,
    collection_name: str | None = None,
    settings: Settings | None = None,
) -> Chroma:
    """Load an existing persisted ChromaDB vector store."""
    active_settings = settings or load_settings()
    persist_path = resolve_path(
        persist_directory or active_settings.chroma_persist_directory
    )
    if not persist_path.exists():
        raise FileNotFoundError(
            f"Vector store directory does not exist: {persist_path}. Run ingestion first."
        )

    col_name = _resolve_collection_name(
        persist_path, collection_name or active_settings.chroma_collection_name
    )
    embedding_model = get_embedding_model(active_settings)
    return Chroma(
        persist_directory=str(persist_path),
        embedding_function=embedding_model,
        collection_name=col_name,
    )


def retrieve_chunks(
    vectorstore: Chroma,
    query: str,
    k: int = 3,
    source_filter: str | None = None,
) -> list[Document]:
    """Retrieve the top-k most relevant document chunks for a query."""
    search_kwargs: dict[str, object] = {"k": k}
    if source_filter:
        search_kwargs["filter"] = {"source": source_filter}
    retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)
    return retriever.invoke(query)
