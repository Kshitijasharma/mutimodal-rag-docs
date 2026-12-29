"""Multimodal answer generation and end-to-end RAG pipeline orchestration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from app.config import Settings, load_settings
from app.ingestion import (
    create_chunks_by_title,
    export_chunks_to_json,
    partition_document,
    summarise_chunks,
)
from app.vectorstore import create_vector_store, load_vector_store, retrieve_chunks


def get_chat_llm(settings: Settings | None = None) -> ChatOpenAI:
    """Create a ChatOpenAI client configured for Azure OpenAI."""
    active_settings = settings or load_settings()
    return ChatOpenAI(
        model=active_settings.azure_chat_deployment,
        api_key=active_settings.azure_chat_api_key,
        base_url=active_settings.azure_chat_endpoint,
        temperature=0,
    )


def parse_chunk_payload(chunk: Document) -> dict[str, Any]:
    """Extract enhanced content, raw text, HTML tables, and base64 images from a chunk."""
    raw_original = chunk.metadata.get("original_content", "{}")
    try:
        original_data = json.loads(raw_original) if isinstance(raw_original, str) else raw_original
    except json.JSONDecodeError:
        original_data = {}

    return {
        "source": chunk.metadata.get("source", "legacy"),
        "enhanced_content": chunk.page_content,
        "raw_text": original_data.get("raw_text", ""),
        "tables_html": original_data.get("tables_html", []),
        "images_base64": original_data.get("images_base64", []),
    }


def generate_final_answer(
    retrieved_chunks: list[Document],
    query: str,
    llm: ChatOpenAI | None = None,
    settings: Settings | None = None,
) -> str:
    """Generate a grounded answer using Azure GPT-4o and multimodal chunk content."""
    active_settings = settings or load_settings()
    client = llm or get_chat_llm(active_settings)

    prompt_text = (
        "You are an intelligent document question-answering assistant.\n\n"
        "Answer the user's question using ONLY the information provided\n"
        "in the retrieved document content.\n\n"
        f"USER QUESTION:\n{query}\n\n"
        "RETRIEVED DOCUMENTS:\n"
    )

    all_images: list[str] = []

    for i, chunk in enumerate(retrieved_chunks, start=1):
        payload = parse_chunk_payload(chunk)
        prompt_text += f"\n--- Document {i} ---\n"

        if payload["enhanced_content"]:
            prompt_text += f"ENHANCED CONTENT:\n{payload['enhanced_content']}\n\n"

        if payload["raw_text"]:
            prompt_text += f"ORIGINAL TEXT:\n{payload['raw_text']}\n\n"

        if payload["tables_html"]:
            prompt_text += "TABLES:\n"
            for j, table in enumerate(payload["tables_html"], start=1):
                prompt_text += f"Table {j}:\n{table}\n\n"

        all_images.extend(payload["images_base64"])

    prompt_text += (
        "INSTRUCTIONS:\n"
        "1. Answer clearly, concisely, and in a well-structured, easy-to-read format.\n"
        "2. Organize multi-part answers with short section headings and clean bullet points.\n"
        "3. Highlight key labels, metrics, and numerical values clearly using **bold**.\n"
        "4. Use facts from the text, tables, and images when relevant.\n"
        "5. Do not invent facts or assume missing information.\n"
        "6. If the documents do not contain sufficient information, explicitly say:\n"
        '   "I don\'t have enough information to answer that question based on the provided documents."\n\n'
        "ANSWER:\n"
    )

    message_content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    for image_base64 in all_images:
        message_content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
            }
        )

    response = client.invoke([HumanMessage(content=message_content)])
    return str(response.content)


def run_complete_ingestion_pipeline(
    pdf_path: str,
    persist_directory: str | None = None,
    collection_name: str | None = None,
    export_json_path: str | None = None,
    progress_callback: Callable[[int, int, dict[str, Any]], None] | None = None,
    reset: bool = False,
) -> tuple[Chroma, list[Document]]:
    """Run partition -> chunk -> AI summarization -> ChromaDB ingestion."""
    settings = load_settings()
    elements = partition_document(pdf_path)
    chunks = create_chunks_by_title(
        elements,
        max_characters=settings.max_characters,
        new_after_n_chars=settings.new_after_n_chars,
        combine_text_under_n_chars=settings.combine_text_under_n_chars,
    )
    summarised_chunks = summarise_chunks(
        chunks,
        settings=settings,
        progress_callback=progress_callback,
        source_name=Path(pdf_path).name,
    )
    if export_json_path:
        export_chunks_to_json(summarised_chunks, filename=export_json_path)

    db = create_vector_store(
        summarised_chunks,
        persist_directory=persist_directory or settings.chroma_persist_directory,
        collection_name=collection_name or "langchain",
        settings=settings,
        reset=reset,
    )
    return db, summarised_chunks


def answer_question(
    query: str,
    persist_directory: str | None = None,
    k: int = 3,
    source_filter: str | None = None,
) -> dict[str, Any]:
    """Retrieve relevant multimodal chunks and generate a grounded answer."""
    settings = load_settings()
    db = load_vector_store(persist_directory=persist_directory, settings=settings)
    chunks = retrieve_chunks(db, query=query, k=k, source_filter=source_filter)
    answer = generate_final_answer(chunks, query=query, settings=settings)
    sources = [parse_chunk_payload(chunk) for chunk in chunks]
    return {
        "query": query,
        "answer": answer,
        "sources": sources,
    }
