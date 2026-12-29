"""PDF partitioning, title-based chunking, and multimodal AI summarization."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable

import pytesseract
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from unstructured.chunking.title import chunk_by_title
from unstructured.partition.pdf import partition_pdf

from app.config import Settings, load_settings, resolve_path


def configure_tesseract(tesseract_cmd: str | None = None) -> str:
    """Configure pytesseract executable path and update PATH if needed."""
    settings = load_settings()
    cmd = tesseract_cmd or settings.tesseract_cmd
    if cmd and Path(cmd).exists():
        pytesseract.pytesseract.tesseract_cmd = cmd
        tesseract_dir = os.path.dirname(cmd)
        current_path = os.environ.get("PATH", "")
        if tesseract_dir and tesseract_dir not in current_path:
            os.environ["PATH"] = tesseract_dir + os.pathsep + current_path
    return str(pytesseract.get_tesseract_version())


def partition_document(file_path: str | Path) -> list[Any]:
    """Extract text, table, and image elements from a PDF using Unstructured hi_res."""
    resolved = resolve_path(str(file_path))
    if not resolved.exists():
        raise FileNotFoundError(f"PDF file not found: {resolved}")

    configure_tesseract()
    return partition_pdf(
        filename=str(resolved),
        strategy="hi_res",
        infer_table_structure=True,
        extract_image_block_types=["Image"],
        extract_image_block_to_payload=True,
    )


def create_chunks_by_title(
    elements: list[Any],
    max_characters: int = 3000,
    new_after_n_chars: int = 2400,
    combine_text_under_n_chars: int = 500,
) -> list[Any]:
    """Create semantic chunks using Unstructured's title-based chunking strategy."""
    return chunk_by_title(
        elements,
        max_characters=max_characters,
        new_after_n_chars=new_after_n_chars,
        combine_text_under_n_chars=combine_text_under_n_chars,
    )


def separate_content_types(chunk: Any) -> dict[str, Any]:
    """Extract raw text, HTML tables, and base64 images from a chunk."""
    content_data: dict[str, Any] = {
        "text": getattr(chunk, "text", str(chunk)),
        "tables": [],
        "images": [],
        "types": ["text"],
    }

    if hasattr(chunk, "metadata") and hasattr(chunk.metadata, "orig_elements"):
        for element in chunk.metadata.orig_elements or []:
            element_type = type(element).__name__
            if element_type == "Table":
                content_data["types"].append("table")
                table_html = getattr(element.metadata, "text_as_html", element.text)
                content_data["tables"].append(table_html)
            elif element_type == "Image":
                image_b64 = getattr(getattr(element, "metadata", None), "image_base64", None)
                if image_b64:
                    content_data["types"].append("image")
                    content_data["images"].append(image_b64)

    content_data["types"] = sorted(set(content_data["types"]))
    return content_data


def _build_chat_llm(settings: Settings) -> ChatOpenAI:
    """Create a ChatOpenAI client configured for Azure OpenAI."""
    return ChatOpenAI(
        model=settings.azure_chat_deployment,
        api_key=settings.azure_chat_api_key,
        base_url=settings.azure_chat_endpoint,
        temperature=0,
    )


def create_ai_enhanced_summary(
    text: str,
    tables: list[str],
    images: list[str],
    llm: ChatOpenAI | None = None,
    settings: Settings | None = None,
) -> str:
    """Generate a searchable multimodal summary for chunks containing tables or images."""
    active_settings = settings or load_settings()
    client = llm or _build_chat_llm(active_settings)

    try:
        prompt_text = (
            "You are creating a searchable description for document content retrieval.\n\n"
            "CONTENT TO ANALYZE:\n"
            f"TEXT CONTENT:\n{text}\n\n"
        )

        if tables:
            prompt_text += "TABLES:\n"
            for i, table in enumerate(tables, start=1):
                prompt_text += f"Table {i}:\n{table}\n\n"

        prompt_text += (
            "YOUR TASK:\n"
            "Generate a comprehensive, searchable description that covers:\n"
            "1. Key facts, numbers, and data points from text and tables\n"
            "2. Main topics and concepts discussed\n"
            "3. Questions this content could answer\n"
            "4. Visual content analysis (charts, diagrams, patterns in images)\n"
            "5. Alternative search terms users might use\n\n"
            "Make it detailed and searchable - prioritize findability over brevity.\n\n"
            "SEARCHABLE DESCRIPTION:"
        )

        message_content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        for image_base64 in images:
            message_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                }
            )

        response = client.invoke([HumanMessage(content=message_content)])
        return str(response.content)
    except Exception:
        summary = f"{text[:300]}..."
        if tables:
            summary += f" [Contains {len(tables)} table(s)]"
        if images:
            summary += f" [Contains {len(images)} image(s)]"
        return summary


def summarise_chunks(
    chunks: list[Any],
    llm: ChatOpenAI | None = None,
    settings: Settings | None = None,
    progress_callback: Callable[[int, int, dict[str, Any]], None] | None = None,
    source_name: str | None = None,
) -> list[Document]:
    """Convert Unstructured chunks into LangChain Documents with AI-enhanced summaries."""
    active_settings = settings or load_settings()
    client = llm or _build_chat_llm(active_settings)
    documents: list[Document] = []
    total = len(chunks)

    for idx, chunk in enumerate(chunks, start=1):
        content_data = separate_content_types(chunk)
        if content_data["tables"] or content_data["images"]:
            enhanced_content = create_ai_enhanced_summary(
                text=content_data["text"],
                tables=content_data["tables"],
                images=content_data["images"],
                llm=client,
                settings=active_settings,
            )
        else:
            enhanced_content = content_data["text"]

        metadata: dict[str, Any] = {
            "original_content": json.dumps(
                {
                    "raw_text": content_data["text"],
                    "tables_html": content_data["tables"],
                    "images_base64": content_data["images"],
                }
            )
        }
        if source_name:
            metadata["source"] = source_name

        doc = Document(
            page_content=enhanced_content,
            metadata=metadata,
        )
        documents.append(doc)

        if progress_callback:
            progress_callback(idx, total, content_data)

    return documents


def export_chunks_to_json(
    chunks: list[Document], filename: str | Path = "chunks_export.json"
) -> list[dict[str, Any]]:
    """Export LangChain Document chunks to a JSON file."""
    export_data: list[dict[str, Any]] = []
    for i, doc in enumerate(chunks, start=1):
        export_data.append(
            {
                "chunk_id": i,
                "enhanced_content": doc.page_content,
                "metadata": {
                    "original_content": json.loads(
                        doc.metadata.get("original_content", "{}")
                    )
                },
            }
        )

    output_path = resolve_path(str(filename))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(export_data, f, indent=2, ensure_ascii=False)

    return export_data
