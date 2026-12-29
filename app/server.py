"""Lightweight ASGI web server for the Multimodal RAG application."""

from __future__ import annotations

import asyncio
import gc
import json
import shutil
from email.parser import BytesParser
from email.policy import default as default_email_policy
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote

from app.config import PROJECT_ROOT, load_settings, resolve_path, validate_env
from app.generation import answer_question, run_complete_ingestion_pipeline
from app.vectorstore import (
    clear_vector_store,
    delete_source_from_vector_store,
    list_vector_stores,
    make_doc_persist_dir,
    release_chroma_handles,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
UPLOAD_DIR = PROJECT_ROOT / "docs" / "uploads"


async def _read_body(receive: Callable[[], Any]) -> bytes:
    """Read the full HTTP request body from the ASGI receive channel."""
    chunks: list[bytes] = []
    while True:
        message = await receive()
        if message["type"] == "http.request":
            body = message.get("body", b"")
            if body:
                chunks.append(body)
            if not message.get("more_body", False):
                break
        elif message["type"] == "http.disconnect":
            break
    return b"".join(chunks)


async def _send_json(
    send: Callable[[dict[str, Any]], Any], status: int, payload: Any
) -> None:
    """Send a JSON HTTP response."""
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json; charset=utf-8"),
                (b"content-length", str(len(data)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": data})


async def _send_html(
    send: Callable[[dict[str, Any]], Any], status: int, html_bytes: bytes
) -> None:
    """Send an HTML HTTP response."""
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"text/html; charset=utf-8"),
                (b"content-length", str(len(html_bytes)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": html_bytes})


def _parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    """Parse multipart/form-data using the standard library email parser."""
    header_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = BytesParser(policy=default_email_policy).parsebytes(header_bytes + body)
    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename:
            files[name] = (Path(unquote(filename)).name, payload)
        else:
            fields[name] = payload.decode("utf-8", errors="replace")
    return fields, files


def _list_available_resources() -> dict[str, Any]:
    """List available PDFs in docs/ with metadata and existing ChromaDB directories."""
    docs_dir = PROJECT_ROOT / "docs"
    pdfs: list[str] = []
    pdf_files: list[dict[str, Any]] = []
    if docs_dir.exists():
        for pdf in sorted(docs_dir.rglob("*.pdf")):
            rel = str(pdf.relative_to(PROJECT_ROOT)).replace("\\", "/")
            pdfs.append(rel)
            stat = pdf.stat()
            pdf_files.append(
                {
                    "name": pdf.name,
                    "path": rel,
                    "size_bytes": stat.st_size,
                    "modified": int(stat.st_mtime),
                }
            )

    vector_stores = list_vector_stores()
    return {"pdfs": pdfs, "pdf_files": pdf_files, "vector_stores": vector_stores}


async def app(scope: dict[str, Any], receive: Callable[[], Any], send: Callable[[dict[str, Any]], Any]) -> None:
    """ASGI entrypoint for the Multimodal RAG web application."""
    if scope["type"] != "http":
        return

    method = scope["method"].upper()
    path = scope["path"]

    if method == "GET" and path == "/":
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            await _send_json(send, 404, {"error": "UI index.html not found"})
            return
        await _send_html(send, 200, index_file.read_bytes())
        return

    if method == "GET" and path == "/api/health":
        settings = load_settings()
        resources = _list_available_resources()
        await _send_json(
            send,
            200,
            {
                "status": "ok",
                "env": validate_env(settings),
                "default_persist_directory": settings.chroma_persist_directory,
                **resources,
            },
        )
        return

    if method == "POST" and path == "/api/query":
        raw_body = await _read_body(receive)
        try:
            data = json.loads(raw_body.decode("utf-8"))
        except json.JSONDecodeError:
            await _send_json(send, 400, {"error": "Invalid JSON body"})
            return

        query = str(data.get("query", "")).strip()
        if not query:
            await _send_json(send, 400, {"error": "Field 'query' is required"})
            return

        persist_dir = data.get("persist_directory") or None
        k = int(data.get("k", 3))
        source_filter = data.get("source_filter") or None

        try:
            result = await asyncio.to_thread(
                answer_question,
                query=query,
                persist_directory=persist_dir,
                k=k,
                source_filter=source_filter,
            )
            await _send_json(send, 200, result)
        except FileNotFoundError as exc:
            await _send_json(send, 404, {"error": str(exc)})
        except Exception as exc:
            await _send_json(send, 500, {"error": str(exc)})
        return

    if method == "POST" and path == "/api/ingest":
        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        content_type = headers.get(b"content-type", b"").decode("latin-1")
        raw_body = await _read_body(receive)

        pdf_path: str | None = None
        persist_dir: str | None = None
        reset_store = True
        new_db_per_doc = True

        if "multipart/form-data" in content_type:
            fields, files = _parse_multipart(content_type, raw_body)
            persist_dir = fields.get("persist_directory") or None
            if "reset" in fields:
                reset_store = fields["reset"].lower() in {"1", "true", "yes", "on"}
            if "new_db" in fields:
                new_db_per_doc = fields["new_db"].lower() in {"1", "true", "yes", "on"}
            if "file" in files:
                filename, file_bytes = files["file"]
                if not filename.lower().endswith(".pdf"):
                    await _send_json(send, 400, {"error": "Only PDF files are supported"})
                    return
                UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
                target = UPLOAD_DIR / filename
                target.write_bytes(file_bytes)
                pdf_path = str(target)
            elif fields.get("pdf_path"):
                pdf_path = fields["pdf_path"]
        else:
            try:
                data = json.loads(raw_body.decode("utf-8"))
                pdf_path = data.get("pdf_path")
                persist_dir = data.get("persist_directory") or None
                if "reset" in data:
                    reset_store = bool(data["reset"])
                if "new_db" in data:
                    new_db_per_doc = bool(data["new_db"])
            except json.JSONDecodeError:
                await _send_json(send, 400, {"error": "Invalid request body"})
                return

        if not pdf_path:
            await _send_json(send, 400, {"error": "Provide a PDF file or 'pdf_path'"})
            return

        if new_db_per_doc:
            persist_dir = make_doc_persist_dir(pdf_path)
            reset_store = True

        try:
            _, docs = await asyncio.to_thread(
                run_complete_ingestion_pipeline,
                pdf_path=pdf_path,
                persist_directory=persist_dir,
                reset=reset_store,
            )
            await _send_json(
                send,
                200,
                {
                    "status": "ingested",
                    "pdf_path": pdf_path,
                    "chunks_stored": len(docs),
                    "reset": reset_store,
                    "persist_directory": persist_dir
                    or load_settings().chroma_persist_directory,
                },
            )
        except FileNotFoundError as exc:
            await _send_json(send, 404, {"error": str(exc)})
        except Exception as exc:
            await _send_json(send, 500, {"error": str(exc)})
        return

    if method == "POST" and path == "/api/clear":
        raw_body = await _read_body(receive)
        try:
            data = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except json.JSONDecodeError:
            data = {}
        persist_dir = data.get("persist_directory") or None
        try:
            col_name = await asyncio.to_thread(clear_vector_store, persist_directory=persist_dir)
            await _send_json(
                send,
                200,
                {"status": "cleared", "collection": col_name, "persist_directory": persist_dir},
            )
        except Exception as exc:
            await _send_json(send, 500, {"error": str(exc)})
        return

    if method == "POST" and path == "/api/delete-file":
        raw_body = await _read_body(receive)
        try:
            data = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except json.JSONDecodeError:
            await _send_json(send, 400, {"error": "Invalid JSON body"})
            return

        pdf_path = str(data.get("pdf_path", "")).strip()
        persist_dir = data.get("persist_directory") or None
        if not pdf_path:
            await _send_json(send, 400, {"error": "Field 'pdf_path' is required"})
            return

        docs_root = (PROJECT_ROOT / "docs").resolve()
        target = resolve_path(pdf_path).resolve()
        if docs_root not in target.parents or target.suffix.lower() != ".pdf":
            await _send_json(
                send,
                400,
                {"error": "Only PDF files inside docs/ can be deleted"},
            )
            return

        if not target.exists():
            await _send_json(send, 404, {"error": f"File not found: {pdf_path}"})
            return

        try:
            chunks_removed = await asyncio.to_thread(
                delete_source_from_vector_store,
                source_name=target.name,
                persist_directory=persist_dir,
            )
            doc_db_rel = make_doc_persist_dir(target)
            doc_db_dir = resolve_path(doc_db_rel).parent
            db_deleted = False
            if doc_db_dir.exists() and (PROJECT_ROOT / "dbs") in doc_db_dir.parents:
                await asyncio.to_thread(
                    clear_vector_store, persist_directory=doc_db_rel
                )
                release_chroma_handles(doc_db_rel)
                gc.collect()
                shutil.rmtree(doc_db_dir, ignore_errors=True)
                db_deleted = not doc_db_dir.exists()
            target.unlink()
            await _send_json(
                send,
                200,
                {
                    "status": "deleted",
                    "pdf_path": pdf_path,
                    "chunks_removed": chunks_removed,
                    "db_deleted": db_deleted,
                    "db_path": doc_db_rel,
                },
            )
        except Exception as exc:
            await _send_json(send, 500, {"error": str(exc)})
        return

    await _send_json(send, 404, {"error": f"Route not found: {method} {path}"})
