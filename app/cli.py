"""Command-line interface for the Multimodal RAG application."""

from __future__ import annotations

import json
from typing import Optional

import typer
import uvicorn
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from app.config import load_settings, validate_env
from app.generation import answer_question, get_chat_llm, run_complete_ingestion_pipeline
from app.ingestion import configure_tesseract
from app.vectorstore import get_embedding_model

cli = typer.Typer(
    name="multimodal-rag",
    help="Multimodal RAG Pipeline CLI (Unstructured + Azure OpenAI + ChromaDB)",
    add_completion=False,
)
console = Console()


@cli.command("check-env")
def check_env(
    test_api: bool = typer.Option(
        False, "--test-api", help="Also send test requests to Azure Chat and Embedding APIs."
    ),
) -> None:
    """Verify environment variables, Tesseract OCR, and optional Azure API connectivity."""
    settings = load_settings()
    status = validate_env(settings)

    table = Table(title="Environment Configuration")
    table.add_column("Variable", style="cyan")
    table.add_column("Status", style="bold")
    for key, ok in status.items():
        table.add_row(key, "[green]Loaded[/green]" if ok else "[red]Missing[/red]")
    table.add_row("CHROMA_PERSIST_DIRECTORY", settings.chroma_persist_directory)
    table.add_row("CHROMA_COLLECTION_NAME", settings.chroma_collection_name)
    console.print(table)

    try:
        version = configure_tesseract()
        console.print(f"[green]Tesseract OCR:[/green] {version}")
    except Exception as exc:
        console.print(f"[yellow]Tesseract OCR warning:[/yellow] {exc}")

    if test_api:
        try:
            llm = get_chat_llm(settings)
            resp = llm.invoke("Reply with 'OK' if you can read this.")
            console.print(f"[green]Azure Chat API:[/green] {resp.content}")
        except Exception as exc:
            console.print(f"[red]Azure Chat API failed:[/red] {exc}")

        try:
            emb = get_embedding_model(settings)
            vec = emb.embed_query("Testing Azure embedding model")
            console.print(f"[green]Azure Embedding API:[/green] {len(vec)} dimensions")
        except Exception as exc:
            console.print(f"[red]Azure Embedding API failed:[/red] {exc}")


@cli.command("ingest")
def ingest(
    pdf_path: str = typer.Argument(
        "docs/attention-is-all-you-need.pdf",
        help="Path to the PDF file to ingest.",
    ),
    persist_dir: Optional[str] = typer.Option(
        None,
        "--persist-dir",
        "-d",
        help="ChromaDB persistence directory (defaults to .env CHROMA_PERSIST_DIRECTORY).",
    ),
    export_json: Optional[str] = typer.Option(
        "chunks_export.json",
        "--export-json",
        "-o",
        help="Optional path to export processed chunks as JSON.",
    ),
) -> None:
    """Partition a PDF, summarize multimodal chunks, and store them in ChromaDB."""
    console.print(f"[bold cyan]Starting ingestion for:[/bold cyan] {pdf_path}")

    def on_progress(idx: int, total: int, content_data: dict) -> None:
        types = ", ".join(content_data["types"])
        console.print(
            f"  Chunk {idx}/{total} ({types}) - "
            f"tables: {len(content_data['tables'])}, images: {len(content_data['images'])}"
        )

    _, docs = run_complete_ingestion_pipeline(
        pdf_path=pdf_path,
        persist_directory=persist_dir,
        export_json_path=export_json,
        progress_callback=on_progress,
    )
    console.print(f"[bold green]Ingestion complete![/bold green] Stored {len(docs)} chunks.")


@cli.command("query")
def query_cmd(
    question: str = typer.Argument(..., help="Question to ask against the vector store."),
    persist_dir: Optional[str] = typer.Option(
        None,
        "--persist-dir",
        "-d",
        help="ChromaDB persistence directory.",
    ),
    top_k: int = typer.Option(3, "--top-k", "-k", help="Number of chunks to retrieve."),
    save_json: Optional[str] = typer.Option(
        None, "--save-json", help="Optional path to save query result and sources as JSON."
    ),
) -> None:
    """Ask a single question against the multimodal RAG vector store."""
    result = answer_question(query=question, persist_directory=persist_dir, k=top_k)

    console.print(Panel(Markdown(result["answer"]), title="Answer", border_style="green"))
    console.print(f"[dim]Retrieved {len(result['sources'])} source chunk(s).[/dim]")
    for idx, src in enumerate(result["sources"], start=1):
        console.print(
            f"  [cyan]Source {idx}:[/cyan] "
            f"tables={len(src['tables_html'])}, images={len(src['images_base64'])}, "
            f"chars={len(src['raw_text'])}"
        )

    if save_json:
        with open(save_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        console.print(f"[green]Saved result to {save_json}[/green]")


@cli.command("chat")
def chat(
    persist_dir: Optional[str] = typer.Option(
        None,
        "--persist-dir",
        "-d",
        help="ChromaDB persistence directory.",
    ),
    top_k: int = typer.Option(3, "--top-k", "-k", help="Number of chunks to retrieve."),
) -> None:
    """Start an interactive terminal Q&A session."""
    console.print(
        Panel(
            "Multimodal RAG Interactive Chat\nType your question or 'exit' / 'quit' to stop.",
            border_style="cyan",
        )
    )
    while True:
        try:
            question = console.input("\n[bold cyan]You:[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            console.print("[dim]Goodbye![/dim]")
            break

        try:
            result = answer_question(query=question, persist_directory=persist_dir, k=top_k)
            console.print(Panel(Markdown(result["answer"]), title="Assistant", border_style="green"))
        except Exception as exc:
            console.print(f"[red]Error:[/red] {exc}")


@cli.command("serve")
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host."),
    port: int = typer.Option(8000, "--port", "-p", help="Bind port."),
) -> None:
    """Launch the Multimodal RAG web server and UI."""
    console.print(f"[bold green]Starting server at[/bold green] http://{host}:{port}")
    uvicorn.run("app.server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    cli()
