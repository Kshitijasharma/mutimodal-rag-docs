# Multimodal RAG Application

This folder converts `multi_modal_rag.ipynb` into a modular Python application with both a CLI and a web UI.

## Structure

- `config.py`: Loads `.env` configuration (Azure OpenAI chat/embedding credentials, ChromaDB path, Tesseract path, chunking defaults).
- `ingestion.py`: PDF partitioning via `unstructured` (`hi_res`), title-based chunking, table/image extraction, and GPT-4o multimodal summarization.
- `vectorstore.py`: ChromaDB creation, loading, and similarity retrieval using Azure OpenAI embeddings.
- `generation.py`: Multimodal answer generation (`generate_final_answer`) and end-to-end orchestration (`run_complete_ingestion_pipeline`, `answer_question`).
- `cli.py`: Typer + Rich CLI (`check-env`, `ingest`, `query`, `chat`, `serve`).
- `server.py` & `static/index.html`: Lightweight ASGI web server and browser UI.

## Usage (from repository root)

### 1. Check Environment & APIs
```powershell
.\.venv\Scripts\python.exe -m app.cli check-env --test-api
```

### 2. Ingest a PDF
```powershell
.\.venv\Scripts\python.exe -m app.cli ingest docs/attention-is-all-you-need.pdf --persist-dir dbv2/chroma_db
```

### 3. Query or Interactive Chat
```powershell
.\.venv\Scripts\python.exe -m app.cli query "What are the two main components of the Transformer architecture?" -d dbv2/chroma_db
.\.venv\Scripts\python.exe -m app.cli chat -d dbv2/chroma_db
```

### 4. Start the Web UI
```powershell
.\.venv\Scripts\python.exe -m app.cli serve --host 127.0.0.1 --port 8000
```
Then open http://127.0.0.1:8000 in your browser.
