# Local AI Document Pipeline

A fully offline document intelligence system that ingests PDFs and text files, classifies them using a local LLM, extracts structured data, and supports semantic search and RAG — all running 100% locally with no paid APIs.

---

## What It Does

| Capability | Details |
| :--- | :--- |
| **Document Ingestion** | Reads `.pdf` and `.txt` files from the `data/` folder |
| **Classification** | LLM classifies each file: Invoice, Resume, Utility Bill, or Other |
| **Data Extraction** | Pulls structured fields per document type (see schema below) |
| **Semantic Search** | FAISS vector index for meaning-based search across all documents |
| **RAG Q&A** | Ask natural-language questions answered from document context |
| **Web Dashboard** | Optional browser UI for upload, search, and Q&A |

---

## Tech Stack

| Component | Library |
| :--- | :--- |
| Web framework | `FastAPI` + `uvicorn` |
| PDF extraction | `pdfplumber` |
| LLM (local) | `llama3.2` via `Ollama` + `langchain-ollama` |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Vector index | `faiss-cpu` |

---

## Project Structure

```
local-ai-document-pipeline/
├── main.py                  # FastAPI server and pipeline orchestrator
├── generate_output.py       # Standalone script to produce output.json
├── requirements.txt
├── output.json              # Generated classification results
├── data/                    # Place input PDF/TXT files here
├── src/
│   ├── ingestion.py         # PDF + TXT text extraction and cleaning
│   ├── classifier.py        # LLM classification and field extraction
│   └── search_engine.py     # FAISS indexing, semantic search, RAG
└── frontend/
    ├── index.html
    ├── style.css
    └── app.js
```

---

## Prerequisites

1. **Python 3.10+**
2. **Ollama** installed and running — [https://ollama.com](https://ollama.com)
3. Pull the model:
   ```bash
   ollama pull llama3.2
   ```

---

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv venv

# Windows
.\venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Running the Pipeline

### Option A — Generate output.json only (CLI)
```bash
python generate_output.py
```
Processes all files in `data/`, classifies them, and writes `output.json`.

### Option B — Full web server + dashboard
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```
Then open: [http://localhost:8000](http://localhost:8000)

---

## Adding Documents

- Drop `.pdf` or `.txt` files into the `data/` folder before running, **or**
- Upload them via the web UI — the pipeline re-classifies and re-indexes automatically.

---

## Extraction Schema

| Document Type | Extracted Fields |
| :--- | :--- |
| **Invoice** | `invoice_number`, `date`, `company`, `total_amount` |
| **Resume** | `name`, `email`, `phone`, `experience_years`, `skills` |
| **Utility Bill** | `account_number`, `date`, `usage_kwh`, `amount_due` |
| **Other** | `summary` |

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/status` | Health check — model name, doc count, index state |
| `POST` | `/api/upload` | Upload a `.pdf` or `.txt` file |
| `GET` | `/api/results` | Fetch all classification results from `output.json` |
| `POST` | `/api/search` | Semantic search — `{"query": "..."}` |
| `POST` | `/api/rag` | Ask AI a question — `{"question": "..."}` |
