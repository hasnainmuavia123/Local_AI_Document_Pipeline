"""
main.py — FastAPI server and pipeline orchestrator.

Startup sequence:
  1. Create data/ and output.json if missing
  2. Ingest all documents from data/
  3. Classify documents + build FAISS index (skipped if data/ is empty)

Endpoints:
  POST /api/upload  — upload a PDF or TXT file
  GET  /api/results — retrieve all classification results
  POST /api/search  — semantic search
  POST /api/rag     — AI question answering
  GET  /api/status  — health check
  GET  /           — serves frontend (index.html)
"""

import json
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.classifier import classify_and_extract
from src.ingestion import load_documents
from src.search_engine import SemanticSearchEngine

# ── Module-level globals (populated on startup and after uploads) ───────────────
documents: list[dict]        = []
results:   dict              = {}
search_engine: SemanticSearchEngine = SemanticSearchEngine()

OUTPUT_JSON = "output.json"
DATA_DIR    = "data"


# ── Request body models ─────────────────────────────────────────────────────────

class SearchRequest(BaseModel):
    query: str

class RAGRequest(BaseModel):
    question: str


# ── Startup / shutdown lifespan ─────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs once on startup:
      - Ensures data/ directory exists
      - Ensures output.json exists (writes {} if missing)
      - Loads and processes all documents already in data/
    """
    global documents, results, search_engine

    # 1. Create data/ directory if it does not exist
    os.makedirs(DATA_DIR, exist_ok=True)
    print(f"[Startup] data/ directory ensured at: {os.path.abspath(DATA_DIR)}")

    # 2. Ensure output.json exists
    if not os.path.exists(OUTPUT_JSON):
        with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
            json.dump({}, f)
        print(f"[Startup] Created empty {OUTPUT_JSON}")

    # 3. Ingest documents from data/
    documents = load_documents(DATA_DIR)

    if documents:
        # 4a. Classify all documents and save to output.json
        results = classify_and_extract(documents, output_path=OUTPUT_JSON)

        # 4b. Build semantic search index
        search_engine.build_index(documents)
    else:
        # 5. Gracefully skip processing if data/ is empty
        print("[Startup] No documents in data/ yet — skipping classification & indexing.")
        results = {}

    print(f"[Startup] Pipeline ready — {len(documents)} documents loaded")

    yield  # Application runs here

    # (No teardown needed for this application)


# ── FastAPI app ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Local AI Document Pipeline",
    description="100% offline document intelligence powered by Ollama + LangChain + FAISS",
    version="1.0.0",
    lifespan=lifespan
)

# ── CORS — allow all origins, methods, headers (dev-friendly) ──────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Helper: re-run full pipeline after a new file is uploaded ──────────────────

def _rebuild_pipeline() -> None:
    """Re-ingest all files, re-classify, and rebuild the FAISS index."""
    global documents, results, search_engine
    documents     = load_documents(DATA_DIR)
    results       = classify_and_extract(documents, output_path=OUTPUT_JSON)
    search_engine.build_index(documents)


# ── ENDPOINT: POST /api/upload ──────────────────────────────────────────────────

@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)) -> JSONResponse:
    """
    Accept a PDF or TXT upload, save it to data/, then re-run the full pipeline.

    Returns:
        {"status": "ok", "filename": str, "classification": dict}
    """
    # Validate file extension
    allowed = {".pdf", ".txt"}
    ext = os.path.splitext(file.filename or "")[-1].lower()

    if ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Only .pdf and .txt are accepted."
        )

    # Save the uploaded file to data/
    save_path = os.path.join(DATA_DIR, file.filename)
    contents  = await file.read()

    with open(save_path, "wb") as f:
        f.write(contents)

    print(f"[Upload] Saved: {file.filename} ({len(contents)} bytes)")

    # Re-run full pipeline with the new file included
    _rebuild_pipeline()

    # Return the classification result for the uploaded file
    classification = results.get(file.filename, {})

    return JSONResponse({
        "status":         "ok",
        "filename":       file.filename,
        "classification": classification
    })


# ── ENDPOINT: GET /api/results ──────────────────────────────────────────────────

@app.get("/api/results")
async def get_results() -> Any:
    """
    Read and return the full output.json classification results from disk.

    Returns:
        Full JSON content, or a message if no documents have been processed.
    """
    try:
        with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        data = {}

    # Return informative message when no documents exist yet
    if not data:
        return JSONResponse({"message": "No documents processed yet"})

    return JSONResponse(data)


# ── ENDPOINT: POST /api/search ──────────────────────────────────────────────────

@app.post("/api/search")
async def semantic_search(body: SearchRequest) -> JSONResponse:
    """
    Perform semantic similarity search over indexed document chunks.

    Body: {"query": str}
    Returns: {"results": [{"chunk": str, "filename": str, "score": float}]}
    """
    search_results = search_engine.search(body.query)
    return JSONResponse({"results": search_results})


# ── ENDPOINT: POST /api/rag ─────────────────────────────────────────────────────

@app.post("/api/rag")
async def rag_endpoint(body: RAGRequest) -> JSONResponse:
    """
    Answer a natural-language question using document context (RAG).

    Body: {"question": str}
    Returns: {"answer": str, "sources": [str]}
    """
    answer_data = search_engine.rag_answer(body.question)
    return JSONResponse(answer_data)


# ── ENDPOINT: GET /api/status ───────────────────────────────────────────────────

@app.get("/api/status")
async def get_status() -> JSONResponse:
    """
    Health check and pipeline state summary.

    Returns:
        {"documents_loaded": int, "index_built": bool, "model": str, "status": str}
    """
    return JSONResponse({
        "documents_loaded": len(documents),
        "index_built":      search_engine.index is not None,
        "model":            "llama3.2",
        "status":           "online"
    })


# ── Serve frontend static files ─────────────────────────────────────────────────
# This MUST come last — it catches all unmatched routes and serves index.html
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")


# ── Dev entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
