"""
ingestion.py — Document loading and text extraction module.

Supports PDF (via pdfplumber) and plain TXT files.
Cleans extracted text before returning structured results.
"""

import os
import re
import pdfplumber


def load_documents(data_dir: str) -> list[dict]:
    """
    Scan the given directory for .pdf and .txt files, extract their text,
    clean it, and return a list of document dicts.

    Args:
        data_dir: Path to the directory containing source documents.

    Returns:
        List of dicts: [{"filename": str, "text": str, "type": "pdf"|"txt"}]
        Returns [] if directory is empty or contains no supported files.
    """
    documents = []

    # Ensure the data directory exists before scanning
    if not os.path.isdir(data_dir):
        print(f"[Ingestion] Directory '{data_dir}' not found — returning empty list.")
        return []

    # Iterate over every file in the data directory
    for filename in os.listdir(data_dir):
        filepath = os.path.join(data_dir, filename)

        # ── PDF extraction ──────────────────────────────────────────────────
        if filename.lower().endswith(".pdf"):
            try:
                raw_text = ""
                with pdfplumber.open(filepath) as pdf:
                    for page in pdf.pages:
                        page_text = page.extract_text()
                        if page_text:
                            raw_text += page_text + "\n"

                cleaned = _clean_text(raw_text)
                documents.append({
                    "filename": filename,
                    "text": cleaned,
                    "type": "pdf"
                })
                print(f"[Ingestion] Loaded PDF: {filename} ({len(cleaned)} chars)")

            except Exception as e:
                print(f"[Ingestion] ERROR reading PDF '{filename}': {e}")

        # ── TXT extraction ──────────────────────────────────────────────────
        elif filename.lower().endswith(".txt"):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    raw_text = f.read()

                cleaned = _clean_text(raw_text)
                documents.append({
                    "filename": filename,
                    "text": cleaned,
                    "type": "txt"
                })
                print(f"[Ingestion] Loaded TXT: {filename} ({len(cleaned)} chars)")

            except Exception as e:
                print(f"[Ingestion] ERROR reading TXT '{filename}': {e}")

        # ── Unsupported file types (silently skipped) ──────────────────────
        else:
            pass  # Only PDF and TXT are processed

    if not documents:
        print("[Ingestion] No supported documents found in data/ — returning empty list.")

    return documents


def _clean_text(text: str) -> str:
    """
    Apply regex-based cleaning to raw extracted text:
      1. Remove decorative divider lines (-----, _____, =====)
      2. Collapse multiple whitespace / newlines into a single space
      3. Strip leading/trailing whitespace
    """
    # Remove decorative dividers (lines made of -, _, or = chars)
    text = re.sub(r"[-_=]{4,}", " ", text)

    # Collapse any sequence of whitespace (including newlines) into one space
    text = re.sub(r"\s+", " ", text)

    # Strip edges
    text = text.strip()

    return text
