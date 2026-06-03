"""
generate_output.py — Standalone pipeline runner.

Processes every PDF/TXT in data/, classifies each document with the local LLM,
and writes the structured results to output.json.

Usage:
    python generate_output.py

Requirements:
    - Ollama must be running with llama3.2 pulled (ollama pull llama3.2)
    - Run from the project root (same directory as main.py)
"""

import json
import sys
import os

# Ensure src/ is on the path when running from project root
sys.path.insert(0, os.path.dirname(__file__))

from src.ingestion import load_documents
from src.classifier import classify_and_extract

DATA_DIR    = "data"
OUTPUT_JSON = "output.json"


def main():
    print("=" * 60)
    print("  Local AI Document Pipeline — Output Generator")
    print("=" * 60)

    # ── Step 1: Ingest all documents ───────────────────────────────
    print(f"\n[Step 1] Scanning '{DATA_DIR}/' for PDF and TXT files...")
    documents = load_documents(DATA_DIR)

    if not documents:
        print(f"\n[ERROR] No supported documents found in '{DATA_DIR}/'.")
        print("        Place .pdf or .txt files there and re-run.")
        sys.exit(1)

    print(f"\n[Step 1] [OK] Loaded {len(documents)} document(s):\n")
    for doc in documents:
        print(f"           - {doc['filename']}  ({doc['type'].upper()}, {len(doc['text'])} chars)")

    # ── Step 2: Classify & extract structured fields ────────────────
    print(f"\n[Step 2] Classifying documents with llama3.2 via Ollama...")
    print("         (This may take a minute — LLM runs locally)\n")

    results = classify_and_extract(documents, output_path=OUTPUT_JSON)

    # ── Step 3: Pretty-print summary ───────────────────────────────
    print(f"\n[Step 3] Classification complete. Summary:\n")
    counts = {}
    for filename, data in results.items():
        cls = data.get("class", "Unknown")
        counts[cls] = counts.get(cls, 0) + 1
        print(f"         {filename:<35} → {cls}")

    print(f"\n[Summary] Document breakdown:")
    for cls, count in sorted(counts.items()):
        print(f"          {cls:<20}: {count}")

    print(f"\n[Done] Results saved to → {os.path.abspath(OUTPUT_JSON)}\n")

    # ── Print full JSON to console as well ─────────────────────────
    print("=" * 60)
    print("  output.json contents:")
    print("=" * 60)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
