"""
classifier.py — LLM-powered document classification and field extraction.

Uses LangChain LCEL with OllamaLLM (llama3.2) to classify documents as:
  Invoice, Resume, Bill, or Other — and extracts structured fields from each.
Results are saved to output.json.

Extracted fields per class:
  Invoice      : class, invoice_number, date, company, total_amount
  Resume       : class, name, email, phone, experience_years, skills
  Utility Bill : class, account_number, date, usage_kwh, amount_due
  Other        : class, summary
"""

import json
import re
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ── Prompt template for classification ─────────────────────────────────────────
CLASSIFY_PROMPT = PromptTemplate(
    input_variables=["text"],
    template=(
        "You are a document classifier. Analyze the document text and respond ONLY "
        "with a valid JSON object — no markdown, no explanation, no extra text.\n\n"
        "If the document is an Invoice, return exactly:\n"
        '{{\"class\": \"Invoice\", \"invoice_number\": \"...\", \"date\": \"...\", '
        '\"company\": \"...\", \"total_amount\": \"...\"}}\n\n'
        "If the document is a Resume, return exactly:\n"
        '{{\"class\": \"Resume\", \"name\": \"...\", \"email\": \"...\", '
        '\"phone\": \"...\", \"skills\": [\"...\"], \"experience_years\": \"...\"}}\n\n'
        "If the document is a Utility Bill, return exactly:\n"
        '{{\"class\": \"Bill\", \"account_number\": \"...\", \"date\": \"...\", '
        '\"usage_kwh\": \"...\", \"amount_due\": \"...\"}}\n\n'
        "Otherwise return exactly: {{\"class\": \"Other\", \"summary\": \"one line description\"}}\n\n"
        "Document text: {text}"
    )
)


def _strip_markdown_fences(raw: str) -> str:
    """
    Remove ```json ... ``` or ``` ... ``` code fences from LLM output
    so json.loads() can parse the raw JSON string cleanly.
    """
    # Remove opening fence: ```json or ```
    raw = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.IGNORECASE)
    # Remove closing fence: ```
    raw = re.sub(r"\s*```$", "", raw.strip())
    return raw.strip()


def classify_and_extract(
    documents: list[dict],
    model: str = "llama3.2",
    output_path: str = "output.json"
) -> dict:
    """
    Classify each document and extract structured fields using the local LLM.

    Args:
        documents:   List of dicts from ingestion.load_documents()
        model:       Ollama model name (default: "llama3.2")
        output_path: Where to write the final JSON results

    Returns:
        Dict keyed by filename, each value is the classified + extracted fields.
        Saves results to output.json on disk.
    """
    # ── Handle empty input gracefully ──────────────────────────────────────────
    if not documents:
        print("[Classifier] No documents to classify — writing empty output.json.")
        _save(output_path, {})
        return {}

    # ── Build LCEL chain: prompt | llm | output parser ─────────────────────────
    llm = OllamaLLM(model=model)
    chain = CLASSIFY_PROMPT | llm | StrOutputParser()

    master_results: dict = {}

    for doc in documents:
        filename = doc["filename"]
        text     = doc["text"]

        # Truncate very long documents to avoid exceeding context window
        # 3000 chars gives solid context without overloading the model
        text_snippet = text[:3000]

        print(f"[Classifier] Classifying: {filename} ...")

        try:
            # ── Invoke the LCEL chain ──────────────────────────────────────────
            raw_output = chain.invoke({"text": text_snippet})

            # ── Strip any markdown fences before parsing ───────────────────────
            clean_output = _strip_markdown_fences(raw_output)

            # ── Parse the JSON response ────────────────────────────────────────
            parsed = json.loads(clean_output)
            master_results[filename] = parsed
            print(f"[Classifier] [OK] {filename} -> class={parsed.get('class', 'unknown')}")

        except json.JSONDecodeError as e:
            # LLM returned malformed JSON — record gracefully
            error_msg = f"JSON parse error: {e} | Raw output: {raw_output[:200]}"
            print(f"[Classifier] [ERR] {filename} - {error_msg}")
            master_results[filename] = {
                "class": "Unclassifiable",
                "error": error_msg
            }

        except Exception as e:
            # Any other error (network, model unavailable, etc.)
            error_msg = str(e)
            print(f"[Classifier] [ERR] {filename} - Exception: {error_msg}")
            master_results[filename] = {
                "class": "Unclassifiable",
                "error": error_msg
            }

    # ── Persist results to output.json ─────────────────────────────────────────
    _save(output_path, master_results)
    print(f"[Classifier] Results saved to {output_path}")

    return master_results


def _save(output_path: str, data: dict) -> None:
    """Write dict to JSON file with pretty-print indentation."""
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
