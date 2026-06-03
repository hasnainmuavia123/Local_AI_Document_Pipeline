"""
search_engine.py — Semantic search + Retrieval-Augmented Generation (RAG).

Uses sentence-transformers + FAISS for vector search,
and LangChain LCEL + OllamaLLM for AI-powered question answering.
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ── RAG prompt template ─────────────────────────────────────────────────────────
RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=(
        "Answer the question using ONLY the context below.\n"
        "If the answer is not present, say exactly:\n"
        "'I cannot find this information in the loaded documents.'\n"
        "Do not make up information.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    )
)


class SemanticSearchEngine:
    """
    End-to-end semantic search and RAG engine.

    Pipeline:
      1. build_index()  — chunk documents → embed → FAISS index
      2. search()       — query → embed → nearest-neighbour lookup
      3. rag_answer()   — search context → LLM answer via LCEL chain
    """

    def __init__(self):
        # Load the lightweight, fast embedding model (runs entirely locally)
        print("[SearchEngine] Loading SentenceTransformer model 'all-MiniLM-L6-v2' ...")
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")

        # FAISS index (None until build_index is called)
        self.index: faiss.IndexFlatL2 | None = None

        # Parallel list of chunk metadata, aligned with FAISS index rows
        self.chunks: list[dict] = []

        print("[SearchEngine] Ready.")

    # ── Index building ──────────────────────────────────────────────────────────

    def build_index(self, documents: list[dict]) -> None:
        """
        Chunk all documents, generate embeddings, and build a FAISS index.

        Chunking strategy:
          - Chunk size:    400 characters
          - Overlap:        50 characters

        Args:
            documents: List of dicts with "filename" and "text" keys.
        """
        # Reset any existing index
        self.index = None
        self.chunks = []

        if not documents:
            print("[SearchEngine] No documents to index.")
            return

        # ── Chunk every document ────────────────────────────────────────────────
        chunk_size = 400
        overlap    = 50

        for doc in documents:
            text     = doc["text"]
            filename = doc["filename"]
            start    = 0

            while start < len(text):
                end   = start + chunk_size
                chunk = text[start:end]

                if chunk.strip():  # skip whitespace-only chunks
                    self.chunks.append({"chunk": chunk, "filename": filename})

                start += chunk_size - overlap  # slide window with overlap

        if not self.chunks:
            print("[SearchEngine] No chunks generated — index not built.")
            return

        # ── Generate embeddings for all chunks ──────────────────────────────────
        print(f"[SearchEngine] Embedding {len(self.chunks)} chunks ...")
        texts = [c["chunk"] for c in self.chunks]
        embeddings = self.embedder.encode(texts, show_progress_bar=False)

        # FAISS requires float32 numpy arrays
        vectors = np.array(embeddings, dtype=np.float32)

        # ── Build FAISS L2 index ─────────────────────────────────────────────────
        dimension = vectors.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(vectors)

        print(
            f"[SearchEngine] FAISS index built with {len(self.chunks)} chunks "
            f"from {len(documents)} documents"
        )

    # ── Semantic search ─────────────────────────────────────────────────────────

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """
        Find the top_k most semantically similar chunks to the query.

        Args:
            query:  Natural language search string.
            top_k:  Number of results to return (default: 3).

        Returns:
            List of dicts: [{"chunk": str, "filename": str, "score": float}]
            Returns [] if no index has been built yet.
        """
        if self.index is None:
            return []

        # Embed the query into the same vector space as the chunks
        query_vector = self.embedder.encode([query], show_progress_bar=False)
        query_vector = np.array(query_vector, dtype=np.float32)

        # FAISS nearest-neighbour search (L2 distance, lower = more similar)
        distances, indices = self.index.search(query_vector, top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue  # FAISS returns -1 when fewer results exist than top_k
            results.append({
                "chunk":    self.chunks[idx]["chunk"],
                "filename": self.chunks[idx]["filename"],
                "score":    float(dist)   # L2 distance (lower = more relevant)
            })

        return results

    # ── RAG question answering ──────────────────────────────────────────────────

    def rag_answer(self, query: str, model: str = "llama3.2") -> dict:
        """
        Retrieve relevant chunks and synthesize an answer using the local LLM.

        Args:
            query:  Question to answer using document context.
            model:  Ollama model name (default: "llama3.2").

        Returns:
            Dict: {"answer": str, "sources": [unique filenames]}
        """
        # ── Guard: no documents loaded ──────────────────────────────────────────
        if self.index is None:
            return {
                "answer": "No documents loaded yet. Please upload files first.",
                "sources": []
            }

        # ── Retrieve top-3 context chunks ───────────────────────────────────────
        top_chunks = self.search(query, top_k=3)

        if not top_chunks:
            return {
                "answer": "I cannot find this information in the loaded documents.",
                "sources": []
            }

        # ── Build context string from retrieved chunks ───────────────────────────
        context = "\n\n".join(c["chunk"] for c in top_chunks)

        # ── Deduplicate source filenames (preserve order) ────────────────────────
        seen = set()
        sources = []
        for c in top_chunks:
            if c["filename"] not in seen:
                seen.add(c["filename"])
                sources.append(c["filename"])

        # ── Build LCEL chain: prompt | llm | output parser ──────────────────────
        llm   = OllamaLLM(model=model)
        chain = RAG_PROMPT | llm | StrOutputParser()

        print(f"[SearchEngine] Running RAG for query: '{query[:60]}...' ")
        answer = chain.invoke({"context": context, "question": query})

        return {
            "answer":  answer.strip(),
            "sources": sources
        }
