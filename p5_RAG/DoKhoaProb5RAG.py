#!/usr/bin/env python3
"""CPSC 476 Final Exam, Problem 5: local PDF retrieval-augmented generation."""

from pathlib import Path
import sys

import chromadb
import ollama
from pypdf import PdfReader

PDF_PATH = Path(__file__).resolve().parent / "syllabus.pdf"
LLM_MODEL = "qwen2.5:1.5b"
EMBEDDING_MODEL = "nomic-embed-text"
CHUNK_WORDS = 240
OVERLAP_WORDS = 50
TOP_K = 4

QUESTIONS = [
    "Who is the instructor of CPSC 476 Edge AI?",
    "What is the late homework policy in the CPSC 476 Edge AI syllabus?",
]


def read_and_chunk_pdf(pdf_path):
    """Extract page text, then create overlapping, page-aware word chunks."""
    reader = PdfReader(pdf_path)
    chunks = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        words = text.split()
        start = 0
        while start < len(words):
            end = min(start + CHUNK_WORDS, len(words))
            chunks.append({
                "text": " ".join(words[start:end]),
                "page": page_number,
            })
            if end == len(words):
                break
            start += CHUNK_WORDS - OVERLAP_WORDS
    if not chunks:
        raise ValueError("No extractable text found in the PDF.")
    print(f"Extracted {len(reader.pages)} pages into {len(chunks)} chunks.")
    return chunks


def embed_texts(ollama_client, texts, *, is_query=False):
    """Generate vectors with the required Ollama embedding model."""
    prefix = "search_query: " if is_query else "search_document: "
    response = ollama_client.embed(
        model=EMBEDDING_MODEL,
        input=[prefix + text for text in texts],
    )
    return response.embeddings


def build_vector_store(ollama_client, chunks):
    """Embed document chunks and index them with ChromaDB."""
    db = chromadb.Client()
    collection = db.create_collection(
        name="cpsc476_syllabus",
        embedding_function=None,
    )

    # Batch inputs so the embedding service handles a bounded workload.
    batch_size = 16
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        texts = [chunk["text"] for chunk in batch]
        vectors = embed_texts(ollama_client, texts)
        collection.add(
            ids=[f"chunk-{start + index}" for index in range(len(batch))],
            documents=texts,
            embeddings=vectors,
            metadatas=[{"page": chunk["page"]} for chunk in batch],
        )
        if start == 0:
            print(f"Embedding dimension: {len(vectors[0])}")
        print(f"Indexed {start + len(batch)}/{len(chunks)} chunks")

    print(f"ChromaDB records: {collection.count()}")
    return collection


def answer_question(ollama_client, collection, question):
    """Retrieve supporting text, then generate an answer using that context."""
    print("\n" + "=" * 72)
    print(f"QUESTION: {question}")

    query_vector = embed_texts(ollama_client, [question], is_query=True)[0]
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(TOP_K, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []
    print("\nRetrieved syllabus passages:")
    for rank, (document, metadata, distance) in enumerate(
        zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ),
        start=1,
    ):
        page = metadata["page"]
        print(f"\n[{rank}] PDF page {page} | distance: {distance:.4f}")
        print(document)
        retrieved.append(f"[PDF page {page}]\n{document}")

    context = "\n\n".join(retrieved)
    prompt = (
        "Answer the question using only the supplied course syllabus passages. "
        "State the answer clearly and include the supporting PDF page number. "
        "If there is a late homework policy, preserve its exact conditions and "
        "do not confuse it with other penalties. If the context does not "
        "support an answer, state that explicitly.\n\n"
        f"SYLLABUS PASSAGES:\n{context}\n\n"
        f"QUESTION: {question}"
    )

    # This is inference, not fine-tuning: the retrieved passages augment the prompt.
    response = ollama_client.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0, "num_ctx": 4096, "num_predict": 250},
    )
    answer = response.message.content
    print("\nRAG ANSWER:")
    print(answer)
    return answer


def main():
    if not PDF_PATH.is_file():
        raise FileNotFoundError(f"Place syllabus.pdf beside this script: {PDF_PATH}")

    print("CPSC 476 Edge AI: Problem 5 — Local RAG")
    print(f"PDF: {PDF_PATH.name}")
    print(f"LLM: {LLM_MODEL}")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print("Vector store: ChromaDB (in-memory)\n")

    ollama_client = ollama.Client(host="http://localhost:11434")
    chunks = read_and_chunk_pdf(PDF_PATH)
    collection = build_vector_store(ollama_client, chunks)

    for question in QUESTIONS:
        answer_question(ollama_client, collection, question)

    print("\nCompleted both required syllabus questions.")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, ConnectionError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
