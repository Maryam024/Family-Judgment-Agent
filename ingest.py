import os
import re
import json

import fitz  # PyMuPDF
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

JUDGMENTS_DIR = "data/judgments"
PROCESSED_DIR = "data/processed"
INDEX_DIR = "data/index"
CASES_JSON = "cases.json"

CHUNKS_PATH = os.path.join(PROCESSED_DIR, "chunks.json")
INDEX_PATH = os.path.join(INDEX_DIR, "faiss.index")

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 800   # characters per chunk
CHUNK_OVERLAP = 150

DEFAULT_METADATA = {
    "title": "Unknown title (metadata not provided)",
    "citation": "Unknown citation",
    "court": "Unknown court",
    "year": None,
    "category": "Other",
}


def load_case_metadata():
    if not os.path.exists(CASES_JSON):
        print(f"Warning: {CASES_JSON} not found. Using default metadata for all cases.")
        return {}

    with open(CASES_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    data.pop("_instructions", None)
    return data


def extract_text_from_pdf(pdf_path):
    text_parts = []
    with fitz.open(pdf_path) as doc:
        for page in doc:
            text_parts.append(page.get_text())
    return "\n".join(text_parts)


def clean_text(text):
    text = text.replace("\r", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    return "\n".join(lines)


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= text_len:
            break
        start = end - overlap

    return chunks


def build_chunk_records(pdf_filename, case_id, metadata, text_chunks):
    records = []
    for i, chunk in enumerate(text_chunks):
        records.append({
            "chunk_id": f"{case_id}-chunk-{i}",
            "case_id": case_id,
            "pdf_filename": pdf_filename,
            "title": metadata.get("title", DEFAULT_METADATA["title"]),
            "citation": metadata.get("citation", DEFAULT_METADATA["citation"]),
            "court": metadata.get("court", DEFAULT_METADATA["court"]),
            "year": metadata.get("year", DEFAULT_METADATA["year"]),
            "category": metadata.get("category", DEFAULT_METADATA["category"]),
            "text": chunk,
        })
    return records


def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(INDEX_DIR, exist_ok=True)

    pdf_files = sorted(
        f for f in os.listdir(JUDGMENTS_DIR) if f.lower().endswith(".pdf")
    )

    print(f"Found {len(pdf_files)} PDF(s) in {JUDGMENTS_DIR}")

    if not pdf_files:
        print("No PDFs found. Add judgment PDFs to data/judgments/ and rerun.")
        return

    case_metadata = load_case_metadata()
    all_chunks = []

    for pdf_filename in pdf_files:
        case_id = os.path.splitext(pdf_filename)[0]
        pdf_path = os.path.join(JUDGMENTS_DIR, pdf_filename)

        metadata = case_metadata.get(case_id, DEFAULT_METADATA)
        if case_id not in case_metadata:
            print(f"  Warning: no metadata for '{case_id}' in cases.json, using defaults.")

        try:
            raw_text = extract_text_from_pdf(pdf_path)
        except Exception as e:
            print(f"  Error reading {pdf_filename}: {e}")
            continue

        cleaned = clean_text(raw_text)
        if not cleaned:
            print(f"  Warning: no extractable text in {pdf_filename} (skipped).")
            continue

        text_chunks = chunk_text(cleaned)
        records = build_chunk_records(pdf_filename, case_id, metadata, text_chunks)
        all_chunks.extend(records)

        print(f"  Processed {pdf_filename}: {len(text_chunks)} chunk(s)")

    if not all_chunks:
        print("No chunks were created. Nothing to index.")
        return

    print(f"\nTotal chunks created: {len(all_chunks)}")

    print(f"Loading embedding model: {EMBEDDING_MODEL_NAME} ...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    texts = [c["text"] for c in all_chunks]
    print("Generating embeddings...")
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        normalize_embeddings=True,  # so we can use inner product as cosine similarity
    )
    embeddings = np.array(embeddings, dtype="float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    faiss.write_index(index, INDEX_PATH)

    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print("\nIndexing complete.")
    print(f"  Chunks saved to: {CHUNKS_PATH}")
    print(f"  FAISS index saved to: {INDEX_PATH}")
    print(f"  Vectors indexed: {index.ntotal} (dimension {dimension})")


if __name__ == "__main__":
    main()
