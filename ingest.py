import os
import re
import json

import fitz
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

JUDGMENTS_DIR = "data/judgments"
LEGAL_SOURCES_DIR = "data/legal_sources"
GUIDELINES_DIR = "data/writing_guidelines"
PROCESSED_DIR = "data/processed"
INDEX_DIR = "data/index"

CASES_JSON = "cases.json"
LEGAL_SOURCES_JSON = "data/legal_sources.json"
GUIDELINES_JSON = "data/writing_guidelines.json"

CHUNKS_PATH = os.path.join(PROCESSED_DIR, "chunks.json")
INDEX_PATH = os.path.join(INDEX_DIR, "faiss.index")

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

DEFAULT_METADATA = {
    "title": "Unknown title (metadata not provided)",
    "citation": "Unknown citation",
    "court": "Unknown court",
    "year": None,
    "category": "Other",
    "source_type": "judgment",
}

SOURCE_DIRS = [
    (JUDGMENTS_DIR, CASES_JSON, "judgment"),
    (LEGAL_SOURCES_DIR, LEGAL_SOURCES_JSON, "statute"),
    (GUIDELINES_DIR, GUIDELINES_JSON, "guideline"),
]


def load_metadata(json_path):
    if not os.path.exists(json_path):
        return {}
    with open(json_path, "r", encoding="utf-8") as f:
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


def build_chunk_records(pdf_filename, case_id, metadata, text_chunks, default_source_type):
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
            "source_type": metadata.get("source_type", default_source_type),
            "text": chunk,
        })
    return records


def process_directory(source_dir, metadata_json, default_source_type):
    if not os.path.isdir(source_dir):
        return []

    pdf_files = sorted(f for f in os.listdir(source_dir) if f.lower().endswith(".pdf"))
    if not pdf_files:
        return []

    case_metadata = load_metadata(metadata_json)
    all_chunks = []

    for pdf_filename in pdf_files:
        case_id = os.path.splitext(pdf_filename)[0]
        pdf_path = os.path.join(source_dir, pdf_filename)
        metadata = case_metadata.get(case_id, {})
        if not metadata:
            print(f"  Warning: no metadata for '{case_id}' in {metadata_json}, using defaults.")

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
        records = build_chunk_records(pdf_filename, case_id, metadata, text_chunks, default_source_type)
        all_chunks.extend(records)
        print(f"  [{default_source_type}] {pdf_filename}: {len(text_chunks)} chunk(s)")

    return all_chunks


def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(INDEX_DIR, exist_ok=True)

    all_chunks = []
    type_counts = {}

    for source_dir, metadata_json, source_type in SOURCE_DIRS:
        print(f"\nProcessing {source_type}s from '{source_dir}' ...")
        chunks = process_directory(source_dir, metadata_json, source_type)
        all_chunks.extend(chunks)
        type_counts[source_type] = len(chunks)

    if not all_chunks:
        print("\nNo chunks were created. Nothing to index.")
        return

    print(f"\nTotal chunks: {len(all_chunks)}")
    for t, c in type_counts.items():
        print(f"  {t}: {c} chunk(s)")

    print(f"\nLoading embedding model: {EMBEDDING_MODEL_NAME} ...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    texts = [c["text"] for c in all_chunks]
    print("Generating embeddings...")
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        normalize_embeddings=True,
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