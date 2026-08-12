import os
import json

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

PROCESSED_DIR = "data/processed"
INDEX_DIR = "data/index"
CHUNKS_PATH = os.path.join(PROCESSED_DIR, "chunks.json")
INDEX_PATH = os.path.join(INDEX_DIR, "faiss.index")

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EXCERPT_MAX_CHARS = 350

_model = None


def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def _load_index_and_chunks():
    if not os.path.exists(INDEX_PATH):
        raise FileNotFoundError(
            f"FAISS index not found at '{INDEX_PATH}'. Run 'python ingest.py' first."
        )
    if not os.path.exists(CHUNKS_PATH):
        raise FileNotFoundError(
            f"Chunks file not found at '{CHUNKS_PATH}'. Run 'python ingest.py' first."
        )
    index = faiss.read_index(INDEX_PATH)
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    return index, chunks


def _make_excerpt(text):
    text = text.strip()
    if len(text) <= EXCERPT_MAX_CHARS:
        return text
    return text[:EXCERPT_MAX_CHARS].rsplit(" ", 1)[0] + "..."


def retrieve(query, top_k=5, source_type=None):
    index, chunks = _load_index_and_chunks()

    if index.ntotal == 0 or not chunks:
        return []

    model = _get_model()
    query_vector = model.encode([query], normalize_embeddings=True)
    query_vector = np.array(query_vector, dtype="float32")

    fetch_k = top_k * 4 if source_type else top_k
    fetch_k = min(fetch_k, index.ntotal)
    scores, indices = index.search(query_vector, fetch_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(chunks):
            continue
        chunk = chunks[idx]
        if source_type and chunk.get("source_type") != source_type:
            continue
        results.append({
            "case_id": chunk.get("case_id"),
            "title": chunk.get("title"),
            "citation": chunk.get("citation"),
            "court": chunk.get("court"),
            "year": chunk.get("year"),
            "category": chunk.get("category"),
            "source_type": chunk.get("source_type", "judgment"),
            "relevance_score": round(float(score), 4),
            "excerpt": _make_excerpt(chunk.get("text", "")),
        })
        if len(results) >= top_k:
            break

    return results


def get_corpus_breakdown():
    if not os.path.exists(CHUNKS_PATH):
        return {}
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    breakdown = {}
    seen_cases = {}
    for c in chunks:
        st = c.get("source_type", "judgment")
        cid = c.get("case_id")
        breakdown.setdefault(st, {"chunks": 0, "cases": set()})
        breakdown[st]["chunks"] += 1
        breakdown[st]["cases"].add(cid)
    return {k: {"chunks": v["chunks"], "cases": len(v["cases"])} for k, v in breakdown.items()}


if __name__ == "__main__":
    try:
        sample_query = "khula wife seeking dissolution of marriage on grounds of incompatibility"
        print(f"Query: {sample_query}\n")
        hits = retrieve(sample_query, top_k=5)
        if not hits:
            print("No results. Have you run 'python ingest.py' with at least one PDF?")
        for i, hit in enumerate(hits, start=1):
            print(f"{i}. [{hit['relevance_score']}] [{hit['source_type']}] {hit['title']} ({hit['citation']}) - {hit['court']}, {hit['year']}")
            print(f"   Excerpt: {hit['excerpt']}\n")
    except FileNotFoundError as e:
        print(f"Error: {e}")