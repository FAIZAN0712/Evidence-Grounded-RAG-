# ============================================================
# FILE: src/retrieve.py
# PURPOSE: Given a user query, find the most relevant chunks
#          from the FAISS vector index
# ============================================================

import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Paths to saved index and chunk map
FAISS_INDEX_FILE = "embeddings/faiss_index.bin"
CHUNKS_MAP_FILE  = "embeddings/chunks_map.json"

# Same model used during embedding — MUST match
MODEL_NAME = "all-MiniLM-L6-v2"

# How many top results to retrieve
TOP_K = 5

# ⚠️ Similarity threshold:
# FAISS returns L2 distance (lower = more similar)
# If the best match score > this threshold → "No answer found"
# Tune this based on your dataset (0.8–1.5 is a good range)
SIMILARITY_THRESHOLD = 1.8


# Load model and index once (not every query)
_model = None
_index = None
_chunks = None


def load_resources():
    """
    Load the embedding model, FAISS index, and chunk metadata.
    This is cached so it only loads once per session.
    """
    global _model, _index, _chunks

    if _model is None:
        print("🔄 Loading embedding model...")
        _model = SentenceTransformer(MODEL_NAME)

    if _index is None:
        print("🔄 Loading FAISS index...")
        _index = faiss.read_index(FAISS_INDEX_FILE)

    if _chunks is None:
        print("🔄 Loading chunk metadata...")
        with open(CHUNKS_MAP_FILE, "r", encoding="utf-8") as f:
            _chunks = json.load(f)

    return _model, _index, _chunks


def invalidate_cache():
    """
    Force load_resources() to reload the FAISS index and chunk map
    from disk on the next call. Call this right after new chunks are
    added to the index (e.g. via the /upload endpoint) so queries
    reflect newly uploaded PDFs without restarting the server.
    Note: the embedding model itself is NOT reloaded (it never changes).
    """
    global _index, _chunks
    _index = None
    _chunks = None


def retrieve(query, top_k=TOP_K):
    """
    Main retrieval function.

    Steps:
    1. Convert user query → embedding vector
    2. Search FAISS for top_k nearest chunks
    3. Filter by similarity threshold
    4. Return list of result dicts

    Returns:
        List of dicts, each with:
        - "chunk_id"    : unique ID of the chunk
        - "paper_name"  : which paper this came from
        - "text"        : the chunk text
        - "score"       : L2 distance (lower = better match)

    Returns empty list if no relevant chunks found.
    """
    model, index, chunks = load_resources()

    # Step 1: Embed the query
    query_embedding = model.encode([query], convert_to_numpy=True)
    # Shape: (1, 384)

    # Step 2: Search FAISS
    # distances: L2 distances to each result
    # indices: positions in the chunks list
    distances, indices = index.search(query_embedding, top_k)

    results = []

    for dist, idx in zip(distances[0], indices[0]):
        # FAISS returns -1 for missing results (edge case)
        if idx == -1:
            continue

        # Step 3: Filter by threshold
        if dist > SIMILARITY_THRESHOLD:
            # Score too high = too dissimilar = irrelevant
            continue

        chunk = chunks[idx]
        results.append({
            "chunk_id"  : chunk["chunk_id"],
            "paper_name": chunk["paper_name"],
            "text"      : chunk["text"],
            "score"     : round(float(dist), 4)
        })

    return results


def format_retrieved_chunks(results):
    """
    Format retrieved chunks into a readable context string
    for the LLM prompt.
    """
    if not results:
        return None

    formatted = ""
    for i, res in enumerate(results):
        formatted += f"\n[{res['paper_name']} | {res['chunk_id']}]\n"
        formatted += res["text"] + "\n"
        formatted += "-" * 60 + "\n"

    return formatted


# Quick test
if __name__ == "__main__":
    test_query = "What is attention mechanism in transformers?"
    print(f"\n🔍 Query: {test_query}\n")

    results = retrieve(test_query)

    if not results:
        print("❌ No relevant chunks found (score above threshold).")
    else:
        for r in results:
            print(f"📄 Paper : {r['paper_name']}")
            print(f"🔑 Chunk : {r['chunk_id']}")
            print(f"📊 Score : {r['score']} (lower = better)")
            print(f"📝 Text  : {r['text'][:200]}...")
            print("-" * 60)
