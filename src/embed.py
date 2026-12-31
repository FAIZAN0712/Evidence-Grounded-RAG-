# ============================================================
# FILE: src/embed.py
# PURPOSE: Convert text chunks into vector embeddings using
#          sentence-transformers, then store in FAISS index
# ============================================================

import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from tqdm import tqdm  # Progress bar

# Input: chunks created by chunk.py
CHUNKS_FILE = "processed/chunks.json"

# Output: where embeddings and FAISS index will be saved
EMBEDDINGS_FOLDER = "embeddings"
FAISS_INDEX_FILE  = "embeddings/faiss_index.bin"
CHUNKS_MAP_FILE   = "embeddings/chunks_map.json"

# Model name — runs completely offline after first download
# all-MiniLM-L6-v2 is small (80MB) and works great on CPU
MODEL_NAME = "all-MiniLM-L6-v2"


def load_chunks():
    """Load chunks from the JSON file created by chunk.py"""
    if not os.path.exists(CHUNKS_FILE):
        print("❌ chunks.json not found! Run chunk.py first.")
        exit()

    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"📦 Loaded {len(chunks)} chunks from {CHUNKS_FILE}")
    return chunks


def generate_embeddings(chunks):
    """
    Uses SentenceTransformer to convert each chunk's text
    into a fixed-size vector (384 dimensions for MiniLM).

    These vectors capture the "meaning" of the text so we
    can later find similar chunks using vector similarity.
    """
    print(f"\n🧠 Loading embedding model: {MODEL_NAME}")
    print("   (First time: downloads ~80MB. After that: fully offline)\n")

    model = SentenceTransformer(MODEL_NAME)

    # Extract just the text from each chunk
    texts = [chunk["text"] for chunk in chunks]

    print(f"⚙️  Generating embeddings for {len(texts)} chunks...")
    print("   This may take 2–5 minutes on a laptop CPU...\n")

    # batch_size=32 is safe for 8GB RAM laptops
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    print(f"\n✅ Embeddings shape: {embeddings.shape}")
    # Shape: (number_of_chunks, 384)
    # Each chunk is now a 384-dimensional vector

    return embeddings


def build_faiss_index(embeddings):
    """
    FAISS (Facebook AI Similarity Search) stores all embeddings
    in a structure that allows ultra-fast nearest-neighbor search.

    IndexFlatL2 = Exact search using L2 (Euclidean) distance
    This is the simplest and most accurate FAISS index type.
    """
    dimension = embeddings.shape[1]  # 384 for MiniLM

    print(f"\n📦 Building FAISS index (dimension={dimension})...")

    index = faiss.IndexFlatL2(dimension)  # Create the index
    index.add(embeddings)                 # Add all embeddings

    print(f"✅ FAISS index built with {index.ntotal} vectors")
    return index


def save_everything(index, chunks):
    """Save the FAISS index and chunk metadata to disk"""
    os.makedirs(EMBEDDINGS_FOLDER, exist_ok=True)

    # Save FAISS index
    faiss.write_index(index, FAISS_INDEX_FILE)
    print(f"\n💾 FAISS index saved to: {FAISS_INDEX_FILE}")

    # Save chunk metadata (chunk_id, paper_name, text) for retrieval
    with open(CHUNKS_MAP_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
    print(f"💾 Chunk map saved to: {CHUNKS_MAP_FILE}")


def add_chunks_to_index(new_chunks):
    """
    Incrementally add new chunks to the existing FAISS index WITHOUT
    re-embedding the whole corpus. Used by the /upload endpoint so a
    single new PDF doesn't require rebuilding everything from scratch.

    new_chunks: list of dicts shaped like chunk.py's output:
        {"chunk_id": ..., "paper_name": ..., "text": ...}

    Returns: (index, all_chunks) — the updated FAISS index object and
    the full merged chunk list (existing + new).
    """
    print(f"\n🧠 Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    texts = [c["text"] for c in new_chunks]
    print(f"⚙️  Embedding {len(texts)} new chunk(s)...")
    new_embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    # Load existing index + chunk map if present, else start fresh
    if os.path.exists(FAISS_INDEX_FILE) and os.path.exists(CHUNKS_MAP_FILE):
        index = faiss.read_index(FAISS_INDEX_FILE)
        with open(CHUNKS_MAP_FILE, "r", encoding="utf-8") as f:
            existing_chunks = json.load(f)
    else:
        dimension = new_embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        existing_chunks = []

    index.add(new_embeddings)
    all_chunks = existing_chunks + new_chunks

    os.makedirs(EMBEDDINGS_FOLDER, exist_ok=True)
    faiss.write_index(index, FAISS_INDEX_FILE)
    with open(CHUNKS_MAP_FILE, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    print(f"✅ Added {len(new_chunks)} chunk(s). Index now has {index.ntotal} vectors total.")
    return index, all_chunks


def run_embedding_pipeline():
    chunks = load_chunks()
    embeddings = generate_embeddings(chunks)
    index = build_faiss_index(embeddings)
    save_everything(index, chunks)
    print("\n✅ Embedding pipeline complete! Ready for retrieval.")


if __name__ == "__main__":
    run_embedding_pipeline()
