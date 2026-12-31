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

# Input: chunks created by chunk.py
CHUNKS_FILE = "processed/chunks.json"

# Output: where embeddings and FAISS index will be saved
EMBEDDINGS_FOLDER = "embeddings"
FAISS_INDEX_FILE  = "embeddings/faiss_index.bin"
CHUNKS_MAP_FILE   = "embeddings/chunks_map.json"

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
    """Convert each chunk's text into a 384-dimensional vector."""
    print(f"\n🧠 Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    texts = [chunk["text"] for chunk in chunks]

    print(f"⚙️  Generating embeddings for {len(texts)} chunks...")
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    print(f"\n✅ Embeddings shape: {embeddings.shape}")
    return embeddings


def build_faiss_index(embeddings):
    """Build an exact L2-distance FAISS index."""
    dimension = embeddings.shape[1]

    print(f"\n📦 Building FAISS index (dimension={dimension})...")

    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    print(f"✅ FAISS index built with {index.ntotal} vectors")
    return index


def save_everything(index, chunks):
    """Save the FAISS index and chunk metadata to disk"""
    os.makedirs(EMBEDDINGS_FOLDER, exist_ok=True)

    faiss.write_index(index, FAISS_INDEX_FILE)
    print(f"\n💾 FAISS index saved to: {FAISS_INDEX_FILE}")

    with open(CHUNKS_MAP_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
    print(f"💾 Chunk map saved to: {CHUNKS_MAP_FILE}")


def add_chunks_to_index(new_chunks):
    """
    Add new chunks to the existing FAISS index without
    re-embedding the whole corpus. Used by the /upload endpoint.

    Returns: (index, all_chunks)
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


def remove_paper_from_index(paper_name):
    """Remove one paper's chunks and vectors without re-embedding the rest."""
    if not (os.path.exists(FAISS_INDEX_FILE) and os.path.exists(CHUNKS_MAP_FILE)):
        return

    index = faiss.read_index(FAISS_INDEX_FILE)
    with open(CHUNKS_MAP_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    keep = [i for i, c in enumerate(chunks) if c["paper_name"] != paper_name]
    if not keep:
        os.remove(FAISS_INDEX_FILE)
        os.remove(CHUNKS_MAP_FILE)
        return

    vectors = np.vstack([index.reconstruct(i) for i in keep])
    save_everything(build_faiss_index(vectors), [chunks[i] for i in keep])


def run_embedding_pipeline():
    chunks = load_chunks()
    embeddings = generate_embeddings(chunks)
    index = build_faiss_index(embeddings)
    save_everything(index, chunks)
    print("\n✅ Embedding pipeline complete! Ready for retrieval.")


if __name__ == "__main__":
    run_embedding_pipeline()