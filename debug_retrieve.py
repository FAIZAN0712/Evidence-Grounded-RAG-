# ============================================================
# FILE: debug_retrieve.py
# PURPOSE: Print raw FAISS distances/scores for a query,
#          ignoring SIMILARITY_THRESHOLD, to tune the value.
# ============================================================

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import faiss
from sentence_transformers import SentenceTransformer

FAISS_INDEX_FILE = "embeddings/faiss_index.bin"
CHUNKS_MAP_FILE  = "embeddings/chunks_map.json"
MODEL_NAME = "all-MiniLM-L6-v2"


def main():
    if len(sys.argv) < 2:
        print('Usage: python debug_retrieve.py "your question here"')
        return

    query = " ".join(sys.argv[1:])

    print("🔄 Loading model + index...")
    model = SentenceTransformer(MODEL_NAME)
    index = faiss.read_index(FAISS_INDEX_FILE)
    with open(CHUNKS_MAP_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    query_embedding = model.encode([query], convert_to_numpy=True)

    # NOTE: if your index is IndexFlatIP (cosine), normalize the query too
    if isinstance(index, faiss.IndexFlatIP):
        faiss.normalize_L2(query_embedding)
        print("ℹ️  Index type: IndexFlatIP (cosine similarity, higher=better)")
    else:
        print("ℹ️  Index type: IndexFlatL2 (distance, lower=better)")

    k = 10
    distances, indices = index.search(query_embedding, k)

    print(f"\n🔍 Query: {query}\n")
    for rank, (dist, idx) in enumerate(zip(distances[0], indices[0]), 1):
        if idx == -1:
            continue
        chunk = chunks[idx]
        print(f"#{rank}  score={dist:.4f}  paper={chunk['paper_name']}  chunk={chunk['chunk_id']}")
        print(f"     {chunk['text'][:150]}...\n")


if __name__ == "__main__":
    main()