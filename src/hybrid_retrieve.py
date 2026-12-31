# ============================================================
# FILE: src/hybrid_retrieve.py
# PURPOSE: Hybrid BM25 + semantic search with ranked fusion
#          Combines keyword matching (BM25) with semantic
#          similarity (FAISS) for better retrieval
# ============================================================

import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi

# Paths to saved index and chunk map
FAISS_INDEX_FILE = "embeddings/faiss_index.bin"
CHUNKS_MAP_FILE  = "embeddings/chunks_map.json"

# Same model used during embedding — MUST match
MODEL_NAME = "all-MiniLM-L6-v2"

# How many top results to retrieve from EACH method
TOP_K_SEMANTIC = 10  # Semantic search retrieves more candidates
TOP_K_BM25 = 10     # BM25 retrieves more candidates

# How many to return after fusion
TOP_K_FINAL = 8

# Fusion weights (tune these: must sum to 1.0)
# Higher semantic_weight = favor conceptual similarity
# Higher bm25_weight = favor keyword matching
SEMANTIC_WEIGHT = 0.6
BM25_WEIGHT = 0.4

# Similarity threshold (same as retrieve.py)
SIMILARITY_THRESHOLD = 1.8

# Cross-encoder reranking configuration
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # Lightweight, accurate
ENABLE_RERANKING = True  # Set to False to disable reranking
RERANK_TOP_K = 5  # How many to return AFTER reranking
MIN_RERANK_SCORE = 0.30

# Load model and index once (not every query)
_model = None
_index = None
_chunks = None
_bm25 = None
_cross_encoder = None


def load_resources():
    """
    Load the embedding model, FAISS index, chunk metadata, BM25, and cross-encoder.
    This is cached so it only loads once per session.
    """
    global _model, _index, _chunks, _bm25, _cross_encoder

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

    if _bm25 is None:
        print("🔄 Building BM25 index...")
        # Tokenize all chunks into words
        corpus = [chunk["text"].split() for chunk in _chunks]
        _bm25 = BM25Okapi(corpus)

    if _cross_encoder is None and ENABLE_RERANKING:
        print("🔄 Loading cross-encoder reranker...")
        _cross_encoder = CrossEncoder(RERANKER_MODEL)

    return _model, _index, _chunks, _bm25, _cross_encoder


def invalidate_cache():
    """
    Force reload of FAISS index, chunk map, and BM25 on next call.
    Call this right after new chunks are added (e.g., via /upload endpoint).
    Note: cross-encoder doesn't need reload (model never changes).
    """
    global _index, _chunks, _bm25
    _index = None
    _chunks = None
    _bm25 = None

def retrieve_semantic(query, top_k=TOP_K_SEMANTIC):
    """
    Pure semantic search using FAISS.
    Returns list of (idx, distance) tuples sorted by distance.
    """
    model, index, _, _, _ = load_resources()

    # Embed the query
    query_embedding = model.encode([query], convert_to_numpy=True)

    # Search FAISS
    distances, indices = index.search(query_embedding, top_k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx == -1:  # Missing result (edge case)
            continue
        results.append((idx, float(dist)))

    return results


def retrieve_bm25(query, top_k=TOP_K_BM25):
    """
    Pure BM25 (keyword) search.
    Returns list of (idx, score) tuples sorted by score (higher is better).
    """
    _, _, chunks, bm25, _ = load_resources()

    # Tokenize query
    query_tokens = query.lower().split()

    # BM25 scores all chunks
    scores = bm25.get_scores(query_tokens)

    # Sort by score (descending) and get top-k
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]

    return [(idx, score) for idx, score in ranked]


def normalize_scores(scores, method="minmax"):
    """
    Normalize scores to [0, 1] for fusion.
    
    method="minmax": (score - min) / (max - min)
    method="zscale": (score - mean) / std (handles negative scores)
    """
    if not scores:
        return {}

    if method == "minmax":
        min_score = min(scores.values())
        max_score = max(scores.values())
        if max_score == min_score:
            return {idx: 1.0 for idx in scores}
        return {idx: (score - min_score) / (max_score - min_score) for idx, score in scores.items()}

    elif method == "zscale":
        scores_arr = np.array(list(scores.values()))
        mean = scores_arr.mean()
        std = scores_arr.std()
        if std == 0:
            return {idx: 1.0 for idx in scores}
        return {idx: (score - mean) / std for idx, score in scores.items()}

def rerank_results(query, results):
    """
    Use a cross-encoder to rerank hybrid fusion results.
    
    Cross-encoder scores (0-1): higher = better semantic match to query.
    This is the 2nd-stage ranking after hybrid fusion.
    
    Args:
        query: user's search query
        results: list of result dicts from fuse_results (before reranking)
    
    Returns:
        Same result dicts, sorted by cross-encoder score (descending)
    """
    if not ENABLE_RERANKING or not results:
        return results

    _, _, _, _, cross_encoder = load_resources()
    
    if cross_encoder is None:
        return results

    print(f"  🔁 Reranking {len(results)} chunks with cross-encoder...")

    # Prepare query-chunk pairs for cross-encoder
    pairs = [[query, res["text"]] for res in results]

       # Score all pairs. Depending on the sentence-transformers version, predict()
    # may return raw logits (e.g. 3.55 -> shown as 355%) instead of 0-1 values.
    # Squash with a sigmoid only when needed, then clamp, so scores stay within 0-1.
    raw = np.asarray(cross_encoder.predict(pairs), dtype=float)
    if raw.size and (raw.min() < 0.0 or raw.max() > 1.0):
        raw = 1.0 / (1.0 + np.exp(-np.clip(raw, -50.0, 50.0)))
    scores = np.clip(raw, 0.0, 1.0)
    # Attach scores to results
    for res, score in zip(results, scores):
        res["rerank_score"] = round(float(score), 4)

    # Sort by reranker score (highest first)
    reranked = sorted(results, key=lambda x: x["rerank_score"], reverse=True)

    return reranked


def fuse_results(semantic_results, bm25_results, top_k=TOP_K_FINAL):
    """
    Fuse semantic + BM25 results using weighted scores.
    
    Steps:
    1. Normalize both score lists to [0, 1]
    2. For each chunk, compute: hybrid_score = semantic_weight * sem_norm + bm25_weight * bm25_norm
    3. Rank by hybrid score
    4. Apply similarity threshold to semantic distances
    5. Return top-k
    
    semantic_results: list of (idx, distance) — LOWER is better
    bm25_results: list of (idx, score) — HIGHER is better
    """
    chunks = load_resources()[2]

    # ─── Normalize semantic scores (convert distance to similarity) ───
    # L2 distance: lower = better. Convert to similarity: 1 / (1 + distance)
    semantic_scores = {}
    for idx, dist in semantic_results:
        if dist > SIMILARITY_THRESHOLD:
            # Skip if below threshold
            continue
        similarity = 1.0 / (1.0 + dist)  # Convert distance to similarity
        semantic_scores[idx] = similarity

    # ─── Normalize BM25 scores (already higher = better) ───
    bm25_scores = {idx: score for idx, score in bm25_results}

    # ─── Normalize to [0, 1] ───
    sem_norm = normalize_scores(semantic_scores, method="minmax")
    bm25_norm = normalize_scores(bm25_scores, method="minmax")

    # ─── Fuse ───
    hybrid_scores = {}
    all_indices = set(sem_norm.keys()) | set(bm25_norm.keys())

    for idx in all_indices:
        sem_score = sem_norm.get(idx, 0.0)  # Default 0 if not in semantic results
        bm25_score = bm25_norm.get(idx, 0.0)  # Default 0 if not in BM25 results
        hybrid = (SEMANTIC_WEIGHT * sem_score) + (BM25_WEIGHT * bm25_score)
        hybrid_scores[idx] = hybrid

    # ─── Rank and return top-k ───
    ranked = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

    # Convert back to chunk data
    results = []
    for idx, hybrid_score in ranked:
        chunk = chunks[idx]
        # Also include semantic distance for reference (if available)
        semantic_dist = next((d for i, d in semantic_results if i == idx), None)
        results.append({
            "chunk_id": chunk["chunk_id"],
            "paper_name": chunk["paper_name"],
            "text": chunk["text"],
            "hybrid_score": round(hybrid_score, 4),
            "semantic_distance": round(semantic_dist, 4) if semantic_dist is not None else None,
        })

    return results


def retrieve_hybrid(query, top_k=TOP_K_FINAL, papers=None):
    """
    Main hybrid retrieval function with optional reranking and paper filtering.
    
    Steps:
    1. Run semantic search (FAISS) → top_k_semantic candidates
    2. Run BM25 search → top_k_bm25 candidates
    3. Fuse results with weighted ranking
    4. Filter by papers (if specified)
    5. (Optional) Rerank with cross-encoder
    6. Return top_k final results
    
    Args:
        query: User's search query
        top_k: Number of final results to return
        papers: List of paper names to filter by (empty list = all papers)
    
    Returns:
        List of result dicts with hybrid_score, semantic_distance, rerank_score, etc.
    """
    print(f"\n🔍 Hybrid retrieval for: '{query}'")
    
    if papers and len(papers) > 0:
        print(f"  🔤 Filtering to papers: {', '.join(papers)}")

    # Step 1: Semantic search
    print(f"  📊 Running semantic search...")
    semantic_results = retrieve_semantic(query, top_k=TOP_K_SEMANTIC)

    # Step 2: BM25 search
    print(f"  🔤 Running BM25 keyword search...")
    bm25_results = retrieve_bm25(query, top_k=TOP_K_BM25)

    # Step 3: Fuse
    print(f"  🔀 Fusing results (w_semantic={SEMANTIC_WEIGHT}, w_bm25={BM25_WEIGHT})...")
    fused_results = fuse_results(semantic_results, bm25_results, top_k=top_k)

    # Step 4: Filter by papers if specified
    if papers and len(papers) > 0:
        paper_set = set(papers)
        fused_results = [r for r in fused_results if r["paper_name"] in paper_set]

        # Step 5: Rerank + relevance gate
    if ENABLE_RERANKING and fused_results:
        results = rerank_results(query, fused_results)
        results = [r for r in results if r.get("rerank_score", 1.0) >= MIN_RERANK_SCORE]
        results = results[:RERANK_TOP_K]
        if not results:
            print(f"  🚫 No chunk passed rerank gate ({MIN_RERANK_SCORE}) -> out of scope")
    else:
        results = fused_results

    return results
def format_retrieved_chunks(results):
    """
    Format retrieved chunks (with reranking scores) into a readable context string
    for the LLM prompt. Works with hybrid + reranked results.
    """
    if not results:
        return None

    formatted = ""
    for i, res in enumerate(results):
        formatted += f"\n[{res['paper_name']} | {res['chunk_id']}]\n"
        formatted += res["text"] + "\n"
        formatted += "-" * 60 + "\n"

    return formatted


def format_retrieved_chunks(results):
    """
    Format retrieved chunks into a readable context string
    for the LLM prompt. Works with hybrid results.
    """
    if not results:
        return None

    formatted = ""
    for i, res in enumerate(results):
        formatted += f"\n[{res['paper_name']} | {res['chunk_id']}]\n"
        formatted += res["text"] + "\n"
        formatted += "-" * 60 + "\n"

    return formatted


if __name__ == "__main__":
    test_query = "What is attention mechanism in transformers?"
    print(f"\n🧪 Testing hybrid retrieval...\n")

    results = retrieve_hybrid(test_query)

    if not results:
        print("❌ No results found.")
    else:
        for i, r in enumerate(results, 1):
            print(f"\n#{i} 📄 Paper     : {r['paper_name']}")
            print(f"   🔑 Chunk     : {r['chunk_id']}")
            print(f"   ⭐ Hybrid    : {r['hybrid_score']} (fusion score)")
            if r.get('semantic_distance') is not None:
                print(f"   📊 Semantic  : {r['semantic_distance']} (L2 distance)")
            if r.get('rerank_score') is not None:
                print(f"   🔁 Rerank    : {r['rerank_score']} (cross-encoder, 0-1)")
            print(f"   📝 Text      : {r['text'][:150]}...")
            print("-" * 60)