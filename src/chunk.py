# ============================================================
# FILE: src/chunk.py
# PURPOSE: Split extracted text into smaller chunks for retrieval
#          NOW USES: Sentence-aware chunking (~600 words, 2-sentence overlap)
# ============================================================

import os
import json
from src.chunk_sentences import split_into_chunks_sentences

# Where cleaned text files are stored
PROCESSED_FOLDER = "processed"

# Where chunk data will be saved
OUTPUT_FILE = "processed/chunks.json"

# Sentence-aware chunking parameters
TARGET_WORDS = 600           # Target words per chunk
MIN_OVERLAP_SENTENCES = 2    # Overlap between chunks (2 sentences)


def split_into_chunks(text, target_words=TARGET_WORDS, min_overlap=MIN_OVERLAP_SENTENCES):
    """
    Splits text into sentence-aware chunks.
    
    This is a wrapper around split_into_chunks_sentences() from chunk_sentences.py
    Maintained for backward compatibility with existing code.
    
    Args:
        text: Full document text
        target_words: Target words per chunk (default 600)
        min_overlap: Minimum overlap sentences (default 2)
    
    Returns:
        List of chunk strings
    """
    return split_into_chunks_sentences(text, target_words=target_words, min_overlap=min_overlap)


def create_chunks():
    """
    Reads all .txt files from processed/,
    splits each into sentence-aware chunks,
    saves all chunks to a single JSON file.

    Each chunk entry looks like:
    {
        "chunk_id": "paper1_chunk_0",
        "paper_name": "paper1",
        "text": "The quick brown fox..."
    }
    """
    txt_files = [f for f in os.listdir(PROCESSED_FOLDER) if f.endswith(".txt")]

    if not txt_files:
        print("❌ No .txt files found in 'processed/' folder.")
        print("   Run extract.py first!")
        return

    all_chunks = []
    total_chunks = 0

    print(f"✂️  Chunking {len(txt_files)} text file(s) with sentence-aware logic...\n")

    for txt_file in txt_files:
        paper_name = txt_file.replace(".txt", "")  # e.g., "attention_is_all_you_need"
        file_path = os.path.join(PROCESSED_FOLDER, txt_file)

        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        # Split this paper's text into sentence-aware chunks
        chunks = split_into_chunks(text, target_words=TARGET_WORDS, min_overlap=MIN_OVERLAP_SENTENCES)

        print(f"  📄 {paper_name}: {len(chunks)} chunks created")

        for i, chunk_text in enumerate(chunks):
            chunk_entry = {
                "chunk_id": f"{paper_name}_chunk_{i}",   # Unique ID
                "paper_name": paper_name,                  # Source paper
                "text": chunk_text                         # The actual text
            }
            all_chunks.append(chunk_entry)
            total_chunks += 1

    # Save all chunks to JSON
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Total chunks created: {total_chunks}")
    print(f"✅ Saved to: {OUTPUT_FILE}")
    print(f"✅ Chunking method: Sentence-aware (~{TARGET_WORDS} words, {MIN_OVERLAP_SENTENCES}-sentence overlap)")


if __name__ == "__main__":
    create_chunks()