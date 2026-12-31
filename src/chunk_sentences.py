# ============================================================
# FILE: src/chunk_sentences.py
# PURPOSE: Sentence-aware chunking for better semantic boundaries
#          Splits text by sentences first, then groups into
#          ~600-word chunks with 2-sentence overlap
# ============================================================

import re
from transformers import AutoTokenizer

# Target chunk size: 600 words (~600-700 tokens for academic text)
TARGET_WORDS = 600

# Minimum overlap: 2 sentences
MIN_OVERLAP_SENTENCES = 2

# Tokenizer for accurate token counting (same as embedding model)
MODEL_NAME = "all-MiniLM-L6-v2"
_tokenizer = None


def get_tokenizer():
    """Load tokenizer once (cached)"""
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    return _tokenizer


def count_tokens(text):
    """Count tokens in text using the same tokenizer as embeddings"""
    tokenizer = get_tokenizer()
    return len(tokenizer.encode(text, add_special_tokens=True))


def detect_sentences(text):
    """
    Detect sentence boundaries in academic text.
    Handles:
    - Regular sentence endings (.!?)
    - Abbreviations (e.g., "et al.", "U.S.A.")
    - URLs and emails (don't split at dots)
    - References (e.g., "[1]", "[Author, Year]")
    - Equations and special notation
    
    Returns: List of sentences (strings)
    """
    
    # First, protect URLs and emails (replace with placeholder)
    url_pattern = r'https?://[^\s]+'
    email_pattern = r'[\w\.-]+@[\w\.-]+\.\w+'
    
    urls = re.findall(url_pattern, text)
    emails = re.findall(email_pattern, text)
    
    protected_text = text
    for i, url in enumerate(urls):
        protected_text = protected_text.replace(url, f"__URL_{i}__")
    for i, email in enumerate(emails):
        protected_text = protected_text.replace(email, f"__EMAIL_{i}__")
    
    # Split on sentence endings: . ! ? followed by space + capital letter
    # But avoid splitting on common abbreviations
    abbreviations = r'(?:et\s+al|Dr|Mr|Mrs|Ms|Prof|Sr|Jr|i\.e|e\.g|vs|etc|U\.S|No|Vol|pp)'
    
    # Pattern: sentence ending (., !, ?) followed by space and capital letter
    # Negative lookbehind for abbreviations
    sentence_pattern = r'(?<![a-z])(?:' + abbreviations + r')?[.!?]+(?=\s+[A-Z\[])'
    
    # Split text into sentences
    sentences = re.split(sentence_pattern, protected_text)
    
    # Clean and restore URLs/emails
    cleaned_sentences = []
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        
        # Restore URLs and emails
        for i, url in enumerate(urls):
            sent = sent.replace(f"__URL_{i}__", url)
        for i, email in enumerate(emails):
            sent = sent.replace(f"__EMAIL_{i}__", email)
        
        cleaned_sentences.append(sent)
    
    return cleaned_sentences


def group_sentences_into_chunks(sentences, target_words=TARGET_WORDS, min_overlap=MIN_OVERLAP_SENTENCES):
    """
    Groups sentences into chunks of approximately target_words.
    
    Steps:
    1. Accumulate sentences until word count reaches target_words
    2. Create chunk from accumulated sentences
    3. Carry forward last 2 sentences as overlap for next chunk
    4. Continue until all sentences consumed
    
    Returns: List of chunk texts
    """
    if not sentences:
        return []
    
    chunks = []
    current_chunk_sentences = []
    current_word_count = 0
    
    for i, sentence in enumerate(sentences):
        sentence_words = len(sentence.split())
        current_word_count += sentence_words
        current_chunk_sentences.append(sentence)
        
        # If we've reached target words, finalize this chunk
        if current_word_count >= target_words:
            chunk_text = " ".join(current_chunk_sentences)
            chunks.append(chunk_text)
            
            # Carry forward last 2 sentences as overlap
            if len(current_chunk_sentences) > min_overlap:
                current_chunk_sentences = current_chunk_sentences[-min_overlap:]
                current_word_count = sum(len(s.split()) for s in current_chunk_sentences)
            else:
                current_chunk_sentences = []
                current_word_count = 0
    
    # Handle remaining sentences
    if current_chunk_sentences:
        chunk_text = " ".join(current_chunk_sentences)
        chunks.append(chunk_text)
    
    return chunks


def split_into_chunks_sentences(text, target_words=TARGET_WORDS, min_overlap=MIN_OVERLAP_SENTENCES):
    """
    Main function: sentence-aware chunking.
    
    Steps:
    1. Detect sentences (smart boundary detection)
    2. Group into ~600-word chunks with 2-sentence overlap
    3. Return list of chunk texts
    
    Args:
        text: Full document text
        target_words: Target words per chunk (default 600)
        min_overlap: Minimum overlap sentences (default 2)
    
    Returns:
        List of chunk strings
    """
    if not text.strip():
        return []
    
    sentences = detect_sentences(text)
    if not sentences:
        # Fallback: if sentence detection fails, return whole text as one chunk
        return [text]
    
    chunks = group_sentences_into_chunks(sentences, target_words=target_words, min_overlap=min_overlap)
    
    return chunks


if __name__ == "__main__":
    test_text = """
    The Transformer architecture relies entirely on attention mechanisms. 
    This allows the model to attend to all positions simultaneously. 
    The self-attention mechanism is computed as follows: Q, K, V are linear projections of the input. 
    The attention weights are computed using the dot product. 
    This mechanism has become fundamental in deep learning. 
    Many subsequent architectures have built upon this foundation.
    """
    
    print("🧪 Testing sentence-aware chunking...\n")
    chunks = split_into_chunks_sentences(test_text.strip(), target_words=50)
    
    for i, chunk in enumerate(chunks):
        words = len(chunk.split())
        tokens = count_tokens(chunk)
        print(f"📦 Chunk {i}:")
        print(f"   Words: {words}, Tokens: {tokens}")
        print(f"   Text: {chunk[:100]}...\n")
        