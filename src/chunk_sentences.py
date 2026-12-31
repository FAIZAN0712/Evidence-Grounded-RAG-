# ============================================================
# FILE: src/chunk_sentences.py
# PURPOSE: Sentence-aware chunking for better semantic boundaries
#          Splits text by sentences first, then groups into
#          ~180-word chunks with 2-sentence overlap
# ============================================================

import re
from transformers import AutoTokenizer

# Target chunk size: kept small because MiniLM reads only 256 tokens
TARGET_WORDS = 180

# Minimum overlap: 2 sentences
MIN_OVERLAP_SENTENCES = 2

# Tokenizer for accurate token counting (same as embedding model)
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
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
    Protects URLs and emails, and skips common abbreviations.

    Returns: List of sentences (strings)
    """
    url_pattern = r'https?://[^\s]+'
    email_pattern = r'[\w\.-]+@[\w\.-]+\.\w+'

    urls = re.findall(url_pattern, text)
    emails = re.findall(email_pattern, text)

    protected_text = text
    for i, url in enumerate(urls):
        protected_text = protected_text.replace(url, f"__URL_{i}__")
    for i, email in enumerate(emails):
        protected_text = protected_text.replace(email, f"__EMAIL_{i}__")

    # Split at whitespace that follows . ! ? and precedes a capital or "[".
    # The lookbehinds keep the punctuation and skip common abbreviations.
    sentence_pattern = (
        r'(?<=[.!?])'
        r'(?<!et al\.)(?<!i\.e\.)(?<!e\.g\.)(?<!vs\.)(?<!Dr\.)(?<!Fig\.)(?<!Eq\.)'
        r'\s+(?=[A-Z\[])'
    )

    sentences = re.split(sentence_pattern, protected_text)

    # Clean and restore URLs/emails
    cleaned_sentences = []
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue

        for i, url in enumerate(urls):
            sent = sent.replace(f"__URL_{i}__", url)
        for i, email in enumerate(emails):
            sent = sent.replace(f"__EMAIL_{i}__", email)

        cleaned_sentences.append(sent)

    return cleaned_sentences


def group_sentences_into_chunks(sentences, target_words=TARGET_WORDS, min_overlap=MIN_OVERLAP_SENTENCES):
    """
    Groups sentences into chunks of approximately target_words,
    carrying the last sentences forward as overlap.

    Returns: List of chunk texts
    """
    if not sentences:
        return []

    chunks = []
    current_chunk_sentences = []
    current_word_count = 0

    for sentence in sentences:
        current_word_count += len(sentence.split())
        current_chunk_sentences.append(sentence)

        if current_word_count >= target_words:
            chunks.append(" ".join(current_chunk_sentences))

            if len(current_chunk_sentences) > min_overlap:
                current_chunk_sentences = current_chunk_sentences[-min_overlap:]
                current_word_count = sum(len(s.split()) for s in current_chunk_sentences)
            else:
                current_chunk_sentences = []
                current_word_count = 0

    # Handle remaining sentences
    if current_chunk_sentences:
        chunks.append(" ".join(current_chunk_sentences))

    return chunks


def split_into_chunks_sentences(text, target_words=TARGET_WORDS, min_overlap=MIN_OVERLAP_SENTENCES):
    """
    Main function: sentence-aware chunking.

    Returns:
        List of chunk strings
    """
    if not text.strip():
        return []

    sentences = detect_sentences(text)
    if not sentences:
        return [text]

    return group_sentences_into_chunks(sentences, target_words=target_words, min_overlap=min_overlap)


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