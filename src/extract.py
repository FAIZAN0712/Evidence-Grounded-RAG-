# ============================================================
# FILE: src/extract.py
# PURPOSE: Extract raw text from PDF files using PyMuPDF
# ============================================================

import fitz  # PyMuPDF
import os
import unicodedata

# Folder where your PDF papers are stored
PDF_FOLDER = "data"

# Folder where extracted text files will be saved
OUTPUT_FOLDER = "processed"


def extract_text_from_pdf(pdf_path):
    """
    Opens a PDF file and extracts all text from every page.
    Returns a single string with all the text.
    """
    doc = fitz.open(pdf_path)  # Open the PDF
    full_text = ""

    for page_num in range(len(doc)):  # Loop through each page
        page = doc[page_num]
        text = page.get_text()  # Extract text from this page
        full_text += text + "\n"  # Add a newline between pages

    doc.close()
    return full_text


def clean_text(text):
    """
    Cleaning:
    - Normalize unicode ligatures (fi, fl, etc.) into plain characters
    - Fix curly quotes/dashes/non-breaking spaces from PDF extraction
    - Remove extra blank lines
    - Strip leading/trailing whitespace
    """
    # NFKC normalization decomposes ligatures like U+FB01 (ﬁ) into "fi"
    text = unicodedata.normalize("NFKC", text)

    # Common PDF-extraction artifacts not caught by NFKC alone
    replacements = {
        "\u2019": "'", "\u2018": "'",   # curly single quotes
        "\u201c": '"', "\u201d": '"',   # curly double quotes
        "\u2013": "-", "\u2014": "-",   # en/em dash
        "\u00a0": " ",                    # non-breaking space
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)

    lines = text.split("\n")
    cleaned_lines = [line.strip() for line in lines if line.strip() != ""]
    return "\n".join(cleaned_lines)


def extract_all_pdfs():
    """
    Loops through all PDFs in the data/ folder,
    extracts text, cleans it, and saves as .txt files in processed/
    """
    # Make sure output folder exists
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    pdf_files = [f for f in os.listdir(PDF_FOLDER) if f.endswith(".pdf")]

    if not pdf_files:
        print("❌ No PDF files found in the 'data/' folder!")
        print("   Please add some research paper PDFs and try again.")
        return

    print(f"📄 Found {len(pdf_files)} PDF file(s). Starting extraction...\n")

    for pdf_file in pdf_files:
        pdf_path = os.path.join(PDF_FOLDER, pdf_file)
        print(f"  Processing: {pdf_file}")

        # Extract text
        raw_text = extract_text_from_pdf(pdf_path)

        # Clean text
        clean = clean_text(raw_text)

        # Save as .txt file (same name, different extension)
        txt_filename = pdf_file.replace(".pdf", ".txt")
        txt_path = os.path.join(OUTPUT_FOLDER, txt_filename)

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(clean)

        print(f"  ✅ Saved: {txt_path} ({len(clean.split())} words)\n")

    print("✅ All PDFs extracted successfully!")


# This runs when you execute: python src/extract.py
if __name__ == "__main__":
    extract_all_pdfs()

def extract_metadata(pdf_path, raw_text):
    """
    Extract metadata from PDF: title, authors, year, venue.
    Uses regex patterns and heuristics on the extracted text.
    
    Returns dict with keys: title, authors, year, venue
    """
    import re
    
    metadata = {
        "title": None,
        "authors": [],
        "year": None,
        "venue": None
    }
    
    # ── Extract Title ──
    # Usually first line(s) of PDF or filename
    lines = raw_text.split("\n")
    if lines:
        potential_title = lines[0].strip()
        if len(potential_title) > 10 and len(potential_title) < 200:
            metadata["title"] = potential_title
    
    # ── Extract Year ──
    # Look for 4-digit year (1900-2099)
    year_match = re.search(r'\b(19|20)\d{2}\b', raw_text)
    if year_match:
        metadata["year"] = year_match.group(0)
    
    # ── Extract Authors ──
    # Search for author patterns in first 2000 characters (abstract/header region)
    search_text = raw_text[:2000]
    
    # Pattern 1: "Author1, Author2, Author3" (comma-separated names)
    # Looks for: Capital Letter lowercase+ Capital Letter lowercase+
    author_pattern_1 = r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*(?:\*)?(?:,\s*)?)+(?=\n|Abstract|abstract|ABSTRACT)'
    
    # Pattern 2: Names at start of paper (before abstract)
    author_pattern_2 = r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*(?:\*)?)\s*(?:,\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*(?:\*)?)\s*)*'
    
    # Pattern 3: Look for "by" prefix
    author_pattern_3 = r'[Bb]y\s+((?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*,?\s*)+)'
    
    # Pattern 4: Names before institution (common format: "Author Affiliation")
    author_pattern_4 = r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s+(?:University|Institute|College|School|Department|Centre|Center)'
    
    author_patterns = [author_pattern_3, author_pattern_1, author_pattern_2, author_pattern_4]
    
    for pattern in author_patterns:
        author_match = re.search(pattern, search_text)
        if author_match:
            author_text = author_match.group(1) if author_match.lastindex >= 1 else author_match.group(0)
            # Split by comma or "and"
            authors = re.split(r',\s*|\s+and\s+', author_text)
            # Clean up: remove asterisks, extra spaces, empty strings
            cleaned_authors = [
                re.sub(r'\*', '', a.strip()) 
                for a in authors 
                if a.strip() and len(a.strip()) > 2
            ]
            if cleaned_authors:
                metadata["authors"] = cleaned_authors[:5]  # Keep max 5 authors
                break
    
    # ── Extract Venue ──
    # Look for conference/journal names (common patterns)
    venue_patterns = [
        r'\b(ICML|NeurIPS|ICCV|ECCV|AAAI|IJCAI|SIGMOD|VLDB|KDD|WWW|ICLR|NIPS|ACL|EMNLP|CVPR|ICLR|JMLR|TPAMI|IJCV)\b',
        r'(ArXiv|arXiv)',
        r'([A-Z][a-z]+ [A-Z][a-z]+ (?:Conference|Conference on|Workshop|Symposium))',
    ]
    
    for pattern in venue_patterns:
        venue_match = re.search(pattern, raw_text[:3000])  # Search first 3000 chars
        if venue_match:
            metadata["venue"] = venue_match.group(0)
            break
    
    return metadata


def extract_images_from_pdf(pdf_path, max_images=5):
    """
    Extract images from PDF as base64 strings.
    
    Returns list of dicts: {"page": N, "image_base64": "...", "image_type": "png|jpg"}
    """
    import base64
    
    images = []
    
    try:
        doc = fitz.open(pdf_path)
        
        for page_num in range(min(len(doc), 10)):  # Check first 10 pages max
            page = doc[page_num]
            image_list = page.get_images()
            
            if not image_list:
                continue
            
            for img_index, img in enumerate(image_list):
                if len(images) >= max_images:
                    break
                
                try:
                    xref = img[0]
                    pix = fitz.Pixmap(doc, xref)
                    
                    # Convert to PNG
                    if pix.n - pix.alpha < 4:  # GRAY or RGB
                        image_data = pix.tobytes("png")
                    else:  # CMYK
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                        image_data = pix.tobytes("png")
                    
                    image_base64 = base64.b64encode(image_data).decode("utf-8")
                    
                    images.append({
                        "page": page_num + 1,
                        "image_base64": image_base64,
                        "image_type": "png"
                    })
                except Exception as e:
                    print(f"Failed to extract image {img_index} from page {page_num}: {e}")
                    continue
            
            if len(images) >= max_images:
                break
        
        doc.close()
    except Exception as e:
        print(f"Error extracting images from {pdf_path}: {e}")
    
    return images