# ============================================================
# FILE: setup_pipeline.py
# PURPOSE: Run the FULL setup pipeline in one command
#          (extract → chunk → embed)
#
# Usage: python setup_pipeline.py
# ============================================================

import subprocess
import sys
import os


def run_step(script_path, step_name):
    """Run a Python script as a subprocess and check for errors"""
    print(f"\n{'='*60}")
    print(f"🚀 STEP: {step_name}")
    print(f"{'='*60}")

    result = subprocess.run(
        [sys.executable, script_path],
        capture_output=False  # Show output in real time
    )

    if result.returncode != 0:
        print(f"\n❌ {step_name} FAILED! Check errors above.")
        sys.exit(1)
    else:
        print(f"\n✅ {step_name} completed successfully!")


def check_pdfs():
    """Make sure user has put PDFs in the data/ folder"""
    data_folder = "data"
    pdfs = [f for f in os.listdir(data_folder) if f.endswith(".pdf")]

    if not pdfs:
        print("❌ ERROR: No PDF files found in the 'data/' folder!")
        print("\nPlease:")
        print("  1. Download some research papers (PDFs)")
        print("  2. Put them in the 'data/' folder")
        print("  3. Run this script again")
        print("\nSuggested papers to download:")
        print("  - Attention Is All You Need (Vaswani et al., 2017)")
        print("  - BERT: Pre-training of Deep Bidirectional Transformers (Devlin et al., 2018)")
        print("  - Any ML/AI research papers from arxiv.org")
        sys.exit(1)

    print(f"✅ Found {len(pdfs)} PDF(s) in data/ folder:")
    for p in pdfs:
        print(f"   - {p}")


if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════╗
║        RAG SYSTEM — FULL SETUP PIPELINE                 ║
║  This will: Extract → Chunk → Embed your papers         ║
╚══════════════════════════════════════════════════════════╝
""")

    # 0. Check PDFs exist
    check_pdfs()

    # 1. Extract text from PDFs
    run_step("src/extract.py", "PDF Text Extraction")

    # 2. Chunk the text
    run_step("src/chunk.py", "Text Chunking")

    # 3. Generate embeddings + build FAISS index
    run_step("src/embed.py", "Embedding + FAISS Index")

    print("""
╔══════════════════════════════════════════════════════════╗
║  ✅ SETUP COMPLETE! Your RAG system is ready.           ║
║                                                          ║
║  Now run one of:                                         ║
║  CLI : python src/main.py                               ║
║  UI  : streamlit run src/app.py                         ║
╚══════════════════════════════════════════════════════════╝
""")
