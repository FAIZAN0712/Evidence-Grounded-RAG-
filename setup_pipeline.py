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


def run_step(module_name, step_name):
    """Run a project module as a subprocess and check for errors"""
    print(f"\n{'='*60}")
    print(f"🚀 STEP: {step_name}")
    print(f"{'='*60}")

    result = subprocess.run([sys.executable, "-m", module_name])

    if result.returncode != 0:
        print(f"\n❌ {step_name} FAILED! Check errors above.")
        sys.exit(1)
    else:
        print(f"\n✅ {step_name} completed successfully!")


def check_pdfs():
    """Make sure user has put PDFs in the data/ folder"""
    data_folder = "data"
    os.makedirs(data_folder, exist_ok=True)
    pdfs = [f for f in os.listdir(data_folder) if f.endswith(".pdf")]

    if not pdfs:
        print("❌ ERROR: No PDF files found in the 'data/' folder!")
        print("   Add some research paper PDFs and run this script again.")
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

    check_pdfs()
    run_step("src.extract", "PDF Text Extraction")
    run_step("src.chunk", "Text Chunking")
    run_step("src.embed", "Embedding + FAISS Index")

    print("""
╔══════════════════════════════════════════════════════════╗
║  ✅ SETUP COMPLETE! Your RAG system is ready.           ║
║                                                          ║
║  Now run:  uvicorn src.api:app --reload --port 8000     ║
╚══════════════════════════════════════════════════════════╝
""")