# ============================================================
# FILE: src/api.py
# PURPOSE: FastAPI backend — REST layer over the RAG pipeline
#
# Run from project ROOT (not inside src/):
#   uvicorn src.api:app --reload --port 8000
# Docs: http://localhost:8000/docs
# ============================================================
import os
import time
import json
import requests
import asyncio
from typing import List
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .hybrid_retrieve import retrieve_hybrid, invalidate_cache, format_retrieved_chunks
from .llm import ask_llm
from .extract import extract_text_from_pdf, clean_text, PDF_FOLDER, extract_metadata
from .chunk import split_into_chunks
from .embed import add_chunks_to_index, remove_paper_from_index

app = FastAPI(
    title="Evidence-Grounded RAG API",
    description="REST API for the local RAG pipeline (FAISS + MiniLM + Ollama/Mistral)",
    version="1.0.0",
)

# Serve the frontend from the project's static/ folder.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_DIR = os.path.join(BASE_DIR, "static")
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def serve_frontend():
    """Serve the main HTML page at http://localhost:8000"""
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


# Wide open for local dev. Tighten before deploying anywhere real.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response Schemas ──────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User's natural language question")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of chunks to retrieve")
    papers: List[str] = Field(default_factory=list, description="List of paper names to filter by (empty = all papers)")


class SourceChunk(BaseModel):
    chunk_id: str
    paper_name: str
    score: float
    text: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[SourceChunk]
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float


class HealthResponse(BaseModel):
    status: str
    ollama_reachable: bool


class UploadResponse(BaseModel):
    filename: str
    paper_name: str
    chunks_added: int
    total_chunks_in_index: int
    metadata: dict = Field(default_factory=dict)


# ── Helpers ─────────────────────────────────────────────────

def collect_metadata(results):
    """Extract metadata for every paper that appears in the results."""
    metadata_dict = {}
    for paper_name in {r["paper_name"] for r in results}:
        pdf_path = os.path.join(PDF_FOLDER, f"{paper_name}.pdf")
        if os.path.exists(pdf_path):
            raw_text = extract_text_from_pdf(pdf_path)
            metadata_dict[paper_name] = extract_metadata(pdf_path, raw_text)
    return {"papers": metadata_dict} if metadata_dict else None


# ── Endpoints ──────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health_check():
    """Liveness check + Ollama reachability (does NOT check FAISS index)."""
    ollama_ok = False
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        ollama_ok = r.status_code == 200
    except requests.exceptions.RequestException:
        ollama_ok = False

    return HealthResponse(status="ok", ollama_reachable=ollama_ok)


@app.post("/query", response_model=QueryResponse)
def query_rag(request: QueryRequest):
    """Hybrid retrieval -> LLM -> grounded answer + citations."""
    t0 = time.perf_counter()

    try:
        results = retrieve_hybrid(request.question.strip(), top_k=request.top_k, papers=request.papers)
    except (FileNotFoundError, RuntimeError):
        raise HTTPException(
            status_code=503,
            detail="FAISS index not found. Run setup_pipeline.py first (extract -> chunk -> embed).",
        )

    t1 = time.perf_counter()

    if not results:
        return QueryResponse(
            question=request.question,
            answer="No answer found. The question may be outside the scope of the loaded papers.",
            sources=[],
            retrieval_time_ms=round((t1 - t0) * 1000, 2),
            generation_time_ms=0.0,
            total_time_ms=round((t1 - t0) * 1000, 2),
        )

    context = format_retrieved_chunks(results)
    answer = ask_llm(request.question.strip(), context, collect_metadata(results))

    t2 = time.perf_counter()

    sources = [
        SourceChunk(
            chunk_id=r["chunk_id"],
            paper_name=r["paper_name"],
            score=r["hybrid_score"],
            text=r["text"],
        )
        for r in results
    ]

    return QueryResponse(
        question=request.question,
        answer=answer,
        sources=sources,
        retrieval_time_ms=round((t1 - t0) * 1000, 2),
        generation_time_ms=round((t2 - t1) * 1000, 2),
        total_time_ms=round((t2 - t0) * 1000, 2),
    )


@app.post("/stream")
async def stream_rag(request: QueryRequest):
    """Streaming RAG endpoint using Server-Sent Events (SSE)."""
    t0 = time.perf_counter()

    try:
        results = retrieve_hybrid(request.question.strip(), top_k=request.top_k, papers=request.papers)
    except (FileNotFoundError, RuntimeError):
        raise HTTPException(
            status_code=503,
            detail="FAISS index not found. Run setup_pipeline.py first.",
        )

    t1 = time.perf_counter()
    retrieval_time_ms = round((t1 - t0) * 1000, 2)

    if not results:
        async def empty_stream():
            yield f'data: {{"type":"chunk","text":"No answer found. The question may be outside the scope of the loaded papers."}}\n\n'
            yield f'data: {{"type":"done","retrieval_time_ms":{retrieval_time_ms},"generation_time_ms":0,"sources":[],"images":[]}}\n\n'

        return StreamingResponse(empty_stream(), media_type="text/event-stream")

    context = format_retrieved_chunks(results)
    metadata_response = collect_metadata(results)

    sources_json = json.dumps([
        {
            "chunk_id": r["chunk_id"],
            "paper_name": r["paper_name"],
            "score": r["hybrid_score"],
            "text": r["text"],
        }
        for r in results
    ])

    async def answer_stream():
        yield f'data: {{"type":"sources","data":{sources_json}}}\n\n'

        gen_t0 = time.perf_counter()
        answer = ask_llm(request.question.strip(), context, metadata_response)
        generation_time_ms = round((time.perf_counter() - gen_t0) * 1000, 2)

        words = answer.split()
        for i, word in enumerate(words):
            word_with_space = word if i == len(words) - 1 else word + " "
            payload = {"type": "chunk", "text": word_with_space}
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            await asyncio.sleep(0.01)

        yield f'data: {{"type":"done","retrieval_time_ms":{retrieval_time_ms},"generation_time_ms":{generation_time_ms},"images":[]}}\n\n'

    return StreamingResponse(answer_stream(), media_type="text/event-stream")


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    """Upload one PDF and add only its chunks to the existing index."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are accepted.")

    if os.path.basename(file.filename.replace("\\", "/")) != file.filename:
        raise HTTPException(status_code=400, detail="Invalid file name.")

    os.makedirs(PDF_FOLDER, exist_ok=True)
    save_path = os.path.join(PDF_FOLDER, file.filename)

    if os.path.exists(save_path):
        raise HTTPException(
            status_code=409,
            detail=f"A file named '{file.filename}' already exists. Rename it and try again.",
        )

    contents = await file.read()
    with open(save_path, "wb") as f:
        f.write(contents)

    try:
        clean = clean_text(extract_text_from_pdf(save_path))
    except Exception as e:
        os.remove(save_path)
        raise HTTPException(
            status_code=422,
            detail=f"Failed to extract text from PDF: {e}",
        )

    if not clean.strip():
        os.remove(save_path)
        raise HTTPException(
            status_code=422,
            detail="No extractable text found (likely a scanned/image-only PDF).",
        )

    paper_name = file.filename[:-4]
    new_chunks = [
        {
            "chunk_id": f"{paper_name}_chunk_{i}",
            "paper_name": paper_name,
            "text": chunk_text,
        }
        for i, chunk_text in enumerate(split_into_chunks(clean))
    ]

    index, _ = add_chunks_to_index(new_chunks)
    invalidate_cache()

    return UploadResponse(
        filename=file.filename,
        paper_name=paper_name,
        chunks_added=len(new_chunks),
        total_chunks_in_index=index.ntotal,
        metadata={"title": paper_name, "authors": [], "year": None, "venue": None, "images": []},
    )


@app.get("/list-papers")
def list_papers():
    """List all PDFs in data/ without the .pdf extension."""
    os.makedirs(PDF_FOLDER, exist_ok=True)
    pdf_files = [f[:-4] for f in os.listdir(PDF_FOLDER) if f.endswith(".pdf")]
    return {"papers": sorted(pdf_files)}


@app.post("/delete-paper")
def delete_paper(paper_name: str = Query(..., description="Paper name without .pdf extension")):
    """Delete a PDF, its extracted text and its chunks in the index."""
    if not paper_name:
        raise HTTPException(status_code=400, detail="paper_name query parameter is required.")

    if os.path.basename(paper_name.replace("\\", "/")) != paper_name:
        raise HTTPException(status_code=400, detail="Invalid paper name.")

    pdf_path = os.path.join(PDF_FOLDER, f"{paper_name}.pdf")

    if not os.path.exists(pdf_path):
        raise HTTPException(status_code=404, detail=f"Paper '{paper_name}' not found.")

    try:
        os.remove(pdf_path)
        txt_path = os.path.join("processed", f"{paper_name}.txt")
        if os.path.exists(txt_path):
            os.remove(txt_path)
        remove_paper_from_index(paper_name)
        invalidate_cache()
        return {"message": f"Deleted '{paper_name}.pdf' successfully."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete paper: {str(e)}")


@app.get("/get-pdf/{paper_name}")
def get_pdf(paper_name: str):
    """Stream PDF file for viewing in browser"""
    pdf_path = os.path.join(PDF_FOLDER, f"{paper_name}.pdf")

    if not os.path.exists(pdf_path):
        raise HTTPException(status_code=404, detail=f"PDF '{paper_name}' not found.")

    return FileResponse(pdf_path, media_type="application/pdf")