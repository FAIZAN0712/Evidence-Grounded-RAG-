
# ============================================================
# FILE: src/api.py
# PURPOSE: FastAPI backend — REST layer over the RAG pipeline
#          (hybrid_retrieve.py + llm.py).
#
# Run from project ROOT:
#   uvicorn src.api:app --reload --port 8000
#
# Docs:
#   http://localhost:8000/docs
# ============================================================

import os
import time
import json
import asyncio
import requests

from pathlib import Path
from typing import List

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .hybrid_retrieve import (
    retrieve_hybrid,
    invalidate_cache,
    format_retrieved_chunks,
)
from . import llm as llm_module
from .extract import (
    extract_text_from_pdf,
    clean_text,
    PDF_FOLDER,
    extract_metadata,
)
from .chunk import split_into_chunks
from .embed import add_chunks_to_index


# ------------------------------------------------------------
# LLM configuration
# ------------------------------------------------------------

ask_llm = llm_module.ask_llm

NO_ANSWER_MSG = getattr(
    llm_module,
    "NO_ANSWER_MSG",
    "No answer found. The question may be outside the scope "
    "of the loaded papers.",
)


# ------------------------------------------------------------
# Application setup
# ------------------------------------------------------------

app = FastAPI(
    title="Evidence-Grounded RAG API",
    description=(
        "REST API for a local RAG pipeline "
        "(FAISS + MiniLM + Ollama/Mistral)"
    ),
    version="1.0.1",
)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
PDF_DIR = Path(PDF_FOLDER).resolve()

STATIC_DIR.mkdir(parents=True, exist_ok=True)
PDF_DIR.mkdir(parents=True, exist_ok=True)

app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static",
)


@app.get("/")
def serve_frontend():
    """Serve the frontend HTML page."""

    index_path = STATIC_DIR / "index.html"

    if not index_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Frontend file static/index.html was not found.",
        )

    return FileResponse(str(index_path))


# Local development configuration.
# Restrict allow_origins before deploying to a network or the internet.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------
# Request / response schemas
# ------------------------------------------------------------

class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        description="User's natural-language question",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of chunks to retrieve",
    )
    papers: List[str] = Field(
        default_factory=list,
        description="Paper names to filter by; empty means all papers",
    )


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


# ------------------------------------------------------------
# Shared helpers
# ------------------------------------------------------------

def validate_paper_name(paper_name: str) -> str:
    """
    Validate a paper name without its .pdf extension.

    Reject path separators and traversal attempts before using
    the name to construct a filesystem path.
    """

    name = paper_name.strip()

    if (
        not name
        or name in {".", ".."}
        or "/" in name
        or "\\" in name
        or "\x00" in name
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid paper name.",
        )

    return name


def get_pdf_path(paper_name: str) -> Path:
    """Return a validated PDF path contained within PDF_DIR."""

    safe_name = validate_paper_name(paper_name)
    pdf_path = (PDF_DIR / f"{safe_name}.pdf").resolve()

    if pdf_path.parent != PDF_DIR:
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF path.",
        )

    return pdf_path


def get_paper_metadata(paper_names):
    """
    Extract metadata for retrieved papers.

    Metadata extraction failures should not prevent the RAG
    pipeline from answering a question.
    """

    metadata_dict = {}

    for paper_name in set(paper_names):
        try:
            pdf_path = get_pdf_path(paper_name)

            if not pdf_path.is_file():
                continue

            raw_text = extract_text_from_pdf(str(pdf_path))
            metadata = extract_metadata(str(pdf_path), raw_text)

            metadata_dict[paper_name] = metadata or {}

        except Exception:
            # Metadata is supplementary; retrieval can still proceed.
            continue

    return {"papers": metadata_dict} if metadata_dict else None


def get_source_score(result):
    """Use reranking score when available, otherwise hybrid score."""

    return result.get(
        "rerank_score",
        result.get("hybrid_score", 0.0),
    )


def serialize_sources(results, answer):
    """Return sources unless the LLM explicitly refused to answer."""

    if answer == NO_ANSWER_MSG:
        return []

    return [
        {
            "chunk_id": result["chunk_id"],
            "paper_name": result["paper_name"],
            "score": get_source_score(result),
            "text": result["text"],
        }
        for result in results
    ]


def sse_event(data):
    """Encode one Server-Sent Event."""

    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


# ------------------------------------------------------------
# Health check
# ------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health_check():
    """
    Check whether the API is responding and Ollama is reachable.

    This does not verify that the FAISS index is ready.
    """

    ollama_ok = False

    try:
        response = requests.get(
            "http://localhost:11434/api/tags",
            timeout=2,
        )
        ollama_ok = response.status_code == 200

    except requests.RequestException:
        ollama_ok = False

    return HealthResponse(
        status="ok",
        ollama_reachable=ollama_ok,
    )


# ------------------------------------------------------------
# Query endpoint
# ------------------------------------------------------------

@app.post("/query", response_model=QueryResponse)
def query_rag(request: QueryRequest):
    """
    Retrieve relevant chunks using hybrid search and generate
    an evidence-grounded answer with source information.
    """

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty.",
        )

    t0 = time.perf_counter()

    try:
        results = retrieve_hybrid(
            question,
            top_k=request.top_k,
            papers=request.papers,
        )

    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "FAISS index unavailable. Run setup_pipeline.py "
                "to create the index."
            ),
        ) from exc

    t1 = time.perf_counter()

    retrieval_time_ms = round((t1 - t0) * 1000, 2)

    if not results:
        return QueryResponse(
            question=question,
            answer=NO_ANSWER_MSG,
            sources=[],
            retrieval_time_ms=retrieval_time_ms,
            generation_time_ms=0.0,
            total_time_ms=retrieval_time_ms,
        )

    context = format_retrieved_chunks(results)

    paper_names = [
        result["paper_name"]
        for result in results
    ]

    metadata_response = get_paper_metadata(paper_names)

    try:
        answer = ask_llm(
            question,
            context,
            metadata_response,
        )

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail="Failed to generate an answer using the LLM.",
        ) from exc

    t2 = time.perf_counter()

    sources = [
        SourceChunk(**source)
        for source in serialize_sources(results, answer)
    ]

    return QueryResponse(
        question=question,
        answer=answer,
        sources=sources,
        retrieval_time_ms=retrieval_time_ms,
        generation_time_ms=round((t2 - t1) * 1000, 2),
        total_time_ms=round((t2 - t0) * 1000, 2),
    )


# ------------------------------------------------------------
# Streaming query endpoint
# ------------------------------------------------------------

@app.post("/stream")
async def stream_rag(request: QueryRequest):
    """
    Server-Sent Events endpoint.

    Event types:
      chunk   - answer text
      sources - retrieved source chunks
      done    - timing information and images
    """

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty.",
        )

    t0 = time.perf_counter()

    try:
        # Retrieval may involve blocking model/index operations.
        results = await asyncio.to_thread(
            retrieve_hybrid,
            question,
            top_k=request.top_k,
            papers=request.papers,
        )

    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(
            status_code=503,
            detail="FAISS index unavailable. Run setup_pipeline.py first.",
        ) from exc

    t1 = time.perf_counter()
    retrieval_time_ms = round((t1 - t0) * 1000, 2)

    # Initialize on every path so it is always defined.
    images_list = []

    if not results:

        async def empty_stream():
            yield sse_event({
                "type": "chunk",
                "text": NO_ANSWER_MSG,
            })
            yield sse_event({
                "type": "sources",
                "data": [],
            })
            yield sse_event({
                "type": "done",
                "retrieval_time_ms": retrieval_time_ms,
                "generation_time_ms": 0,
                "images": [],
            })

        return StreamingResponse(
            empty_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    context = format_retrieved_chunks(results)

    paper_names = [
        result["paper_name"]
        for result in results
    ]

    metadata_response = await asyncio.to_thread(
        get_paper_metadata,
        paper_names,
    )

    async def answer_stream():
        gen_t0 = time.perf_counter()

        try:
            answer = await asyncio.to_thread(
                ask_llm,
                question,
                context,
                metadata_response,
            )

        except Exception:
            # Avoid exposing internal exception details to the client.
            yield sse_event({
                "type": "error",
                "message": "Failed to generate an answer using the LLM.",
            })
            yield sse_event({
                "type": "done",
                "retrieval_time_ms": retrieval_time_ms,
                "generation_time_ms": round(
                    (time.perf_counter() - gen_t0) * 1000,
                    2,
                ),
                "images": [],
            })
            return

        generation_time_ms = round(
            (time.perf_counter() - gen_t0) * 1000,
            2,
        )

        sources = serialize_sources(results, answer)

        # Send sources first, preserving the existing frontend protocol.
        yield sse_event({
            "type": "sources",
            "data": sources,
        })

        for index, word in enumerate(answer.split()):
            text = word if index == len(answer.split()) - 1 else word + " "

            yield sse_event({
                "type": "chunk",
                "text": text,
            })

            await asyncio.sleep(0.01)

        yield sse_event({
            "type": "done",
            "retrieval_time_ms": retrieval_time_ms,
            "generation_time_ms": generation_time_ms,
            "images": images_list,
        })

    return StreamingResponse(
        answer_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ------------------------------------------------------------
# PDF upload endpoint
# ------------------------------------------------------------

@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    """
    Save a PDF, extract and clean its text, chunk it, and add
    new chunks to the existing FAISS index.
    """

    original_filename = file.filename or ""
    supplied_name = Path(original_filename.replace("\\", "/")).name

    if not supplied_name.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only .pdf files are accepted.",
        )

    # Normalize extension to lowercase for consistent lookup.
    paper_name = supplied_name[:-4].strip()

    if (
        not paper_name
        or paper_name in {".", ".."}
        or "\x00" in paper_name
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF filename.",
        )

    filename = f"{paper_name}.pdf"
    save_path = get_pdf_path(paper_name)

    if save_path.exists():
        raise HTTPException(
            status_code=409,
            detail=(
                f"A file named '{filename}' already exists. "
                "Rename it and try again."
            ),
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    # Basic PDF signature check; this is not a full PDF validation.
    if not contents.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file does not have a valid PDF signature.",
        )

    try:
        with save_path.open("xb") as output_file:
            output_file.write(contents)

    except FileExistsError as exc:
        raise HTTPException(
            status_code=409,
            detail="A PDF with that filename already exists.",
        ) from exc

    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail="Could not save the uploaded PDF.",
        ) from exc

    try:
        raw_text = await asyncio.to_thread(
            extract_text_from_pdf,
            str(save_path),
        )

        clean = clean_text(raw_text or "")

        if not clean.strip():
            raise HTTPException(
                status_code=422,
                detail=(
                    "No extractable text found. "
                    "The PDF may be scanned or image-only."
                ),
            )

        chunk_texts = split_into_chunks(clean)

        if not chunk_texts:
            raise HTTPException(
                status_code=422,
                detail="No text chunks could be created from the PDF.",
            )

        new_chunks = [
            {
                "chunk_id": f"{paper_name}_chunk_{i}",
                "paper_name": paper_name,
                "text": chunk_text,
            }
            for i, chunk_text in enumerate(chunk_texts)
        ]

        # Preserve the existing indexing function's return contract.
        index, all_chunks = await asyncio.to_thread(
            add_chunks_to_index,
            new_chunks,
        )

        invalidate_cache()

        # Metadata is supplementary and should not invalidate indexing.
        try:
            metadata = await asyncio.to_thread(
                extract_metadata,
                str(save_path),
                raw_text,
            )
            metadata = metadata or {}

        except Exception:
            metadata = {}

        metadata_response = {
            "title": metadata.get("title") or paper_name,
            "authors": metadata.get("authors") or [],
            "year": metadata.get("year"),
            "venue": metadata.get("venue"),
            "images": [],
        }

        return UploadResponse(
            filename=filename,
            paper_name=paper_name,
            chunks_added=len(new_chunks),
            total_chunks_in_index=index.ntotal,
            metadata=metadata_response,
        )

    except HTTPException:
        # Remove the newly saved PDF if extraction or validation failed.
        # Do not automatically delete it after an indexing error because
        # the index may have been partially updated.
        if save_path.exists():
            save_path.unlink(missing_ok=True)
        raise

    except Exception as exc:
        # Keep the PDF if indexing may already have changed the index.
        # This avoids silently creating a file/index inconsistency.
        raise HTTPException(
            status_code=500,
            detail=(
                "PDF processing or indexing failed. Check the server "
                "logs and verify the FAISS index before retrying."
            ),
        ) from exc

    finally:
        await file.close()


# ------------------------------------------------------------
# List available papers
# ------------------------------------------------------------

@app.get("/list-papers")
def list_papers():
    """
    List PDF files in the configured data directory.
    Returns paper names without the .pdf extension.
    """

    PDF_DIR.mkdir(parents=True, exist_ok=True)

    papers = sorted(
        path.stem
        for path in PDF_DIR.iterdir()
        if path.is_file() and path.suffix.lower() == ".pdf"
    )

    return {"papers": papers}


# ------------------------------------------------------------
# Delete a paper
# ------------------------------------------------------------

@app.post("/delete-paper")
def delete_paper(
    paper_name: str = Query(
        ...,
        min_length=1,
        description="Paper name without the .pdf extension",
    ),
):
    """
    Delete a PDF and invalidate the retrieval cache.

    IMPORTANT:
    Removing the PDF alone does not remove its vectors from FAISS.
    A full index rebuild or a supported vector-deletion operation
    is required to guarantee that deleted papers disappear from search.
    """

    pdf_path = get_pdf_path(paper_name)

    if not pdf_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Paper '{paper_name}' was not found.",
        )

    try:
        pdf_path.unlink()
        invalidate_cache()

        return {
            "message": f"Deleted '{pdf_path.name}' successfully.",
            "warning": (
                "If the FAISS index stores this paper's chunks, rebuild "
                "the index to remove those chunks from retrieval."
            ),
        }

    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail="Failed to delete the PDF file.",
        ) from exc


# ------------------------------------------------------------
# Serve a PDF
# ------------------------------------------------------------

@app.get("/get-pdf/{paper_name}")
def get_pdf(paper_name: str):
    """Stream a stored PDF for viewing in the browser."""

    pdf_path = get_pdf_path(paper_name)

    if not pdf_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"PDF '{paper_name}' was not found.",
        )

    return FileResponse(
        str(pdf_path),
        media_type="application/pdf",
        filename=pdf_path.name,
        content_disposition_type="inline",
    )
