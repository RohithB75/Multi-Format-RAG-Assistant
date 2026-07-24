"""
FastAPI backend for the RAG system.

Endpoints:
  POST /upload      - upload one or more documents, ingest into Chroma
  POST /query        - ask a question, get an answer grounded in uploads
  GET  /sources      - list currently ingested document names
  DELETE /reset       - clear the entire collection
"""
import os
import shutil
import time

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.core.config import UPLOAD_DIR, INITIAL_RETRIEVE_K, RERANK_TOP_K
from app.ingestion.loader import load_and_chunk
from app.core.vectorstore import add_chunks, query_chunks, list_sources, clear_collection
from app.core.reranker import rerank
from app.core.generator import rewrite_query, generate_answer

app = FastAPI(title="Multi-Format RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str
    use_query_rewrite: bool = True


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    rewritten_query: str | None = None
    latency_seconds: float


@app.post("/upload")
async def upload_documents(files: list[UploadFile] = File(...)):
    ingested = []
    errors = []

    for upload in files:
        dest_path = os.path.join(UPLOAD_DIR, upload.filename)
        try:
            with open(dest_path, "wb") as f:
                shutil.copyfileobj(upload.file, f)

            chunks = load_and_chunk(dest_path, source_name=upload.filename)
            if not chunks:
                errors.append({"file": upload.filename, "error": "No extractable text found"})
                continue

            add_chunks(chunks)
            ingested.append({"file": upload.filename, "chunks": len(chunks)})

        except Exception as e:
            errors.append({"file": upload.filename, "error": str(e)})

    if not ingested and errors:
        raise HTTPException(status_code=400, detail=errors)

    return {"ingested": ingested, "errors": errors}


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    start = time.time()

    search_query = rewrite_query(request.question) if request.use_query_rewrite else request.question

    candidates = query_chunks(search_query, top_k=INITIAL_RETRIEVE_K)
    top_chunks = rerank(request.question, candidates, top_k=RERANK_TOP_K)

    answer = generate_answer(request.question, top_chunks)

    sources = [
        {"source": c["source"], "page": c["page"], "score": round(c.get("rerank_score", 0), 3)}
        for c in top_chunks
    ]

    return QueryResponse(
        answer=answer,
        sources=sources,
        rewritten_query=search_query if request.use_query_rewrite else None,
        latency_seconds=round(time.time() - start, 2),
    )


@app.get("/sources")
async def get_sources():
    return {"sources": list_sources()}


@app.delete("/reset")
async def reset():
    clear_collection()
    return {"status": "cleared"}


@app.get("/health")
async def health():
    return {"status": "ok"}
