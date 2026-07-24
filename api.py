"""
Public demo API — upload a PDF, ask questions about it.

Wraps the existing RAG pipeline (rag/pdf_loader, rag/embedder, rag/vector_store)
with a Groq-backed answer step (rag/qa_chain.ask_groq) instead of local Ollama,
so it can run as a public endpoint. The local Kokoro TTS "podcast" feature is
intentionally not exposed here — heavy model download, not worth it for a demo.

Run with:
    uvicorn api:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import uuid
from pathlib import Path
from typing import AsyncIterator, Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

from rag.embedder import Embedder
from rag.pdf_loader import load_and_chunk
from rag.qa_chain import rag_answer_groq
from rag.vector_store import VectorStore

logger = logging.getLogger(__name__)

MAX_PDF_BYTES = 15 * 1024 * 1024  # 15 MB
MAX_CHUNKS = 500

limiter = Limiter(key_func=get_remote_address)

app = FastAPI(title="notebook-agent demo API")
app.state.limiter = limiter
app.add_exception_handler(
    RateLimitExceeded,
    lambda request, exc: JSONResponse(
        {"error": "Too many requests — please wait a minute and try again."}, status_code=429
    ),
)
app.add_middleware(SlowAPIMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://vrnarenkumar.github.io",
        "http://localhost:5183",
        "http://localhost:5173",
    ],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

# In-memory per-session state. Fine for a single free-tier instance demo;
# sessions are lost on restart/idle-sleep — acceptable for this use case.
_sessions: dict[str, dict] = {}
_embedder: Optional[Embedder] = None


def _get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder


def _event(**kwargs) -> str:
    return json.dumps(kwargs) + "\n"


async def _process_upload(pdf_bytes: bytes, filename: str) -> AsyncIterator[str]:
    # Note: upload/embed/index never touch the LLM, so no GROQ_API_KEY check here —
    # that only matters once /ask tries to generate an answer.
    tmp_path: Optional[str] = None
    try:
        yield _event(
            step=1, total=3, label="Extracting text & chunking PDF", tech=["PyMuPDF"], status="running"
        )
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(pdf_bytes)
            tmp_path = tmp.name

        chunks = await asyncio.to_thread(load_and_chunk, tmp_path, 500, 50)
        if not chunks:
            yield _event(
                step=1,
                total=3,
                label="Extracting text & chunking PDF",
                tech=["PyMuPDF"],
                status="error",
                detail="No text could be extracted from this PDF (it may be a scanned image).",
            )
            return
        if len(chunks) > MAX_CHUNKS:
            chunks = chunks[:MAX_CHUNKS]
        yield _event(
            step=1,
            total=3,
            label="Extracting text & chunking PDF",
            tech=["PyMuPDF"],
            status="done",
            detail=f"{len(chunks)} chunks",
        )

        yield _event(step=2, total=3, label="Embedding chunks", tech=["sentence-transformers"], status="running")
        embedder = await asyncio.to_thread(_get_embedder)
        embeddings = await asyncio.to_thread(embedder.embed, chunks)
        yield _event(
            step=2,
            total=3,
            label="Embedding chunks",
            tech=["sentence-transformers"],
            status="done",
            detail=f"{embeddings.shape[0]} vectors",
        )

        yield _event(step=3, total=3, label="Indexing in FAISS", tech=["FAISS"], status="running")
        store = VectorStore(embedding_dim=embeddings.shape[1])
        store.add(chunks, embeddings)
        yield _event(step=3, total=3, label="Indexing in FAISS", tech=["FAISS"], status="done")

        session_id = uuid.uuid4().hex
        _sessions[session_id] = {"embedder": embedder, "store": store, "doc_name": filename}

        yield _event(type="result", session_id=session_id, doc_name=filename, chunk_count=len(chunks))
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)


@app.post("/upload")
@limiter.limit("10/minute")
async def upload(request: Request, file: UploadFile = File(...)):
    if file.content_type != "application/pdf" and not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a PDF file.")

    pdf_bytes = await file.read()
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise HTTPException(400, "PDF is too large for the demo (max 15 MB).")

    return StreamingResponse(_process_upload(pdf_bytes, file.filename or "document.pdf"), media_type="application/x-ndjson")


class AskRequest(BaseModel):
    session_id: str
    question: str
    top_k: int = 5


async def _process_ask(session_id: str, question: str, top_k: int) -> AsyncIterator[str]:
    session = _sessions.get(session_id)
    if not session:
        yield _event(type="error", message="Session not found — please upload the PDF again.")
        return

    if not os.getenv("GROQ_API_KEY"):
        yield _event(type="error", message="Demo server is misconfigured (missing GROQ_API_KEY).")
        return

    embedder: Embedder = session["embedder"]
    store: VectorStore = session["store"]
    top_k = max(1, min(10, top_k))

    yield _event(step=1, total=3, label="Embedding question", tech=["sentence-transformers"], status="running")
    query_vec = await asyncio.to_thread(embedder.embed_one, question)
    yield _event(step=1, total=3, label="Embedding question", tech=["sentence-transformers"], status="done")

    yield _event(step=2, total=3, label="Searching vector index", tech=["FAISS"], status="running")
    results = await asyncio.to_thread(store.search, query_vec, top_k)
    yield _event(
        step=2,
        total=3,
        label="Searching vector index",
        tech=["FAISS"],
        status="done",
        detail=f"{len(results)} chunks retrieved",
    )

    yield _event(step=3, total=3, label="Generating answer", tech=["Groq — Llama 3.1"], status="running")
    answer, sources = await asyncio.to_thread(rag_answer_groq, question, results)
    yield _event(step=3, total=3, label="Generating answer", tech=["Groq — Llama 3.1"], status="done")

    yield _event(type="result", answer=answer, sources=sources)


@app.post("/ask")
@limiter.limit("15/minute")
async def ask(request: Request, body: AskRequest):
    return StreamingResponse(
        _process_ask(body.session_id, body.question, body.top_k), media_type="application/x-ndjson"
    )


@app.get("/health")
async def health():
    return {"status": "ok"}
