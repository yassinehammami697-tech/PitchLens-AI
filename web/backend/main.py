"""FastAPI server that connects the website to the existing local RAG system."""

from __future__ import annotations

import os
import json
import sqlite3
import urllib.error
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
DB = Path(os.environ.get("RAG_SQLITE_DB", ROOT / "data" / "index" / "chunks_bge_small_split_v2.db"))
CHROMA = Path(os.environ.get("RAG_CHROMA_PATH", ROOT / "data" / "chroma_db_bge_small_split_v2"))
COLLECTION = os.environ.get("RAG_CHROMA_COLLECTION", "football_papers_bge_small_split_v2")
ANSWER_MODEL = os.environ.get("RAG_ANSWER_MODEL", "gemma3:4b")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
PAPER_CATALOG = ROOT / "web" / "data" / "paper_catalog.json"

app = FastAPI(
    title="Football Research Copilot API",
    description="Local API for football paper search and Gemma answers.",
    version="0.1.0",
)
app.mount("/assets", StaticFiles(directory=FRONTEND), name="assets")


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)


@lru_cache(maxsize=1)
def get_retriever() -> Any:
    """Load the heavier search stack only when the first question is asked."""
    from rag.retrieval import HybridRetriever

    if not DB.exists():
        raise RuntimeError(f"The local paper index was not found: {DB}")
    return HybridRetriever(DB, CHROMA, collection_name=COLLECTION)


@app.get("/", include_in_schema=False)
def homepage() -> FileResponse:
    return FileResponse(FRONTEND / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "app": "Football Research Copilot"}


@app.get("/api/status")
def status() -> dict[str, Any]:
    installed = False
    try:
        request = urllib.request.Request(f"{OLLAMA_HOST}/api/tags")
        with urllib.request.urlopen(request, timeout=2) as response:
            models = json.loads(response.read().decode("utf-8")).get("models", [])
        installed = any(model.get("name") == ANSWER_MODEL for model in models)
    except (urllib.error.URLError, TimeoutError, ValueError):
        pass

    document_count = 0
    chunk_count = 0
    if DB.exists():
        try:
            with sqlite3.connect(DB) as connection:
                chunk_count = int(connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
                document_count = int(connection.execute("SELECT COUNT(DISTINCT document) FROM chunks").fetchone()[0])
        except sqlite3.Error:
            pass

    return {
        "local_only": True,
        "answer_model": ANSWER_MODEL,
        "ollama_model_installed": installed,
        "paper_count": document_count,
        "chunk_count": chunk_count,
    }


@app.get("/api/library")
def library(q: str = "", limit: int = 12, offset: int = 0) -> dict[str, Any]:
    if not DB.exists():
        return {"papers": [], "total": 0}
    limit = max(1, min(limit, 48))
    offset = max(0, offset)
    query = f"%{q.strip()}%"
    try:
        with sqlite3.connect(DB) as connection:
            total = int(connection.execute(
                "SELECT COUNT(*) FROM (SELECT document FROM chunks WHERE title LIKE ? GROUP BY document)",
                (query,),
            ).fetchone()[0])
            rows = connection.execute(
                """SELECT title, document, COUNT(*) AS chunk_count
                   FROM chunks WHERE title LIKE ? GROUP BY title, document
                   ORDER BY title COLLATE NOCASE LIMIT ? OFFSET ?""",
                (query, limit, offset),
            ).fetchall()
    except sqlite3.Error as exc:
        raise HTTPException(status_code=503, detail="The local paper list could not be read.") from exc

    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "papers": [
            {
                "title": title or document,
                "document": document,
                "chunk_count": chunk_count,
                "pdf_url": f"/api/papers/{quote(document, safe='')}/pdf",
            }
            for title, document, chunk_count in rows
        ],
    }


@app.get("/api/papers/{document}/pdf")
def paper_pdf(document: str) -> FileResponse:
    if not PAPER_CATALOG.exists():
        raise HTTPException(status_code=503, detail="The paper catalog has not been built yet.")
    try:
        catalog = json.loads(PAPER_CATALOG.read_text(encoding="utf-8"))
        paper = next((item for item in catalog.get("papers", []) if item.get("document") == document), None)
        path = (ROOT / paper["pdf_relative_path"]).resolve() if paper else None
        paper_root = (ROOT / "parsed_output").resolve()
        if not path or not path.is_relative_to(paper_root) or not path.is_file():
            raise HTTPException(status_code=404, detail="That paper PDF was not found.")
    except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=503, detail="The local paper catalog could not be read.") from exc
    return FileResponse(path, media_type="application/pdf", filename=path.name, content_disposition_type="inline")


@app.post("/api/chat")
def chat(request: ChatRequest) -> dict[str, Any]:
    try:
        from rag.generate import answer

        result = answer(request.question.strip(), get_retriever(), model=ANSWER_MODEL)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="The local RAG system could not answer this question.") from exc

    sources = []
    for source in result.get("sources", []):
        sources.append({
            "chunk_id": source.get("chunk_id", ""),
            "title": source.get("title") or source.get("document") or "Football research paper",
            "document": source.get("document", ""),
            "section": source.get("section", ""),
            "page_start": source.get("page_start"),
            "page_end": source.get("page_end"),
            "text": source.get("text", ""),
            "part_index": source.get("part_index", 1),
            "part_count": source.get("part_count", 1),
            "pdf_url": f"/api/papers/{quote(source.get('document', ''), safe='')}/pdf",
        })

    return {
        "answer": result.get("answer", "I could not prepare an answer."),
        "sources": sources,
        "citation_warning": bool(result.get("citation_warning")),
        "needs_clarification": bool(result.get("needs_clarification")),
    }
