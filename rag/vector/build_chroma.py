"""Embed the validated paper chunks into a local Chroma collection."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import chromadb
import torch

os.environ["HF_HUB_OFFLINE"] = "1"
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "data" / "clean_chunks"
DEFAULT_STORE = ROOT / "data" / "chroma_db"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "football_papers_bge_small_v1"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_chunks(source: Path) -> list[dict]:
    chunks: list[dict] = []
    ids: set[str] = set()
    for path in sorted(source.rglob("*.jsonl")):
        with path.open("r", encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
                chunk_id = str(chunk.get("chunk_id") or "").strip()
                if not chunk_id or chunk_id in ids:
                    raise ValueError(f"Missing or duplicate chunk_id at {path}:{line_number}")
                if not all(str(chunk.get(key) or "").strip() for key in ("text", "title", "section")):
                    raise ValueError(f"Missing text/title/section at {path}:{line_number}; run Phase 1 validation first.")
                ids.add(chunk_id)
                chunks.append(chunk)
    if not chunks:
        raise ValueError(f"No JSONL chunks found in {source}")
    return chunks


def embedding_input(chunk: dict) -> str:
    """Contextualize only the vector input; Chroma stores the original raw text."""
    if chunk.get("embedding_text"):
        return str(chunk["embedding_text"])
    title = str(chunk["title"]).strip()
    section = str(chunk["section"]).strip()
    return f"{title} | {section}\n{chunk['text']}"


def build(source: Path = DEFAULT_SOURCE, store_path: Path = DEFAULT_STORE,
          batch_size: int = 24, device: str = "auto",
          collection_name: str = COLLECTION_NAME) -> int:
    chunks = load_chunks(source)
    selected_device = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
    if selected_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot see a CUDA GPU.")
    print(f"Loading {MODEL_NAME} on {selected_device}; model downloads are disabled in this builder.")
    model = SentenceTransformer(MODEL_NAME, device=selected_device)
    model.max_seq_length = 512

    client = chromadb.PersistentClient(path=str(store_path))
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": MODEL_NAME,
            "corpus": "canonical football paper chunks",
            "corpus_version": "paper-chunks-2026-10-15-v1",
            "split_strategy": "target_450_overlap_50",
        },
    )

    total = len(chunks)
    for offset in range(0, total, batch_size):
        batch = chunks[offset : offset + batch_size]
        vectors = model.encode(
            [embedding_input(chunk) for chunk in batch],
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        metadatas = []
        for chunk in batch:
            metadatas.append({
                "document": str(chunk.get("document") or ""),
                "title": str(chunk.get("title") or ""),
                "section": str(chunk.get("section") or ""),
                "page_start": int(chunk["page_start"]),
                "page_end": int(chunk["page_end"]),
                "chunk_index": int(chunk.get("chunk_index", 0)),
                "content_types": ",".join(chunk.get("content_types") or []),
                "parent_chunk_id": str(chunk.get("parent_chunk_id") or chunk["chunk_id"]),
                "part_index": int(chunk.get("part_index", 1)),
                "part_count": int(chunk.get("part_count", 1)),
                "source_char_start": int(chunk.get("source_char_start", 0)),
                "source_char_end": int(chunk.get("source_char_end", len(str(chunk.get("text") or "")))),
                "table_needs_review": int(chunk.get("table_needs_review", 0)),
                "embedding_token_count": int(chunk.get("embedding_token_count", 0)),
            })
        collection.upsert(
            ids=[str(chunk["chunk_id"]) for chunk in batch],
            embeddings=vectors.tolist(),
            documents=[str(chunk["text"]) for chunk in batch],
            metadatas=metadatas,
        )
        done = min(offset + len(batch), total)
        if done == total or done % 480 < batch_size:
            print(f"Stored {done:,}/{total:,} chunks", flush=True)

    print(f"Chroma collection: {collection_name}")
    print(f"Persistent folder: {store_path}")
    print(f"Stored count: {collection.count():,}")
    return collection.count()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--collection", default=COLLECTION_NAME)
    args = parser.parse_args()
    build(args.source, args.store, args.batch_size, args.device, args.collection)


if __name__ == "__main__":
    main()
