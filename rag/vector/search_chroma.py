"""Quick semantic search against the local football-paper Chroma database."""

from __future__ import annotations

import argparse
from pathlib import Path

import chromadb
import torch
from sentence_transformers import SentenceTransformer

from rag.vector.build_chroma import COLLECTION_NAME, DEFAULT_STORE, MODEL_NAME, QUERY_PREFIX


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="A natural-language question about football research")
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    client = chromadb.PersistentClient(path=str(args.store))
    collection = client.get_collection(COLLECTION_NAME)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(MODEL_NAME, device=device)
    query_vector = model.encode(QUERY_PREFIX + args.query, normalize_embeddings=True).tolist()
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(args.top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    for rank, (text, metadata, distance) in enumerate(zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ), start=1):
        print(f"\n{rank}. {metadata['title']} (pages {metadata['page_start']}–{metadata['page_end']})")
        print(f"   Section: {metadata['section']} | cosine distance: {distance:.4f}")
        print(f"   {text[:700]}{'…' if len(text) > 700 else ''}")


if __name__ == "__main__":
    main()
