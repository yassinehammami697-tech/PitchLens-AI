"""Show a few stored Chroma chunks and their embedding vectors."""

from __future__ import annotations

import argparse
from pathlib import Path

import chromadb

from rag.vector.build_chroma import COLLECTION_NAME, DEFAULT_STORE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()

    client = chromadb.PersistentClient(path=str(args.store))
    collection = client.get_collection(COLLECTION_NAME)
    print(f"Database folder: {args.store.resolve()}")
    print(f"Collection:      {COLLECTION_NAME}")
    print(f"Stored chunks:   {collection.count():,}")

    rows = collection.get(limit=args.limit, include=["documents", "metadatas", "embeddings"])
    vectors = rows.get("embeddings")
    for index, chunk_id in enumerate(rows["ids"]):
        metadata = rows["metadatas"][index]
        vector = vectors[index].tolist() if hasattr(vectors[index], "tolist") else list(vectors[index])
        print(f"\nChunk ID: {chunk_id}")
        print(f"Paper:    {metadata['title']}")
        print(f"Pages:    {metadata['page_start']}–{metadata['page_end']}")
        print(f"Section:  {metadata['section']}")
        print(f"Text:     {rows['documents'][index][:300]}…")
        print(f"Vector:   {len(vector)} numbers; first 8 = {[round(float(x), 4) for x in vector[:8]]}")


if __name__ == "__main__":
    main()
