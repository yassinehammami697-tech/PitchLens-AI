"""Build a compact cosine-search index for the canonical paper chunks.

The encoder runs on CPU by default so it also works on modest GPUs and laptops.
Install the optional dependencies with ``pip install -r requirements-rag.txt``.
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "index" / "chunks.db"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build(db_path: Path = DB, model_name: str = DEFAULT_MODEL, batch_size: int = 64) -> int:
    model = SentenceTransformer(model_name, device="cpu")
    with sqlite3.connect(db_path) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS chunk_embeddings (
            chunk_id TEXT PRIMARY KEY REFERENCES chunks(chunk_id),
            model TEXT NOT NULL, dimensions INTEGER NOT NULL, vector BLOB NOT NULL
        )""")
        rows = con.execute("SELECT chunk_id, embedding_text FROM chunks ORDER BY chunk_id").fetchall()
        if not rows:
            raise RuntimeError(f"No chunks found in {db_path}; build the corpus index first.")
        con.execute("DELETE FROM chunk_embeddings")
        count = 0
        for offset in range(0, len(rows), batch_size):
            batch = rows[offset : offset + batch_size]
            vectors = model.encode(
                [row[1] for row in batch], batch_size=batch_size,
                normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False,
            ).astype("float32")
            con.executemany(
                "INSERT INTO chunk_embeddings VALUES (?, ?, ?, ?)",
                [(row[0], model_name, vectors.shape[1], vector.tobytes()) for row, vector in zip(batch, vectors)],
            )
            count += len(batch)
            if count % 1000 < batch_size or count == len(rows):
                print(f"Embedded {count:,}/{len(rows):,} chunks")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DB)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    print(f"Loading {args.model} on CPU; the initial model download requires internet access.")
    print(f"Stored embeddings: {build(args.db, args.model, args.batch_size):,}")


if __name__ == "__main__":
    main()
