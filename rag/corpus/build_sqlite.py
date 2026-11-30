"""Build the local metadata and BM25/FTS5 index for canonical paper chunks."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Iterator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = PROJECT_ROOT / "Chunking_Part" / "PDFS_CHUNKS_TOTAL"
DEFAULT_DB = PROJECT_ROOT / "data" / "index" / "chunks.db"


def iter_chunks(corpus_dir: Path) -> Iterator[dict]:
    """Read one JSON object per line from each per-paper JSONL file."""
    for path in sorted(corpus_dir.rglob("*.jsonl")):
        if path.name.startswith("."):
            continue
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
                if not isinstance(chunk, dict) or not chunk.get("chunk_id"):
                    raise ValueError(f"Missing chunk_id in {path}:{line_number}")
                yield chunk


def embedding_text(chunk: dict) -> str:
    """Add paper/section context for embedding, while keeping stored text raw."""
    if chunk.get("embedding_text"):
        return str(chunk["embedding_text"])
    title = (chunk.get("title") or "").strip()
    section = (chunk.get("section") or "").strip()
    context = " | ".join(value for value in (title, section) if value)
    text = (chunk.get("text") or "").strip()
    return f"{context}\n{text}" if context else text


def create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA journal_mode = WAL;
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id TEXT PRIMARY KEY,
            document TEXT NOT NULL,
            title TEXT NOT NULL DEFAULT '',
            page_start INTEGER,
            page_end INTEGER,
            section TEXT NOT NULL DEFAULT '',
            text TEXT NOT NULL,
            embedding_text TEXT NOT NULL,
            content_types TEXT NOT NULL DEFAULT '[]',
            table_needs_review INTEGER NOT NULL DEFAULT 0,
            source_manifest TEXT NOT NULL DEFAULT '',
            parent_chunk_id TEXT NOT NULL DEFAULT '',
            part_index INTEGER NOT NULL DEFAULT 1,
            part_count INTEGER NOT NULL DEFAULT 1,
            source_char_start INTEGER NOT NULL DEFAULT 0,
            source_char_end INTEGER NOT NULL DEFAULT 0,
            source_token_start INTEGER NOT NULL DEFAULT 0,
            source_token_end INTEGER NOT NULL DEFAULT 0,
            repeated_table_header_range TEXT,
            table_header_text TEXT NOT NULL DEFAULT '',
            embedding_token_count INTEGER
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            chunk_id UNINDEXED, title, section, text,
            tokenize = 'unicode61'
        );
        """
    )


def build(corpus_dir: Path, db_path: Path) -> int:
    report_path = corpus_dir / "table_quality_report.json"
    if not report_path.is_file():
        # The supplied corpus metadata currently lives beside PDFS_CHUNKS_TOTAL.
        report_path = corpus_dir.parent / "table_quality_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    # Derive flags directly from source report pages, so rebuilding the DB does
    # not depend on a separately generated profile artifact.
    review_pages = {
        (str(item.get("document")), item.get("page"))
        for item in report.get("items", [])
        if item.get("needs_review")
    }

    db_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with sqlite3.connect(db_path) as connection:
        create_schema(connection)
        # Rebuild the searchable corpus on each run; this keeps removed chunks
        # from lingering while remaining straightforward to reproduce.
        connection.execute("DELETE FROM chunks_fts")
        connection.execute("DELETE FROM chunks")
        for chunk in iter_chunks(corpus_dir):
            chunk_id = str(chunk["chunk_id"])
            raw_text = chunk.get("text") or ""
            title = chunk.get("title") or ""
            section = chunk.get("section") or ""
            content_types = chunk.get("content_types") or []
            table_header = chunk.get("table_header_text") or ""
            fts_text = f"{table_header}\n{raw_text}" if table_header else raw_text
            needs_review = bool(chunk.get("table_needs_review")) or any(
                document == str(chunk.get("document"))
                and isinstance(page, int)
                and isinstance(chunk.get("page_start"), int)
                and isinstance(chunk.get("page_end"), int)
                and chunk["page_start"] <= page <= chunk["page_end"]
                for document, page in review_pages
            )
            connection.execute(
                """INSERT INTO chunks
                (chunk_id, document, title, page_start, page_end, section, text,
                 embedding_text, content_types, table_needs_review, source_manifest,
                 parent_chunk_id, part_index, part_count, source_char_start, source_char_end,
                 source_token_start, source_token_end, repeated_table_header_range,
                 table_header_text, embedding_token_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    chunk_id,
                    chunk.get("document") or "",
                    title,
                    chunk.get("page_start"),
                    chunk.get("page_end"),
                    section,
                    raw_text,
                    embedding_text(chunk),
                    json.dumps(content_types, ensure_ascii=False),
                    int(needs_review),
                    chunk.get("source_manifest") or "",
                    chunk.get("parent_chunk_id") or chunk_id,
                    int(chunk.get("part_index") or 1),
                    int(chunk.get("part_count") or 1),
                    int(chunk.get("source_char_start") or 0),
                    int(chunk.get("source_char_end") or len(raw_text)),
                    int(chunk.get("source_token_start") or 0),
                    int(chunk.get("source_token_end") or 0),
                    json.dumps(chunk.get("repeated_table_header_range"), ensure_ascii=False),
                    chunk.get("table_header_text") or "",
                    chunk.get("embedding_token_count"),
                ),
            )
            connection.execute(
                "INSERT INTO chunks_fts (chunk_id, title, section, text) VALUES (?, ?, ?, ?)",
                (chunk_id, title, section, fts_text),
            )
            count += 1
        connection.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('optimize')")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = parser.parse_args()
    count = build(args.corpus, args.db)
    print(f"Indexed {count:,} paper chunks in {args.db}")
    print("FTS5 searches title, section and source text; a detected table heading may be added to search text only.")


if __name__ == "__main__":
    main()
