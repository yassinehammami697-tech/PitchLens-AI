"""Small read interface for chunk metadata and SQLite FTS5/BM25 search."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path


class SQLiteStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def get_chunk(self, chunk_id: str) -> dict | None:
        with sqlite3.connect(self.path) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute("SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)).fetchone()
        return self._decode(row) if row else None

    def get_chunks(self, chunk_ids: list[str]) -> dict[str, dict]:
        """Load several chunks with one database read."""
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        with sqlite3.connect(self.path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})", chunk_ids
            ).fetchall()
        return {row["chunk_id"]: self._decode(row) for row in rows}

    def find_table_candidates(self, table_number: str) -> list[dict]:
        """Find indexed chunks that contain the exact requested table label."""
        label = f"%Table {table_number}:%"
        with sqlite3.connect(self.path) as connection:
            connection.row_factory = sqlite3.Row
            anchors = connection.execute(
                "SELECT * FROM chunks WHERE text LIKE ? COLLATE NOCASE",
                (label,),
            ).fetchall()
            parent_ids = list(dict.fromkeys(
                str(row["parent_chunk_id"] or row["chunk_id"])
                for row in anchors
            ))
            sibling_rows: list[sqlite3.Row] = []
            if parent_ids:
                placeholders = ",".join("?" for _ in parent_ids)
                try:
                    sibling_rows = connection.execute(
                        f"SELECT * FROM chunks WHERE parent_chunk_id IN ({placeholders}) ORDER BY parent_chunk_id, part_index",
                        parent_ids,
                    ).fetchall()
                except sqlite3.OperationalError:
                    sibling_rows = []

        groups: dict[str, list[dict]] = {}
        for row in [*anchors, *sibling_rows]:
            chunk = self._decode(row)
            group_id = str(chunk.get("parent_chunk_id") or chunk["chunk_id"])
            groups.setdefault(group_id, [])
            if all(existing["chunk_id"] != chunk["chunk_id"] for existing in groups[group_id]):
                groups[group_id].append(chunk)
        return [
            {"parent_chunk_id": group_id, "parts": sorted(parts, key=lambda item: item.get("part_index", 1))}
            for group_id, parts in groups.items()
        ]

    def get_siblings(self, parent_chunk_id: str, first_part: int, last_part: int) -> list[dict]:
        """Load nearby pieces that came from the same original chunk."""
        with sqlite3.connect(self.path) as connection:
            connection.row_factory = sqlite3.Row
            try:
                rows = connection.execute(
                    """SELECT * FROM chunks
                       WHERE parent_chunk_id = ? AND part_index BETWEEN ? AND ?
                       ORDER BY part_index""",
                    (parent_chunk_id, first_part, last_part),
                ).fetchall()
            except sqlite3.OperationalError:
                # The current unsplit database has no sibling columns.
                return []
        return [self._decode(row) for row in rows]

    def get_siblings_many(
        self, windows: list[tuple[str, int, int]]
    ) -> dict[tuple[str, int], dict]:
        """Load several small part windows with one SQLite connection."""
        windows = list(dict.fromkeys(windows))
        if not windows:
            return {}
        clauses = ["(parent_chunk_id = ? AND part_index BETWEEN ? AND ?)" for _ in windows]
        parameters = [value for window in windows for value in window]
        with sqlite3.connect(self.path) as connection:
            connection.row_factory = sqlite3.Row
            try:
                rows = connection.execute(
                    "SELECT * FROM chunks WHERE " + " OR ".join(clauses)
                    + " ORDER BY parent_chunk_id, part_index",
                    parameters,
                ).fetchall()
            except sqlite3.OperationalError:
                # The original unsplit database has no sibling columns.
                return {}
        return {
            (str(row["parent_chunk_id"]), int(row["part_index"])): self._decode(row)
            for row in rows
        }

    def search_bm25(
        self,
        query: str,
        limit: int = 10,
        document: str | None = None,
        content_type: str | None = None,
    ) -> list[dict]:
        """Return FTS5 BM25 matches; terms are ORed and safely quoted."""
        terms = re.findall(r"[\w]+", query, flags=re.UNICODE)
        if not terms:
            return []
        match_query = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
        filters = []
        parameters: list[object] = [match_query]
        if document:
            filters.append("c.document = ?")
            parameters.append(document)
        if content_type:
            # content_types is stored as a JSON list, for example ["text","table"].
            filters.append("c.content_types LIKE ?")
            parameters.append(f'%"{content_type}"%')
        filter_sql = " AND " + " AND ".join(filters) if filters else ""
        parameters.append(max(0, int(limit)))
        with sqlite3.connect(self.path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """SELECT c.*, bm25(chunks_fts, 0.0, 2.0, 1.0, 1.0) AS bm25_score
                   FROM chunks_fts JOIN chunks AS c ON c.chunk_id = chunks_fts.chunk_id
                   WHERE chunks_fts MATCH ?""" + filter_sql + " ORDER BY bm25_score LIMIT ?",
                parameters,
            ).fetchall()
        return [self._decode(row) for row in rows]

    @staticmethod
    def _decode(row: sqlite3.Row) -> dict:
        item = dict(row)
        item["content_types"] = json.loads(item["content_types"])
        if "repeated_table_header_range" in item and item["repeated_table_header_range"]:
            item["repeated_table_header_range"] = json.loads(item["repeated_table_header_range"])
        return item
