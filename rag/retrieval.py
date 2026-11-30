"""Search papers with Chroma vectors, SQLite keywords, or both together."""

from __future__ import annotations

import os
from pathlib import Path

# The vector model is already stored locally. Do not start an unexpected download.
os.environ["HF_HUB_OFFLINE"] = "1"

import chromadb
import torch
from sentence_transformers import SentenceTransformer

from rag.store.sqlite_store import SQLiteStore
from rag.vector.build_chroma import (
    COLLECTION_NAME,
    DEFAULT_STORE,
    MODEL_NAME,
    QUERY_PREFIX,
)


def fuse_results(
    dense: list[dict],
    sparse: list[dict],
    limit: int,
    rrf_k: int = 60,
    max_per_document: int = 5,
) -> list[dict]:
    """Combine two ranked lists; high ranks in either list get more weight."""
    merged: dict[str, dict] = {}
    for source, hits in (("dense", dense), ("bm25", sparse)):
        for rank, hit in enumerate(hits, start=1):
            chunk_id = hit["chunk_id"]
            if chunk_id not in merged:
                merged[chunk_id] = {
                    **hit,
                    "rrf_score": 0.0,
                    "retrieval_sources": [],
                    "matched_chunk_ids": [],
                }
            merged[chunk_id]["rrf_score"] += 1.0 / (rrf_k + rank)
            if source not in merged[chunk_id]["retrieval_sources"]:
                merged[chunk_id]["retrieval_sources"].append(source)
            if chunk_id not in merged[chunk_id]["matched_chunk_ids"]:
                merged[chunk_id]["matched_chunk_ids"].append(chunk_id)

    ranked = sorted(merged.values(), key=lambda item: item["rrf_score"], reverse=True)
    # Limit repeated chunks from one paper so results cover more papers.
    paper_counts: dict[str, int] = {}
    diverse: list[dict] = []
    for hit in ranked:
        document = hit.get("document", "")
        if paper_counts.get(document, 0) >= max_per_document:
            continue
        paper_counts[document] = paper_counts.get(document, 0) + 1
        diverse.append(hit)
        if len(diverse) >= limit:
            break
    return diverse


class HybridRetriever:
    """Use the existing Chroma vector collection and SQLite FTS5 index."""

    def __init__(
        self,
        db_path: str | Path,
        chroma_path: str | Path = DEFAULT_STORE,
        model_name: str = MODEL_NAME,
        collection_name: str = COLLECTION_NAME,
    ):
        self.db_path = Path(db_path)
        self.chroma_path = Path(chroma_path)
        self.store = SQLiteStore(db_path)
        self.model_name = model_name
        self.collection_name = collection_name
        self._model: SentenceTransformer | None = None
        self._collection = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                self._model = SentenceTransformer(self.model_name, device=device)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not load {self.model_name} from the local model cache. "
                    "Use the project's virtual environment and download the model only after approving it."
                ) from exc
        return self._model

    @property
    def collection(self):
        if self._collection is None:
            client = chromadb.PersistentClient(path=str(self.chroma_path))
            try:
                self._collection = client.get_collection(self.collection_name)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not open Chroma collection '{self.collection_name}' at {self.chroma_path}. "
                    "Build the local vector index first."
                ) from exc
        return self._collection

    def search_dense(
        self,
        query: str,
        limit: int = 10,
        document: str | None = None,
        content_type: str | None = None,
    ) -> list[dict]:
        """Find chunks with meaning close to the question."""
        if limit <= 0:
            return []
        vector = self.model.encode(
            QUERY_PREFIX + query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).tolist()
        where = {"document": document} if document else None
        # Pull extra rows if a content-type filter will be applied locally.
        fetch_count = min(limit * 5 if content_type else limit, self.collection.count())
        if fetch_count == 0:
            return []
        result = self.collection.query(
            query_embeddings=[vector],
            n_results=fetch_count,
            where=where,
            include=["metadatas", "distances"],
        )
        ids = result["ids"][0]
        distances = result["distances"][0]
        metadata = result["metadatas"][0]
        chunks = self.store.get_chunks(ids)

        hits = []
        for chunk_id, distance, vector_metadata in zip(ids, distances, metadata):
            hit = chunks.get(chunk_id)
            if hit is None:
                continue
            if content_type and content_type not in hit["content_types"]:
                continue
            # Chroma cosine distance is 1 - cosine similarity.
            hit["dense_score"] = 1.0 - float(distance)
            hit["vector_metadata"] = vector_metadata
            hits.append(hit)
            if len(hits) >= limit:
                break
        return hits

    def search(
        self,
        query: str,
        limit: int = 8,
        candidate_k: int = 30,
        rrf_k: int = 60,
        document: str | None = None,
        content_type: str | None = None,
    ) -> list[dict]:
        """Combine meaning search and keyword search, then return the best hits."""
        if limit <= 0:
            return []
        candidate_k = max(limit, candidate_k)
        dense, sparse = self.search_components(query, candidate_k, document, content_type)
        ranked = fuse_results(dense, sparse, limit, rrf_k)
        return self._add_neighbor_parts(ranked)

    def search_components(
        self,
        query: str,
        candidate_k: int = 30,
        document: str | None = None,
        content_type: str | None = None,
    ) -> tuple[list[dict], list[dict]]:
        """Return vector and keyword results before combining them."""
        dense = self.search_dense(query, candidate_k, document, content_type)
        sparse = self.store.search_bm25(query, candidate_k, document, content_type)
        return dense, sparse

    def _add_neighbor_parts(self, hits: list[dict], window: int = 1) -> list[dict]:
        """Add nearby pieces around every matched part, in text order."""
        matched_ids = list(dict.fromkeys(
            chunk_id
            for hit in hits
            for chunk_id in (hit.get("matched_chunk_ids") or [hit["chunk_id"]])
        ))
        ranked_by_chunk = {
            chunk_id: hit
            for hit in hits
            for chunk_id in (hit.get("matched_chunk_ids") or [hit["chunk_id"]])
        }
        matched_chunks = self.store.get_chunks(matched_ids)
        windows: list[tuple[str, int, int]] = []
        windows_by_hit: dict[str, list[tuple[str, int, int]]] = {}
        for hit in hits:
            hit_windows = []
            for chunk_id in (hit.get("matched_chunk_ids") or [hit["chunk_id"]]):
                match = matched_chunks.get(chunk_id, hit)
                parent_id = str(match.get("parent_chunk_id") or "")
                part_index = int(match.get("part_index") or 1)
                part_count = int(match.get("part_count") or 1)
                if parent_id and part_count > 1:
                    request = (parent_id, max(1, part_index - window), min(part_count, part_index + window))
                    if request not in windows:
                        windows.append(request)
                    hit_windows.append(request)
            windows_by_hit[hit["chunk_id"]] = hit_windows
        sibling_map = self.store.get_siblings_many(windows)

        expanded: list[dict] = []
        positions: dict[str, int] = {}
        for hit in hits:
            requests = windows_by_hit.get(hit["chunk_id"], [])
            if not requests:
                siblings = [hit]
            else:
                siblings = [
                    sibling
                    for request in requests
                    for (parent_id, part_index), sibling in sibling_map.items()
                    if (parent_id, part_index) in {
                        (request[0], index) for index in range(request[1], request[2] + 1)
                    }
                ] or [hit]
                siblings.sort(key=lambda item: (item.get("parent_chunk_id", ""), item.get("part_index", 1)))

            for sibling in siblings:
                chunk_id = sibling["chunk_id"]
                direct_hit = ranked_by_chunk.get(chunk_id)
                if chunk_id in positions:
                    existing = expanded[positions[chunk_id]]
                    if direct_hit:
                        # A piece may first appear as a neighbor of a higher
                        # result, then appear as a ranked result itself. Keep
                        # its real search score and source labels in that case.
                        existing.update(direct_hit)
                        existing.pop("context_for_chunk_id", None)
                    for source in (direct_hit or {}).get("retrieval_sources", []):
                        if source not in existing["retrieval_sources"]:
                            existing["retrieval_sources"].append(source)
                    existing["rrf_score"] = max(
                        existing.get("rrf_score", 0.0), (direct_hit or {}).get("rrf_score", 0.0)
                    )
                    continue
                item = dict(sibling)
                if direct_hit:
                    item.update({key: value for key, value in direct_hit.items() if key not in item})
                    item["retrieval_sources"] = list(direct_hit.get("retrieval_sources", []))
                    item["rrf_score"] = direct_hit.get("rrf_score", 0.0)
                    item["matched_by_retrieval"] = True
                else:
                    item["retrieval_sources"] = ["neighbor_context"]
                    item["rrf_score"] = hit.get("rrf_score", 0.0)
                    item["context_for_chunk_id"] = hit["chunk_id"]
                positions[chunk_id] = len(expanded)
                expanded.append(item)
        return expanded
