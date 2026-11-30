"""Evaluate dense, BM25, and RRF retrieval against hand-labeled gold chunks."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from rag.retrieval import HybridRetriever, fuse_results
from rag.vector.build_chroma import MODEL_NAME, QUERY_PREFIX

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = Path(__file__).with_name("questions_extended.jsonl")
SQLITE_DB = ROOT / "data" / "index" / "chunks_bge_small_split_v2.db"
CHROMA_STORE = ROOT / "data" / "chroma_db_bge_small_split_v2"
COLLECTION_NAME = "football_papers_bge_small_split_v2"
DEFAULT_REPORT = ROOT / "data" / "eval" / "retrieval_metrics_bge_small_split_v2_extended.json"


def display_path(path: Path) -> str:
    """Prefer a short project-relative path in the saved report."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return str(resolved)


def read_questions(path: Path = QUESTIONS) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def metrics(ranking: list[str], gold: set[str]) -> dict[str, float]:
    ranks = [index for index, chunk_id in enumerate(ranking, start=1) if chunk_id in gold]
    return {
        "recall_at_5": float(any(rank <= 5 for rank in ranks)),
        "recall_at_10": float(any(rank <= 10 for rank in ranks)),
        "rr": 1.0 / min(ranks) if ranks else 0.0,
    }


def evaluate() -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=SQLITE_DB)
    parser.add_argument("--chroma", type=Path, default=CHROMA_STORE)
    parser.add_argument("--collection", default=COLLECTION_NAME)
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--max-per-document", type=int, default=5)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    questions = read_questions(args.questions)
    retriever = HybridRetriever(args.db, args.chroma, collection_name=args.collection)
    if retriever.collection.count() == 0:
        raise RuntimeError(f"Chroma collection is empty: {args.collection}")

    # Fail early if the manually labeled targets do not exist in both stores.
    with sqlite3.connect(args.db) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(chunks)")}
        for question in questions:
            for chunk_id in question["gold_chunk_ids"]:
                if "parent_chunk_id" in columns:
                    exists = connection.execute(
                        "SELECT 1 FROM chunks WHERE chunk_id=? OR parent_chunk_id=? LIMIT 1",
                        (chunk_id, chunk_id),
                    ).fetchone()
                else:
                    exists = connection.execute("SELECT 1 FROM chunks WHERE chunk_id=?", (chunk_id,)).fetchone()
                if not exists:
                    raise ValueError(f"Unknown gold chunk {chunk_id} for {question['id']}")
                stored = retriever.collection.get(ids=[chunk_id], include=[])["ids"]
                if not stored and "parent_chunk_id" in columns:
                    stored = retriever.collection.get(where={"parent_chunk_id": chunk_id}, include=[])["ids"]
                if not stored:
                    raise ValueError(f"Gold chunk {chunk_id} missing from Chroma for {question['id']}")
    print(f"Using {MODEL_NAME} and the app's hybrid search for {len(questions)} questions")

    per_question = []
    for question_index, question in enumerate(questions, start=1):
        dense_hits, sparse_hits = retriever.search_components(question["query"], candidate_k=30)
        dense_ids = [hit.get("parent_chunk_id") or hit["chunk_id"] for hit in dense_hits]
        sparse_ids = [hit.get("parent_chunk_id") or hit["chunk_id"] for hit in sparse_hits]
        gold = set(question["gold_chunk_ids"])
        gold_documents = set(question["gold_documents"])
        chunk_documents = {hit.get("parent_chunk_id") or hit["chunk_id"]: hit.get("document", "") for hit in dense_hits}
        chunk_documents.update({hit.get("parent_chunk_id") or hit["chunk_id"]: hit.get("document", "") for hit in sparse_hits})
        hybrid_hits = fuse_results(
            dense_hits, sparse_hits, limit=30, rrf_k=60,
            max_per_document=args.max_per_document,
        )
        hybrid_hits = retriever._add_neighbor_parts(hybrid_hits)
        fused_ids = list(dict.fromkeys(hit.get("parent_chunk_id") or hit["chunk_id"] for hit in hybrid_hits))
        dense_ids = list(dict.fromkeys(dense_ids))
        sparse_ids = list(dict.fromkeys(sparse_ids))
        rankings = {"dense": dense_ids, "bm25": sparse_ids, "hybrid_rrf": fused_ids}
        paper_rankings = {
            method: list(dict.fromkeys(
                chunk_documents[chunk_id] for chunk_id in ids if chunk_id in chunk_documents
            ))
            for method, ids in rankings.items()
        }
        per_question.append({
            "id": question["id"],
            "category": question["category"],
            "query": question["query"],
            "gold_chunk_ids": sorted(gold),
            "gold_documents": sorted(gold_documents),
            "results": {
                name: {
                    "chunk_level": {**metrics(ids, gold), "first_gold_rank": next(
                        (rank for rank, chunk_id in enumerate(ids, start=1) if chunk_id in gold), None
                    )},
                    "paper_level": {**metrics(paper_rankings[name], gold_documents), "first_gold_rank": next(
                        (rank for rank, document in enumerate(paper_rankings[name], start=1) if document in gold_documents), None
                    )},
                }
                for name, ids in rankings.items()
            },
        })
        if question_index % 5 == 0 or question_index == len(questions):
            print(f"Scored {question_index}/{len(questions)} questions", flush=True)

    summary = {"chunk_level": {}, "paper_level": {}}
    for level, result_key in (("chunk_level", "chunk_level"), ("paper_level", "paper_level")):
        for method in ("dense", "bm25", "hybrid_rrf"):
            summary[level][method] = {
                metric: sum(row["results"][method][result_key][metric] for row in per_question) / len(per_question)
                for metric in ("recall_at_5", "recall_at_10", "rr")
            }
            summary[level][method]["mrr"] = summary[level][method].pop("rr")

    return {
        "model": MODEL_NAME,
        "query_prefix": QUERY_PREFIX,
        "collection": args.collection,
        "sqlite_db": display_path(args.db),
        "chroma_path": display_path(args.chroma),
        "output_path": str(args.output),
        "collection_count": retriever.collection.count(),
        "question_count": len(questions),
        "questions_file": display_path(args.questions),
        "gold_labels": "One manually assigned gold chunk and its paper per question; chunk-level and paper-level metrics.",
        "rrf_k": 60,
        "max_per_document": args.max_per_document,
        "summary": summary,
        "per_question": per_question,
    }


def main() -> None:
    result = evaluate()
    output = Path(result.pop("output_path", DEFAULT_REPORT))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Questions: {result['question_count']} | corpus: {result['collection_count']:,} chunks")
    print(f"Saved detailed results to {output}")
    for level in ("chunk_level", "paper_level"):
        print(f"\n{level.replace('_', ' ').title()}: Method       Recall@5  Recall@10  MRR")
        for method, values in result["summary"][level].items():
            print(f"{method:<12} {values['recall_at_5']:.3f}     {values['recall_at_10']:.3f}      {values['mrr']:.3f}")


if __name__ == "__main__":
    main()
