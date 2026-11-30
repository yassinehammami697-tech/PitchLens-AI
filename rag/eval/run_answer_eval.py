"""Run a local answer and source check against the extended question set."""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = ROOT / "rag" / "eval" / "questions_extended.jsonl"
OUTPUT = ROOT / "data" / "eval" / f"answer_quality_gemma3_4b_{date.today().isoformat()}.jsonl"
REPORT = ROOT / "data" / "reports" / f"answer_quality_gemma3_4b_{date.today().isoformat()}.md"


def request_answer(api_url: str, question: str, timeout: int) -> dict[str, Any]:
    payload = json.dumps({"question": question}).encode("utf-8")
    request = urllib.request.Request(
        f"{api_url.rstrip('/')}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def run(api_url: str, questions_path: Path, output_path: Path, report_path: Path,
        timeout: int, limit: int | None) -> int:
    questions = [json.loads(line) for line in questions_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit:
        questions = questions[:limit]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    with output_path.open("w", encoding="utf-8") as output:
        for index, item in enumerate(questions, start=1):
            started = time.monotonic()
            try:
                result = request_answer(api_url, item["query"], timeout)
                sources = result.get("sources", [])
                source_documents = sorted({source.get("document", "") for source in sources if source.get("document")})
                source_titles = sorted({source.get("title", "") for source in sources if source.get("title")})
                gold_documents = item.get("gold_documents", [])
                source_match = any(document in source_documents for document in gold_documents)
                row = {
                    "id": item.get("id"),
                    "category": item.get("category"),
                    "question": item["query"],
                    "answer": result.get("answer", ""),
                    "gold_documents": gold_documents,
                    "source_documents": source_documents,
                    "source_titles": source_titles,
                    "gold_source_found": source_match,
                    "citation_warning": bool(result.get("citation_warning")),
                    "source_count": len(sources),
                    "error": None,
                }
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
                row = {
                    "id": item.get("id"),
                    "category": item.get("category"),
                    "question": item.get("query", ""),
                    "answer": "",
                    "gold_documents": item.get("gold_documents", []),
                    "source_documents": [],
                    "source_titles": [],
                    "gold_source_found": False,
                    "citation_warning": True,
                    "source_count": 0,
                    "error": str(exc),
                }
            row["seconds"] = round(time.monotonic() - started, 1)
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            rows.append(row)
            print(
                f"[{index}/{len(questions)}] {row['id']} — "
                f"source={'match' if row['gold_source_found'] else 'miss'}, "
                f"citation_warning={row['citation_warning']}, {row['seconds']}s",
                flush=True,
            )

    completed = [row for row in rows if row["error"] is None]
    matches = sum(row["gold_source_found"] for row in completed)
    warnings = sum(row["citation_warning"] for row in completed)
    failures = [row for row in rows if row["error"] or not row["gold_source_found"] or row["citation_warning"]]
    mean_seconds = sum(row["seconds"] for row in rows) / max(1, len(rows))
    report_lines = [
        "# Gemma answer and source check",
        "",
        f"Date: {date.today().isoformat()}",
        f"Questions: {len(rows)} (from `{questions_path.relative_to(ROOT)}`)",
        f"Completed: {len(completed)}; errors: {len(rows) - len(completed)}",
        f"Expected paper found: {matches}/{len(completed)}",
        f"Citation warnings: {warnings}/{len(completed)}",
        f"Average response time: {mean_seconds:.1f} seconds",
        "",
        "This is an automated source/citation check, not a human proof that every answer is correct.",
        "Full answers and source labels are in the JSONL output. Review the failed items below first.",
        "",
        "| ID | Source found | Citation warning | Error |",
        "|---|---:|---:|---|",
    ]
    if failures:
        for row in failures:
            error = (row["error"] or "").replace("|", "\\|")
            report_lines.append(
                f"| {row['id']} | {'yes' if row['gold_source_found'] else 'no'} | "
                f"{'yes' if row['citation_warning'] else 'no'} | {error} |"
            )
    else:
        report_lines.append("| None | | | All expected sources were found and no citation warnings were returned. |")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Results: {output_path}", flush=True)
    print(f"Summary: {report_path}", flush=True)
    return 0 if len(completed) == len(rows) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--limit", type=int, help="Run only the first N questions")
    args = parser.parse_args()
    return run(args.api, args.questions, args.output, args.report, args.timeout, args.limit)


if __name__ == "__main__":
    raise SystemExit(main())
