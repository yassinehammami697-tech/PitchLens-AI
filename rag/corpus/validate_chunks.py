"""Validate the canonical football-paper JSONL corpus before embedding it."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = PROJECT_ROOT / "Chunking_Part" / "PDFS_CHUNKS_TOTAL"
REQUIRED_TEXT_FIELDS = ("chunk_id", "text", "title", "section")
PAGE_FIELDS = ("page_start", "page_end")


def validate(corpus_dir: Path, expected_count: int | None = 16_743) -> tuple[int, int, Counter[str], list[str]]:
    files = sorted(corpus_dir.rglob("*.jsonl"))
    problems: Counter[str] = Counter()
    examples: list[str] = []
    seen_ids: set[str] = set()
    total = valid = 0

    def report(location: str, message: str) -> None:
        problems[message] += 1
        if len(examples) < 20:
            examples.append(f"{location}: {message}")

    if not corpus_dir.is_dir():
        report(str(corpus_dir), "canonical corpus folder does not exist")
        return total, valid, problems, examples
    if not files:
        report(str(corpus_dir), "no JSONL files found")

    for path in files:
        with path.open("r", encoding="utf-8-sig") as stream:
            for line_no, raw in enumerate(stream, start=1):
                if not raw.strip():
                    continue
                total += 1
                location = f"{path.relative_to(corpus_dir)}:{line_no}"
                try:
                    chunk = json.loads(raw)
                except json.JSONDecodeError as exc:
                    report(location, f"invalid JSON ({exc.msg})")
                    continue
                if not isinstance(chunk, dict):
                    report(location, "record is not a JSON object")
                    continue

                row_errors = 0
                for field in REQUIRED_TEXT_FIELDS:
                    value = chunk.get(field)
                    if not isinstance(value, str) or not value.strip():
                        report(location, f"missing or empty {field}")
                        row_errors += 1

                chunk_id = chunk.get("chunk_id")
                if isinstance(chunk_id, str) and chunk_id.strip():
                    if chunk_id in seen_ids:
                        report(location, f"duplicate chunk_id {chunk_id!r}")
                        row_errors += 1
                    seen_ids.add(chunk_id)

                pages: dict[str, int] = {}
                for field in PAGE_FIELDS:
                    value = chunk.get(field)
                    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                        report(location, f"missing or invalid {field} (expected a positive integer)")
                        row_errors += 1
                    else:
                        pages[field] = value
                if len(pages) == 2 and pages["page_end"] < pages["page_start"]:
                    report(location, "page_end is before page_start")
                    row_errors += 1

                if row_errors == 0:
                    valid += 1

    if expected_count is not None and total != expected_count:
        report(str(corpus_dir), f"expected {expected_count:,} chunks but found {total:,}")
    return total, valid, problems, examples


def make_normalized_copy(source_dir: Path, output_dir: Path) -> int:
    """Copy canonical JSONL files, filling only explicit 'Unspecified' sections.

    The source chunks are never edited. A blank section is recoverable only
    when the raw text itself contains the parser's exact 'Section: Unspecified'
    marker; other missing fields remain untouched so validation can catch them.
    """
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite {output_dir}. Choose a new --normalized-output folder; no files were changed."
        )
    files = sorted(source_dir.rglob("*.jsonl"))
    recovered = 0
    for source in files:
        target = output_dir / source.relative_to(source_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("r", encoding="utf-8-sig") as reader, target.open("w", encoding="utf-8", newline="\n") as writer:
            for raw in reader:
                if not raw.strip():
                    writer.write(raw)
                    continue
                try:
                    chunk = json.loads(raw)
                except json.JSONDecodeError:
                    writer.write(raw)
                    continue
                if (
                    isinstance(chunk, dict)
                    and not str(chunk.get("section") or "").strip()
                    and any(line.strip() == "Section: Unspecified" for line in str(chunk.get("text") or "").splitlines())
                ):
                    chunk["section"] = "Unspecified"
                    recovered += 1
                writer.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    return recovered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--normalize-unspecified-section", action="store_true",
                        help="Create a derived copy under data/clean_chunks, filling only sections explicitly marked 'Unspecified' in the raw text.")
    parser.add_argument("--normalized-output", type=Path, default=PROJECT_ROOT / "data" / "clean_chunks")
    parser.add_argument("--expected-count", type=int, default=16_743,
                        help="Expected number of nonblank JSONL records; use 0 to disable the count check.")
    args = parser.parse_args()
    expected = None if args.expected_count == 0 else args.expected_count
    corpus = args.corpus
    recovered = 0
    if args.normalize_unspecified_section:
        recovered = make_normalized_copy(args.corpus, args.normalized_output)
        corpus = args.normalized_output
        print(f"Created normalized copy: {corpus}")
        print(f"Sections recovered from explicit text markers: {recovered:,}")
        print("Original canonical JSONL files were left unchanged.")
    total, valid, problems, examples = validate(corpus, expected)

    print(f"Corpus checked:   {corpus}")
    print(f"Chunks found:     {total:,}")
    print(f"Valid chunks:     {valid:,}")
    if problems:
        print("Problems:")
        for kind, count in problems.items():
            print(f"  {count:>5,}  {kind}")
        print("Examples:")
        for example in examples:
            print(f"  - {example}")
        raise SystemExit(1)
    print("PASS: every chunk has a unique ID, nonempty text/title/section, and valid page numbers.")


if __name__ == "__main__":
    main()
