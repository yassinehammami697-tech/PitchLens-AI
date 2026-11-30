"""Make a linked, tokenizer-safe copy of the paper chunks for BGE-small."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from bisect import bisect_right
from collections import Counter
from datetime import date
from pathlib import Path

from transformers import AutoTokenizer

from rag.vector.build_chroma import MODEL_NAME

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "data" / "clean_chunks"
DEFAULT_OUTPUT = ROOT / "data" / "embedding_corpora" / "bge_small_split_v2"
DEFAULT_DB = ROOT / "data" / "index" / "chunks.db"
MODEL_LIMIT = 512
TARGET_LIMIT = 450
OVERLAP_TOKENS = 50
MAX_HEADING_TOKENS = 80
MAX_TABLE_HEADER_TOKENS = 80


def make_embedding_text(chunk: dict, tokenizer) -> str:
    """Keep useful title/section context without letting a bad heading dominate."""
    title = str(chunk.get("title") or "").strip()
    section = str(chunk.get("section") or "").strip()
    title_ids = tokenizer.encode(title, add_special_tokens=False)
    section_ids = tokenizer.encode(section, add_special_tokens=False)
    title_budget = min(len(title_ids), 30)
    short_title = tokenizer.decode(title_ids[:title_budget], skip_special_tokens=True).strip()
    section_budget = max(0, MAX_HEADING_TOKENS - title_budget - 4)
    short_section = tokenizer.decode(section_ids[:section_budget], skip_special_tokens=True).strip()
    header = " | ".join(value for value in (short_title, short_section) if value)
    while header and len(tokenizer.encode(header + "\n", add_special_tokens=True)) > MAX_HEADING_TOKENS:
        section_budget -= 1
        short_section = tokenizer.decode(section_ids[:max(0, section_budget)], skip_special_tokens=True).strip()
        header = " | ".join(value for value in (short_title, short_section) if value)
        if section_budget < 0:
            title_budget -= 1
            short_title = tokenizer.decode(title_ids[:max(0, title_budget)], skip_special_tokens=True).strip()
            section_budget = 0
        if title_budget < 0:
            header = ""
            break
    body = str(chunk.get("text") or "")
    return f"{header}\n{body}" if header else body


def token_boundaries(text: str, tokenizer) -> tuple[list[tuple[int, int]], set[int]]:
    """Return token character ranges and safe sentence/line ending positions."""
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = [tuple(pair) for pair in encoded["offset_mapping"]]
    token_ends = [end for _, end in offsets]

    # New lines keep paragraphs and table rows together. Sentence endings are
    # also preferred so a normal sentence is not cut in half.
    char_breaks = {match.end() for match in re.finditer(r"\n+|[.!?;](?:[\"')\]]*)\s+", text)}
    safe_ends = set()
    for char_pos in char_breaks:
        token_index = bisect_right(token_ends, char_pos)
        if 0 < token_index <= len(offsets):
            safe_ends.add(token_index)
    safe_ends.add(len(offsets))
    return offsets, safe_ends


def table_header_for_start(text: str, start_char: int) -> tuple[str, tuple[int, int] | None]:
    """Repeat only a table's column-name row when a child starts mid-table."""
    lines = text.splitlines(keepends=True)
    starts = []
    cursor = 0
    for line in lines:
        starts.append(cursor)
        cursor += len(line)

    def is_separator(line: str) -> bool:
        cells = line.replace("|", "").replace(":", "").replace("-", "").strip()
        return not cells

    def looks_like_column_names(line: str) -> bool:
        """Use a cautious text check for tables without a divider row."""
        if len(line) > 300 or "\\" in line:
            return False
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        cells = [cell for cell in cells if cell]
        if len(cells) < 3:
            return False
        labels = [
            re.sub(r"\s+", " ", cell.lower())
            for cell in cells
            if re.search(r"[A-Za-z]{2,}", cell) and not re.search(r"\d{2,}|\d+\.\d+", cell)
        ]
        needed = max(2, int(len(cells) * 0.5))
        return len(labels) >= needed and len(set(labels)) >= needed

    index = 0
    while index < len(lines):
        if "|" not in lines[index]:
            index += 1
            continue

        block_start = index
        while index < len(lines) and "|" in lines[index]:
            index += 1
        block_end = index
        rows = [row for row in range(block_start, block_end) if not is_separator(lines[row])]
        if not rows:
            continue

        # Piped formulas and long data rows are not column names. Repeat only
        # a header with a nearby divider or a clear text-label pattern.
        header_index = rows[0]
        header_line = lines[header_index]
        separator_after = header_index + 1 < block_end and is_separator(lines[header_index + 1])
        separator_before = header_index > block_start and is_separator(lines[header_index - 1])
        if len(header_line) > 300 or not (
            separator_after or separator_before or looks_like_column_names(header_line)
        ):
            continue
        if separator_after:
            data_start = header_index + 2
        else:
            data_start = header_index + 1

        table_end = starts[block_end - 1] + len(lines[block_end - 1])
        header_start = starts[header_index]
        header_end = starts[header_index] + len(lines[header_index])
        if data_start < block_end and starts[data_start] <= start_char < table_end:
            return text[header_start:header_end], (header_start, header_end)
    return "", None


def split_one(chunk: dict, tokenizer, target_limit: int, overlap_tokens: int) -> list[dict]:
    """Split only over-limit chunks; keep every output input under target_limit."""
    raw_text = str(chunk.get("text") or "")
    parent_id = str(chunk["chunk_id"])
    full_input = make_embedding_text(chunk, tokenizer)
    full_length = len(tokenizer.encode(full_input, add_special_tokens=True))
    if full_length <= target_limit:
        kept = dict(chunk)
        kept.update({
            "embedding_text": full_input,
            "parent_chunk_id": parent_id,
            "part_index": 1,
            "part_count": 1,
            "source_char_start": 0,
            "source_char_end": len(raw_text),
            "source_token_start": 0,
            "source_token_end": len(tokenizer.encode(raw_text, add_special_tokens=False)),
            "embedding_token_count": full_length,
        })
        return [kept]

    offsets, safe_ends = token_boundaries(raw_text, tokenizer)
    if not offsets:
        raise ValueError(f"Chunk {parent_id} is over the limit but has no usable tokens")
    token_ends = [end for _, end in offsets]
    token_starts = [start for start, _ in offsets]
    safe_ends.add(len(offsets))

    pieces = []
    start_token = 0
    while start_token < len(offsets):
        start_char = 0 if start_token == 0 else token_starts[start_token]
        table_header, header_range = table_header_for_start(raw_text, start_char)
        if table_header:
            header_ids = tokenizer.encode(table_header, add_special_tokens=False)
            if len(header_ids) > MAX_TABLE_HEADER_TOKENS:
                table_header = tokenizer.decode(
                    header_ids[:MAX_TABLE_HEADER_TOKENS], skip_special_tokens=True
                )

        # A conservative estimate chooses a possible end. The full embedding
        # input is measured below because title and section affect token counts.
        heading = make_embedding_text({**chunk, "text": table_header}, tokenizer)
        heading_tokens = len(tokenizer.encode(heading, add_special_tokens=True))
        if table_header and heading_tokens >= target_limit:
            # A malformed or oversized header must not crowd out all table data.
            table_header, header_range = "", None
            heading = make_embedding_text({**chunk, "text": ""}, tokenizer)
            heading_tokens = len(tokenizer.encode(heading, add_special_tokens=True))
        body_budget = max(1, target_limit - heading_tokens)
        desired_end = min(len(offsets), start_token + body_budget)
        candidates = [end for end in safe_ends if start_token < end <= desired_end]
        safe_end = max(candidates) if candidates else start_token
        # Do not create a tiny piece just because the source has an early
        # newline (common in extracted tables). Use the token boundary instead.
        if safe_end - start_token >= max(1, int(body_budget * 0.75)):
            end_token = safe_end
        else:
            end_token = desired_end

        def make_text(end_index: int) -> tuple[str, int, str, int, str]:
            end_char = len(raw_text) if end_index == len(offsets) else token_ends[end_index - 1]
            body = raw_text[start_char:end_char]
            # Do not prepend a table header when this piece already begins at it.
            prefix = table_header if header_range and start_char > header_range[1] else ""
            embedding_body = prefix + body
            part = dict(chunk)
            part["text"] = embedding_body
            part["embedding_text"] = make_embedding_text(part, tokenizer)
            part["parent_chunk_id"] = parent_id
            part["source_char_start"] = start_char
            part["source_char_end"] = end_char
            part["source_token_start"] = start_token
            part["source_token_end"] = end_index
            part["repeated_table_header_range"] = list(header_range) if prefix and header_range else None
            part["embedding_token_count"] = len(tokenizer.encode(part["embedding_text"], add_special_tokens=True))
            return body, end_char, part["embedding_text"], part["embedding_token_count"], prefix

        body, end_char, passage_input, final_length, repeated_header = make_text(end_token)
        while final_length > target_limit and end_token > start_token + 1:
            end_token -= 1
            body, end_char, passage_input, final_length, repeated_header = make_text(end_token)
        if final_length > target_limit:
            raise ValueError(
                f"Could not fit one token from chunk {parent_id} under {target_limit}; "
                f"start token={start_token}, table header chars={len(table_header)}, "
                f"heading tokens={heading_tokens}, text preview={body[:120]!r}"
            )

        piece = dict(chunk)
        piece.update({
            "text": body,
            "embedding_text": passage_input,
            "chunk_id": f"{parent_id}::part-{len(pieces) + 1:03d}",
            "parent_chunk_id": parent_id,
            "part_index": len(pieces) + 1,
            "source_char_start": start_char,
            "source_char_end": end_char,
            "source_token_start": start_token,
            "source_token_end": end_token,
            "repeated_table_header_range": (
                list(header_range) if header_range and repeated_header else None
            ),
            "table_header_text": repeated_header,
            "embedding_token_count": final_length,
        })
        pieces.append(piece)
        if end_token == len(offsets):
            break

        desired_start = max(start_token + 1, end_token - overlap_tokens)
        next_safe_starts = [boundary for boundary in safe_ends if desired_start <= boundary < end_token]
        start_token = min(next_safe_starts) if next_safe_starts else desired_start

    total = len(pieces)
    for piece in pieces:
        piece["part_count"] = total
    return pieces


def load_review_flags(db_path: Path) -> dict[str, int]:
    if not db_path.is_file():
        return {}
    with sqlite3.connect(db_path) as connection:
        try:
            return dict(connection.execute("SELECT chunk_id, table_needs_review FROM chunks"))
        except sqlite3.OperationalError:
            return {}


def split_corpus(source: Path, output: Path, db_path: Path, target_limit: int, overlap_tokens: int) -> dict:
    source = source.resolve()
    output = output.resolve()
    db_path = db_path.resolve()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    # We only measure token counts here. The actual embedding model still has
    # its own 512-token input limit; allowing large counts avoids noisy warnings.
    tokenizer.model_max_length = 1_000_000
    review_flags = load_review_flags(db_path)
    files = sorted(source.rglob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No chunk JSONL files found in {source}")

    output.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    seen_ids: set[str] = set()
    for file_index, path in enumerate(files, start=1):
        relative_path = path.relative_to(source)
        out_path = output / relative_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with path.open(encoding="utf-8-sig") as source_stream, out_path.open("w", encoding="utf-8") as out_stream:
            for line_number, line in enumerate(source_stream, start=1):
                if not line.strip():
                    continue
                chunk = json.loads(line)
                counts["original_chunks"] += 1
                chunk_id = str(chunk.get("chunk_id") or "")
                if not chunk_id:
                    raise ValueError(f"Missing chunk_id in {path}:{line_number}")
                chunk["table_needs_review"] = int(review_flags.get(chunk_id, 0))
                pieces = split_one(chunk, tokenizer, target_limit, overlap_tokens)
                if len(pieces) > 1:
                    counts["parents_split"] += 1
                for piece in pieces:
                    if piece["chunk_id"] in seen_ids:
                        raise ValueError(f"Duplicate output chunk_id: {piece['chunk_id']}")
                    seen_ids.add(piece["chunk_id"])
                    if piece["embedding_token_count"] > target_limit:
                        raise ValueError(f"Output piece exceeds target token limit: {piece['chunk_id']}")
                    out_stream.write(json.dumps(piece, ensure_ascii=False) + "\n")
                    counts["output_chunks"] += 1
                    counts["review_flagged_pieces"] += int(piece["table_needs_review"])
                    counts["max_embedding_tokens"] = max(counts["max_embedding_tokens"], piece["embedding_token_count"])
        if file_index % 50 == 0 or file_index == len(files):
            print(f"Processed {file_index:,}/{len(files):,} paper files", flush=True)

    manifest = {
        "created_date": date.today().isoformat(),
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "output": str(output.relative_to(ROOT)).replace("\\", "/"),
        "model": MODEL_NAME,
        "tokenizer_loaded_local_only": True,
        "model_limit_tokens": MODEL_LIMIT,
        "target_limit_tokens_including_heading_and_special_tokens": target_limit,
        "overlap_target_tokens": overlap_tokens,
        "embedding_heading_limit_tokens": MAX_HEADING_TOKENS,
        "repeated_table_header_limit_tokens": MAX_TABLE_HEADER_TOKENS,
        "embedding_text_recipe": "Up to 80 BGE tokens of title and section context, followed by the raw piece text. Extremely long headings are shortened in embedding_text only; full title and section metadata remain unchanged.",
        "original_chunks": counts["original_chunks"],
        "output_chunks": counts["output_chunks"],
        "parents_split": counts["parents_split"],
        "review_flagged_pieces": counts["review_flagged_pieces"],
        "maximum_output_tokens": counts["max_embedding_tokens"],
        "link_fields": ["parent_chunk_id", "part_index", "part_count", "source_char_start", "source_char_end", "source_token_start", "source_token_end"],
        "table_handling": "When a child starts inside a table, repeat a clear column-name row in embedding_text where one can be identified, capped at 80 tokenizer tokens. Display text remains the original source slice. Each child keeps source ranges and the original page range.",
        "note": "This is a separate candidate corpus. It does not modify the current SQLite or Chroma indexes.",
    }
    (output / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--target-tokens", type=int, default=TARGET_LIMIT)
    parser.add_argument("--overlap-tokens", type=int, default=OVERLAP_TOKENS)
    args = parser.parse_args()
    result = split_corpus(args.source, args.output, args.db, args.target_tokens, args.overlap_tokens)
    print(f"Created {result['output_chunks']:,} chunks from {result['original_chunks']:,} original chunks")
    print(f"Split {result['parents_split']:,} original chunks; max embedding input is {result['maximum_output_tokens']} tokens")
    print(f"Saved separate corpus to {args.output}")


if __name__ == "__main__":
    main()
