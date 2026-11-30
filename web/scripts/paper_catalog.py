"""Build a verified display-title catalog and safely rename local paper PDFs."""

from __future__ import annotations

import argparse
import difflib
import json
import re
import shutil
import sqlite3
import unicodedata
from datetime import datetime
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
PAPERS = ROOT / "parsed_output"
DB = ROOT / "data" / "index" / "chunks_bge_small_split_v2.db"
CATALOG = ROOT / "web" / "data" / "paper_catalog.json"
REPORTS = ROOT / "data" / "reports"


def norm(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    return "".join(char for char in value if char.isalnum())


def clean_title(value: str) -> str:
    value = unicodedata.normalize("NFC", value)
    value = value.replace("\ufffd", " ").replace("\u00ad", "")
    value = re.sub(r"\s+", " ", value).strip(" \t\r\n:;|-")
    value = re.sub(r"\s+([,.;:!?])", r"\1", value)
    value = re.sub(r"\bDi\s+erent\b", "Different", value, flags=re.I)
    value = re.sub(r"\bDi\s+erences\b", "Differences", value, flags=re.I)
    value = re.sub(r"\bE\s+ects\b", "Effects", value, flags=re.I)
    value = re.sub(r"\bE\s+ect\b", "Effect", value, flags=re.I)
    return value


def title_matches_page(title: str, page_text: str) -> bool:
    title_words = re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", title).casefold())
    page_words = set(re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", page_text).casefold()))
    if not title_words:
        return False
    page_by_initial: dict[str, list[str]] = {}
    for candidate in page_words:
        if len(candidate) >= 6:
            page_by_initial.setdefault(candidate[0], []).append(candidate)
    matched = 0
    for word in title_words:
        if word in page_words:
            matched += 1
        elif len(word) >= 6 and any(
            abs(len(candidate) - len(word)) <= 2
            and difflib.SequenceMatcher(None, word, candidate).ratio() >= 0.83
            for candidate in page_by_initial.get(word[0], [])
        ):
            matched += 1
    return matched / len(title_words) >= 0.82


def page_heading(folder: Path, page_text: str) -> tuple[str, str]:
    block_files = list(folder.glob("*_blocks.json"))
    if block_files:
        try:
            data = json.loads(block_files[0].read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}
        headings = [
            clean_title(str(block.get("content") or ""))
            for block in data.get("blocks", [])
            if block.get("page") == 1 and block.get("type") == "heading"
        ]
        generic = re.compile(r"^(?:\d+(?:\.\d+)*|[IVXLC]+)\.?\s+", re.I)
        headings = [
            item for item in headings
            if len(item) >= 14
            and item.casefold() not in {"abstract", "introduction", "contents", "research article", "original article", "review article"}
            and not generic.search(item)
            and not re.search(r"@|\borcid\b|\b(university|department|dept\.?|faculty|institute|laboratory|college|school)\b", item, re.I)
            and item.count(",") < 4
        ]
        if headings:
            # Prefer the earliest clean first-page heading found in PDF text.
            # If OCR split a ligature, use the longest plausible paper heading.
            compact_page = norm(page_text)
            matching = [(compact_page.find(norm(item)), item) for item in headings if norm(item) and norm(item) in compact_page]
            title = min(matching, key=lambda item: item[0])[1] if matching else max(headings, key=lambda item: (len(item), item.count(" ")))
            verified = title_matches_page(title, page_text)
            return title, "first-page heading verified against PDF text" if verified else "first-page heading; OCR or layout differs"

    lines = [clean_title(line) for line in page_text.splitlines()]
    lines = [line for line in lines if line and line.casefold() not in {"abstract", "introduction", "research article", "review article"}]
    for index, line in enumerate(lines[:35]):
        if len(line) >= 35 and not re.search(r"\b(abstract|keywords|received|accepted|doi|https?://)\b", line, re.I):
            if index + 1 < len(lines) and len(lines[index + 1]) < 90 and not re.search(r"\d|@|university|department|author", lines[index + 1], re.I):
                return clean_title(f"{line} {lines[index + 1]}"), "first-page PDF text"
            return line, "first-page PDF text"
    return "", "unresolved"


def safe_filename(title: str, max_chars: int = 155) -> str:
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", title)
    value = re.sub(r"\s+", " ", value).strip(" .")
    value = value[:max_chars].rstrip(" .")
    if not value:
        value = "Football research paper"
    return value + ".pdf"


def sync_paper_metadata(entries: list[dict]) -> int:
    """Keep source chunk metadata and extracted-paper metadata in sync."""
    touched = 0
    for entry in entries:
        if "title" not in entry:
            continue
        document, title = entry["document"], entry["title"]
        for corpus_root in (ROOT / "Chunking_Part" / "PDFS_CHUNKS_TOTAL", ROOT / "data" / "clean_chunks"):
            chunk_files = list((corpus_root / document).glob("*.jsonl")) if (corpus_root / document).is_dir() else []
            for chunk_file in chunk_files:
                updated_lines = []
                changed = False
                for line in chunk_file.read_text(encoding="utf-8").splitlines():
                    record = json.loads(line)
                    if record.get("title") != title:
                        record["title"] = title
                        changed = True
                    updated_lines.append(json.dumps(record, ensure_ascii=False))
                if changed:
                    chunk_file.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")
                    touched += 1

        parsed_folder = PAPERS / document
        for metadata_file in parsed_folder.glob("*_blocks.json"):
            try:
                metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            metadata["title"] = title
            metadata["filename"] = Path(entry["pdf_relative_path"]).name
            metadata_file.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            touched += 1
    return touched


def build_catalog() -> list[dict]:
    entries = []
    for folder in sorted(PAPERS.iterdir(), key=lambda path: path.name.casefold()):
        if not folder.is_dir():
            continue
        pdfs = list(folder.glob("*.pdf"))
        # parsed_output can retain a few empty folders from removed source files.
        if not pdfs and not any(folder.iterdir()):
            continue
        if len(pdfs) != 1:
            entries.append({"document": folder.name, "error": f"Expected 1 PDF, found {len(pdfs)}"})
            continue
        pdf_path = pdfs[0]
        try:
            with pymupdf.open(pdf_path) as pdf:
                first_page = pdf[0].get_text("text") if len(pdf) else ""
                pdf_meta = clean_title(str((pdf.metadata or {}).get("title") or ""))
        except Exception as exc:
            entries.append({"document": folder.name, "error": f"PDF read failed: {type(exc).__name__}"})
            continue

        # PDF metadata is used only when it is a real title, not the hashed filename.
        original_stem = folder.name
        meta_is_real = bool(
            pdf_meta
            and norm(pdf_meta) != norm(original_stem)
            and bool(norm(pdf_meta))
            and len(norm(pdf_meta)) >= 8
            and norm(pdf_meta) not in {"paper", "article", "document"}
            and norm(pdf_meta) in norm(first_page)
        )
        heading, source = page_heading(folder, first_page)
        title = pdf_meta if meta_is_real else heading
        title_source = "PDF metadata title" if meta_is_real else source
        if not title:
            title = clean_title(original_stem.rsplit("_", 1)[0]) or folder.name
            title_source = "filename fallback; needs manual review"

        verified = title_matches_page(title, first_page)
        entries.append({
            "document": folder.name,
            "title": title,
            "title_source": title_source,
            "verified_on_page_1": verified,
            "pdf_relative_path": str(pdf_path.relative_to(ROOT)).replace("\\", "/"),
            "current_filename": pdf_path.name,
            "professional_filename": safe_filename(title),
        })
    return entries


def preview(entries: list[dict]) -> None:
    valid = [entry for entry in entries if "title" in entry]
    unverified = [entry for entry in valid if not entry["verified_on_page_1"]]
    fallback = [entry for entry in valid if "fallback" in entry["title_source"] or "unresolved" in entry["title_source"]]
    print(f"Papers found: {len(entries)}")
    print(f"Titles found: {len(valid)}")
    print(f"Titles verified against PDF page 1: {len(valid) - len(unverified)}")
    print(f"Need manual review: {len(unverified) + len(fallback)}")
    print("\nSample titles:")
    for entry in valid[:12]:
        print(f"- {entry['document']} => {entry['title']} [{entry['title_source']}; verified={entry['verified_on_page_1']}]")
    if unverified or fallback:
        print("\nReview these papers:")
        for entry in (unverified + fallback)[:50]:
            print(f"- {entry['document']}: {entry.get('title')} ({entry.get('title_source')})")


def apply(entries: list[dict]) -> None:
    errors = [entry for entry in entries if "error" in entry]
    if errors:
        raise SystemExit(f"Stopped safely: {len(errors)} non-empty PDF folders could not be read. Run preview and fix those first.")
    unresolved = [entry for entry in entries if not entry["verified_on_page_1"]]
    if unresolved:
        raise SystemExit(f"Stopped safely: {len(unresolved)} titles did not match page 1 text. Review before applying.")

    with sqlite3.connect(DB) as connection:
        indexed = {row[0] for row in connection.execute("SELECT DISTINCT document FROM chunks")}
    catalog_ids = {entry["document"] for entry in entries if "title" in entry}
    if indexed != catalog_ids:
        missing = indexed - catalog_ids
        extra = catalog_ids - indexed
        raise SystemExit(f"Stopped safely: PDF/index IDs differ (missing PDFs={len(missing)}, extra PDFs={len(extra)}).")

    REPORTS.mkdir(parents=True, exist_ok=True)
    backup = REPORTS / f"chunks_bge_small_split_v2_before_titles_{datetime.now():%Y%m%d_%H%M%S}.db"
    with sqlite3.connect(DB) as source, sqlite3.connect(backup) as target:
        source.backup(target)

    rename_plan = []
    for entry in entries:
        old_path = ROOT / entry["pdf_relative_path"]
        new_path = old_path.with_name(entry["professional_filename"])
        if old_path != new_path:
            if new_path.exists() and new_path != old_path:
                raise SystemExit(f"Stopped safely: target filename already exists: {new_path}")
            rename_plan.append((old_path, new_path, entry))

    completed = []
    try:
        for old_path, new_path, entry in rename_plan:
            old_path.rename(new_path)
            completed.append((old_path, new_path, entry))
    except OSError:
        for old_path, new_path, _ in reversed(completed):
            new_path.rename(old_path)
        raise

    renamed_targets = {entry["document"]: new_path for _, new_path, entry in rename_plan}
    for entry in entries:
        if "title" not in entry:
            continue
        new_path = renamed_targets.get(entry["document"], ROOT / entry["pdf_relative_path"])
        entry.pop("current_filename", None)
        entry["original_filename"] = f"{entry['document']}.pdf"
        entry["pdf_relative_path"] = str(new_path.relative_to(ROOT)).replace("\\", "/")

    with sqlite3.connect(DB) as connection:
        connection.execute("CREATE TEMP TABLE paper_titles (document TEXT PRIMARY KEY, title TEXT NOT NULL)")
        connection.executemany(
            "INSERT INTO paper_titles(document, title) VALUES (?, ?)",
            [(entry["document"], entry["title"]) for entry in entries if "title" in entry],
        )
        connection.execute(
            """UPDATE chunks SET title = (
                   SELECT paper_titles.title FROM paper_titles WHERE paper_titles.document = chunks.document
               ) WHERE document IN (SELECT document FROM paper_titles)"""
        )
        connection.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")
        connection.commit()

    CATALOG.parent.mkdir(parents=True, exist_ok=True)
    if CATALOG.exists():
        previous_catalog = CATALOG.with_name("paper_catalog_before_update.json")
        if not previous_catalog.exists():
            shutil.copy2(CATALOG, previous_catalog)
    valid_entries = [entry for entry in entries if "title" in entry]
    CATALOG.write_text(json.dumps({"created_at": datetime.now().isoformat(timespec="seconds"), "papers": valid_entries}, ensure_ascii=False, indent=2), encoding="utf-8")
    synced = sync_paper_metadata(valid_entries)
    print(f"Applied {len(valid_entries)} full titles to the index and PDF filenames.")
    print(f"Synchronized {synced} source chunk and parsed metadata files.")
    print(f"SQLite backup: {backup.relative_to(ROOT)}")
    print(f"Catalog: {CATALOG.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="Rename PDFs and update local display titles")
    args = parser.parse_args()
    papers = build_catalog()
    if args.apply:
        apply(papers)
    else:
        preview(papers)
