# PitchLens local website

PitchLens is the website interface for the football research assistant. Its frontend is plain HTML, CSS, and JavaScript. Its FastAPI backend calls the existing local RAG search and Gemma answer code.

## Start it

Open PowerShell in the project folder and run:

```powershell
.\.venv\Scripts\python.exe -m uvicorn web.backend.main:app --host 127.0.0.1 --port 8000
```

Then open <http://127.0.0.1:8000> in your browser. Stop the server with `Ctrl+C`.

Ollama must be running, and `gemma3:4b` must be installed for chat answers. The website reuses the existing BGE-small split-v2 Chroma and SQLite indexes. It does not download models or packages when you start it.

## Project layout

- `frontend/` contains the page, styles, and browser code.
- `backend/main.py` serves the page and provides `/api/health`, `/api/status`, `/api/library`, and `/api/chat`.
- `/api/chat` calls `rag.generate.answer`, which performs hybrid retrieval and sends the selected evidence to local Gemma through Ollama.

The server binds to `127.0.0.1`, so it is available only on this computer by default.

## Paper names and PDFs

The site shows the full title read from each PDF. Its paper cards and answer citations open the matching PDF. The 481 original paper IDs stay unchanged inside the RAG index, so retrieval links remain stable. The named PDF files stay in their paper folders under `parsed_output/`.

`data/paper_catalog.json` maps each stable paper ID to its full title and PDF path. `scripts/paper_catalog.py` can rebuild this mapping from the PDFs and synchronize the title metadata used by the corpus. Run it without options to preview titles; use `--apply` to apply a reviewed update.

The existing index database was backed up before the titles were changed. Those large backup copies are preserved in `archive_not_needed_for_app/historical_indexes/` and are not required to run the current app.
