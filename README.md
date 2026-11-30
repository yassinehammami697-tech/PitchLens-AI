# PitchLens AI

PitchLens is a local football research assistant. It searches a library of football papers and uses Gemma to write answers with links to the supporting papers.

## What it uses

- **Website:** HTML, CSS, and JavaScript
- **Backend:** FastAPI and Uvicorn
- **Search:** BGE-small vectors in Chroma, plus SQLite BM25 keyword search combined with reciprocal rank fusion (RRF)
- **Answer model:** Gemma 3 4B through Ollama, running on the same computer

The app is designed for local educational use. It does not send questions to a hosted AI service.

## Features

- Search and ask questions about the local paper library
- Read answers with numbered citations and open the supporting paper
- Inspect retrieved paper passages when needed
- Look up supported table values and ask for clarification when a table number is unclear
- Browse papers by their full titles

## Run locally

You need Python, Ollama, and a prepared local paper index. Install Gemma once with Ollama if it is not already installed:

```cmd
ollama pull gemma3:4b
```

In one terminal, start Ollama and load the model:

```cmd
ollama run gemma3:4b
```

In a second terminal, from this project folder, install the Python packages and start the website:

```cmd
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.venv\Scripts\python.exe -m uvicorn web.backend.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. Keep both terminal windows open while you use the site. Stop the website with **Ctrl+C** in its terminal.

The default app expects the split-v2 index at `data/index/chunks_bge_small_split_v2.db` and `data/chroma_db_bge_small_split_v2/`, plus the paper files and catalog. These large, corpus-specific files are kept out of the public source repository. Follow [the RAG setup notes](rag/README.md) to build indexes for papers you are allowed to use.

## Checks

Run the small local checks with:

```cmd
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The checked-in question sets and saved retrieval reports help compare search behavior. They do not guarantee that every model answer is correct; check the cited papers for important claims.

For the 50-question answer/source check, start the website and Ollama, then run:

```cmd
.venv\Scripts\python.exe rag\eval\run_answer_eval.py
```

## Project structure

- `web/` — website, API, and paper catalog tools
- `rag/` — retrieval, answer generation, index-building code, and evaluation questions
- `tests/` — focused checks for citations and table lookup
- `design/` — interface mockups
- `data/`, `parsed_output/` — local corpus and indexes; not for GitHub
- `archive_not_needed_for_app/` — preserved old experiments and unrelated local data

## Before publishing

The paper PDFs, indexes, Python environment, and archived research data are excluded from Git. Check the rights for every paper before sharing PDFs. Choose a license for the project code before publishing a public repository; no license has been selected yet.
