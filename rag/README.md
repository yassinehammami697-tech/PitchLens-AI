# Football paper search

The app searches the paper collection in two ways:

- **Meaning search:** BGE-small turns the question into a vector and searches Chroma in `data/chroma_db_bge_small_split_v2`.
- **Word search:** SQLite FTS5 finds exact terms in `data/index/chunks_bge_small_split_v2.db`.
- **Combined search:** Reciprocal Rank Fusion (RRF) joins both ranked lists. Results include the paper, page range, section, and review flag for tables.

The question prefix for BGE-small lives in `rag/vector/build_chroma.py` and is shared by the app's search code. The model is loaded from the local cache; it is not downloaded automatically by the app.

The previous index and its settings are preserved under `archive_not_needed_for_app/historical_indexes/`. The app now uses the split index described in `data/index/embedding_manifest_bge_small_split_v2.json`.

## Important limit: long chunks

BGE-small can read at most 512 tokens at a time. In the old index, 8,299 of 16,743 inputs were longer than that limit, so their ends could be missing from the vectors. The new split index keeps every input at or below 450 tokens and links each piece to its original passage.

The current 50-question retrieval check is in `data/eval/retrieval_metrics_bge_small_split_v2_extended.json`. The 30-question first version remains in `data/eval/retrieval_metrics_bge_small_split_v2.json` for reference.

## Split BGE-small index

We built a separate index that splits long chunks into linked pieces. Each vector input is at most 450 BGE-small tokens, with about 50 tokens repeated between nearby pieces. Every piece stores its original chunk ID, part number, and source text range. Search can add nearby pieces from the same original passage. For split tables, clear column headings are also added to keyword search, while the displayed text stays linked to the original paper and page.

The current split index uses separate paths: `data/embedding_corpora/bge_small_split_v2/`, `data/index/chunks_bge_small_split_v2.db`, and `data/chroma_db_bge_small_split_v2/`. Its split profile is in `data/index/embedding_manifest_bge_small_split_v2.json`.

We compared both indexes on the same 50 questions. With up to five passages from one paper, split v2 reached hybrid Recall@5 and Recall@10 of 0.880, compared with 0.860 and 0.880 for the old index. The old index ranked exact passages higher on average (chunk MRR 0.703 vs. 0.666). Paper scores were close (Recall@5/10 0.960 for both; MRR 0.924 old and 0.928 split). Split v2 remains the app default because it avoids cutting off long passages. More questions and answer checks are needed.

To re-run the split-index evaluation:

```powershell
.\.venv\Scripts\python.exe -m rag.eval.run_eval `
  --output data/eval/retrieval_metrics_bge_small_split_v2_extended.json
```

To score the same 50 questions on the old baseline:

```powershell
.\.venv\Scripts\python.exe -m rag.eval.run_eval `
  --db archive_not_needed_for_app/historical_indexes/sqlite/chunks.db `
  --chroma archive_not_needed_for_app/historical_indexes/chroma/chroma_db `
  --collection football_papers_bge_small_v1 `
  --questions rag/eval/questions_extended.jsonl `
  --output data/eval/retrieval_metrics_bge_small_baseline_extended.json
```

The app uses the split index by default. To use the old baseline index in PowerShell:

```powershell
$env:RAG_SQLITE_DB = "archive_not_needed_for_app/historical_indexes/sqlite/chunks.db"
$env:RAG_CHROMA_PATH = "archive_not_needed_for_app/historical_indexes/chroma/chroma_db"
$env:RAG_CHROMA_COLLECTION = "football_papers_bge_small_v1"
.\.venv\Scripts\python.exe -m streamlit run rag/app.py
```

To return to the split index, close Streamlit and clear those settings:

```powershell
Remove-Item Env:RAG_SQLITE_DB, Env:RAG_CHROMA_PATH, Env:RAG_CHROMA_COLLECTION -ErrorAction SilentlyContinue
```

## Start the app

The main project is the **PitchLens website**. Follow [the website instructions](../web/README.md) to start its FastAPI backend and browser interface. The older Streamlit interface is still available for RAG development checks:

```powershell
.\.venv\Scripts\python.exe -m streamlit run rag/app.py
```

Written answers require Ollama to be running locally with the selected model installed. The default is `gemma3:4b`. The app keeps the model context at 4,096 tokens to limit memory use. Gemma 4B can be slow on an 8 GB computer.

To use another model already installed in Ollama, set `RAG_ANSWER_MODEL` before starting the app. For example, to switch back to Gemma 1B:

```powershell
$env:RAG_ANSWER_MODEL = "gemma3:1b"
.\.venv\Scripts\python.exe -m streamlit run rag/app.py
```

## Answer quality and known limits

Gemma 3 4B is the local default. A small check found that it usually explains football methods more clearly than Gemma 1B, but it is slower on this PC. One recent pitch-control answer took about 45 seconds and added a model-performance detail that the question did not ask for. The model can still add extra details or phrase an answer awkwardly, so answers should be checked against the cited paper.

The answer prompt adjusts detail to the question. It gives retrieved passages simple labels such as `[S1]`; the app converts them into source links. Metadata-only chunks and reference-list pages are filtered from the answer evidence. If Gemma does not use a source label, the app warns that the citation was added as a fallback. Model answers can still be wrong or unclear, so check the linked paper.

The chat keeps earlier questions in the current browser session. Source titles and page numbers are in the closed **Sources** panel. Exact paper text is in the separate, closed **Show paper passages** panel.

Table numbers repeat across papers. Table lookup now checks all indexed chunks for the exact table label, compares the table text with the question, and asks for the paper/topic when the match is unclear. Simple rank/player/observed-goal questions are read directly from the selected table so Gemma cannot mix up the columns. See `rag/eval/answer_quality_smoke_check.md` for the checks and limits.

The saved retrieval reports measure search quality, not answer quality. The 50-question Gemma answer evaluation is run with `\.venv\Scripts\python.exe rag/eval/run_answer_eval.py` while the website and Ollama are running. Its output records source matches and citation warnings; review the answers manually because a source match alone does not prove that an answer is correct.

## Rebuild the SQLite word index

```powershell
.\.venv\Scripts\python.exe -m rag.corpus.build_sqlite
```

This reads the canonical paper chunks and can build a new SQLite index. Older baseline indexes are kept in `archive_not_needed_for_app/historical_indexes/`. It does not change the Chroma vectors.

To rebuild the active split v2 word index from its prepared pieces:

```powershell
.\.venv\Scripts\python.exe -m rag.corpus.build_sqlite `
  --corpus data/embedding_corpora/bge_small_split_v2 `
  --db data/index/chunks_bge_small_split_v2.db
```

## Search from Python

```python
from rag.retrieval import HybridRetriever

search = HybridRetriever(
    "data/index/chunks_bge_small_split_v2.db",
    "data/chroma_db_bge_small_split_v2",
    collection_name="football_papers_bge_small_split_v2",
)
hits = search.search("How does expected goals measure shot quality?", limit=5)
for hit in hits:
    print(hit["title"], hit["page_start"], hit["page_end"], hit["retrieval_sources"])
```

Optional filters are `document="paper id"` and `content_type="table"` (or `text` / `formula`).

## Re-run retrieval evaluation

```powershell
.\.venv\Scripts\python.exe -m rag.eval.run_eval
```

The original 30 questions are in `rag/eval/questions.jsonl`. The 50-question set is `rag/eval/questions_extended.jsonl`. The command above evaluates split v2 with a five-passage-per-paper limit and writes scores to `data/eval/retrieval_metrics_bge_small_split_v2_extended.json`. To compare the old baseline, pass `--db archive_not_needed_for_app/historical_indexes/sqlite/chunks.db --chroma archive_not_needed_for_app/historical_indexes/chroma/chroma_db --collection football_papers_bge_small_v1`. Answer evaluation can be run with `python rag/eval/run_answer_eval.py` while the local website and Ollama are running. Results describe this question set; they do not prove how every possible question will work.
