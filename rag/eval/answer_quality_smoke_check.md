# Answer quality smoke check

Date: 28 November 2026  
App: local Football Research Copilot  
Answer model: `gemma3:4b`  
Search: BGE-small split v2 with BM25 and RRF  
Scope: a few focused checks, not a full accuracy study

## What was checked

- **Pitch control:** The app retrieved the correct paper passage. Gemma explained the pitch grid and the attacking team's chance of controlling each area. It cited the app sources as `[1]` and `[2]`. It also added a model-performance detail that the question did not ask for, so answer focus still needs improvement.
- **Passing networks:** An earlier 4B check described shortest path and closeness centrality in readable terms and cited the paper. The 1B model had confused those measures with another network measure.
- **Table 5, observed goals:** The app now finds the goal-scorer table in the Bayesian paper and returns Suarez with 31 observed goals. It reads the player and observed-goal cells directly from the parsed table. The UI displays short citations and keeps paper passages closed.
- **Unclear table number:** A generic “What does Table 5 show?” question is set to ask which paper or table topic the user means, instead of guessing.
- **Source display:** Paper titles and page numbers are in a closed Sources panel. Exact retrieved paper text is in a separate, closed Show paper passages panel. The current browser session keeps earlier chat turns.

## Checks run

- Five local unit tests pass for table selection, table text extraction, ambiguous table handling, and citation cleanup.
- Python syntax compilation passes for `rag/app.py`, `rag/generate.py`, and `rag/store/sqlite_store.py`.
- The pitch-control question was tested in the live app after adding source labels. Its answer completed in about 45 seconds on this PC.
- The table question was tested in the live app and returned the correct player and observed-goal count.

## Known limits

- Gemma 4B can take around 20 to 45 seconds per answer after it is loaded, and the first answer can take longer while it loads.
- When Gemma 4B is loaded, available memory on this 8 GB PC can become very low. The model was unloaded after testing to release memory; it remains installed and Ollama can load it again when the app needs it.
- The answer style improved, but Gemma can still add extra detail or phrase an answer less naturally than ChatGPT. Review answers and their sources.
- The existing 50-question retrieval report evaluates search, not Gemma's answers. A complete 50-question answer-quality evaluation has not been run.

## Existing retrieval result

The saved 50-question comparison reports hybrid Recall@5 of 0.880 for split v2 and 0.860 for the old index; hybrid Recall@10 is 0.880 for both. Split v2 improves long-passage coverage, while the old index has a higher chunk MRR (0.703 vs. 0.666). These figures measure retrieval against the labeled question set; they do not mean every answer is correct.

## Answer length update — 29 November 2026

- Explanation and definition questions now receive instructions to use about 4–6 short, easy-English sentences, define the idea, explain how it works, and include an example when the papers support one. Explicit requests for a brief answer remain short; comparison and step-by-step questions get matching guidance.
- Removed the special expected-goals definition shortcut. Gemma now receives those questions too, so the app does not silently replace the assistant with a hard-coded answer.
- Python compilation and frontend JavaScript syntax checks passed. A mocked Ollama response confirmed that the explanation guidance reaches the model request and its `[S1]` citations are normalized to the selected paper source.
- A live Gemma check was not possible during this update: Ollama did not respond, and Windows reported about 0.65 GB free memory. The prompt change is in place, but Gemma's actual answer style still needs confirmation when Ollama is running and the PC has enough available memory.

## 29 November live review

- Ollama and the website were available for live checks. The xG answer now uses the paper's real introduction passage rather than a cover-page chunk, and it explains xG as the sum of shot probabilities. A narrow wording correction handles Gemma's recurring “average probability” phrasing.
- A 50-question answer/source run completed with `gemma3:4b`: 50 responses, 0 request errors, expected paper found for 45/50 questions, 1 citation warning, and 30.2 seconds average response time. See `data/eval/answer_quality_gemma3_4b_2026-11-29.jsonl` and `data/reports/answer_quality_gemma3_4b_2026-11-29.md`. The strict source match can count a relevant alternative paper as a miss, and it does not judge every factual sentence.
- Review found a wrong VAEP expansion, a wrong source and values for a named training-load table, and bibliography/empty-page evidence. Focused retrieval and filtering were added. Targeted live rechecks now return VAEP as “Valuing Actions by Estimating Probabilities” with offensive and defensive components; the Mendez-Villanueva row reports 103 youth players, 42 matches, and GPSports SPI Elite at 1 Hz; and the pitch-control query retrieves the expected paper.
- One Bayesian question still returned “not enough evidence” with a citation warning. This is a safe refusal but does not answer that question. The pitch-control answer also included extra model-performance details in the live response; the source recommendation prompt has since been tightened but still needs a fresh live check.
- Python, frontend JavaScript, and local tests passed after the retrieval and citation changes. These checks improve specific cases; they do not make every Gemma answer guaranteed correct.
