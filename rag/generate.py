"""Grounded answer generation through a local Ollama Gemma endpoint."""

from __future__ import annotations

import json
import os
import re
from typing import TYPE_CHECKING
import urllib.error
import urllib.request

if TYPE_CHECKING:
    from rag.retrieval import HybridRetriever


_TABLE_STOP_WORDS = {
    "table", "according", "which", "what", "does", "show", "shows", "from",
    "who", "listed", "rank", "ranked", "highest", "value", "values", "their",
    "they", "this", "that", "with", "have", "has", "how", "many", "were",
    "was", "are", "and", "the", "for", "into", "about", "score", "scored",
    "first", "second", "third", "top", "number", "paper", "football",
}
_SOURCE_RECOMMENDATION_RE = re.compile(
    r"\b(which paper|which study|what paper|what study|what should i retrieve|need a citation)\b",
    re.IGNORECASE,
)


def _table_query_terms(question: str) -> set[str]:
    return {
        token for token in re.findall(r"[a-z0-9]+", question.casefold())
        if len(token) > 2 and token not in _TABLE_STOP_WORDS
    }


def _table_content(candidate: dict, table_number: str) -> str:
    """Extract the requested table rows, excluding nearby prose and figures."""
    label = re.compile(rf"\btable\s+{re.escape(table_number)}\s*:", re.IGNORECASE)
    lines = [line.strip() for part in candidate["parts"] for line in part.get("text", "").splitlines()]
    start = next((index for index, line in enumerate(lines) if label.search(line)), None)
    if start is None:
        return ""
    table_lines = [lines[start]]
    saw_pipe_row = False
    for line in lines[start + 1:]:
        if line.startswith("|") or ("|" in line and set(line) <= set("-|: ")):
            table_lines.append(line)
            saw_pipe_row = True
        elif not line:
            if saw_pipe_row:
                continue
        elif saw_pipe_row:
            break
    return " ".join(table_lines).casefold()


def _select_table_candidate(question: str, candidates: list[dict]) -> dict | None:
    """Select a table only when its topic is a clear match for the question."""
    if not candidates:
        return None
    quoted_title = re.search(r"\btitled\s+['\"]([^'\"]+)['\"]", question, re.IGNORECASE)
    terms = _table_query_terms(question)
    scored: list[tuple[int, dict]] = []
    for candidate in candidates:
        parts = candidate["parts"]
        number = re.search(r"\btable\s+(\d+)\b", question, re.IGNORECASE).group(1)
        body = _table_content(candidate, number)
        title = (parts[0].get("title") or parts[0].get("document") or "").casefold()
        if quoted_title:
            if quoted_title.group(1).casefold() not in body:
                continue
            score = 100
        else:
            words = set(re.findall(r"[a-z0-9]+", body))
            aliases = {"goals": {"goal", "goals"}, "goal": {"goal", "goals"},
                       "players": {"player", "players"}, "player": {"player", "players"}}
            score = sum(bool(words.intersection(aliases.get(term, {term}))) for term in terms)
            table_heading = body.split("|", 1)[0]
            title_words = set(re.findall(r"[a-z0-9]+", table_heading))
            score += sum(bool(title_words.intersection(aliases.get(term, {term}))) for term in terms)
        scored.append((score, candidate))
    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored:
        return None
    if quoted_title:
        return scored[0][1] if len(scored) == 1 or scored[0][0] > scored[1][0] else None
    # Generic or tied questions should ask for a paper/topic instead of
    # quietly choosing the wrong table with the same number.
    best_score = scored[0][0]
    next_score = scored[1][0] if len(scored) > 1 else -1
    if best_score < 2 or best_score <= next_score:
        return None
    return scored[0][1]


def _normalize_answer_citations(text: str, evidence: list[dict]) -> tuple[str, bool, set[str]]:
    """Replace model labels with verified local passage IDs and remove paper references."""
    valid_ids = {item["chunk_id"] for item in evidence}
    text = re.sub(
        r"\[\s*S(\d+(?:\s*,\s*S?\d+)*)\s*\]",
        lambda match: " ".join(
            f"[{evidence[number - 1]['chunk_id']}]"
            for number in (int(value) for value in re.findall(r"S?(\d+)", match.group(1), re.IGNORECASE))
            if 1 <= number <= len(evidence)
        ),
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]", "", text)
    cited_ids = set(re.findall(r"\[([A-Za-z0-9_-]{8,}(?:::[A-Za-z0-9_-]+)?)\]", text))
    cited_ids &= valid_ids
    if cited_ids:
        last_citation_end = max(text.rfind(f"[{source_id}]") + len(source_id) + 2 for source_id in cited_ids)
        while last_citation_end < len(text) and text[last_citation_end] in ".!?":
            last_citation_end += 1
        return text[:last_citation_end].rstrip(), False, cited_ids

    warning = True
    if evidence and not text.casefold().startswith("the papers do not provide enough evidence"):
        text = text.rstrip(" .") + f" [{evidence[0]['chunk_id']}]"
    return text, warning, set()


def _answer_length_guidance(question: str) -> str:
    """Match answer detail to what the user asked, instead of one fixed cap."""
    question = question.casefold().strip()
    asks_short = re.search(r"\b(briefly|quick answer|short answer|one sentence|in one line|tl;?dr)\b", question)
    if asks_short:
        return "The user asked for a short answer. Use 1–3 clear sentences and stop when the point is complete."

    if _SOURCE_RECOMMENDATION_RE.search(question):
        return (
            "Recommend the single best matching paper by its full title and give one short reason it fits. "
            "Do not repeat the question or add unrelated results."
        )

    asks_compare = re.search(r"\b(compare|comparison|contrast|versus|vs\.?|difference between)\b", question)
    asks_steps = re.search(r"\b(step by step|list the steps|what are the steps|how do i)\b", question)
    asks_explain = re.search(
        r"\b(explain|how does|how do|why does|why do|describe|walk me through|what is|what are|"
        r"what does .+ mean|define|definition|summari[sz]e)\b",
        question,
    )
    if asks_steps:
        return (
            "Give the steps in order, with enough detail to make each step clear. "
            "Use a short numbered list when there are three or more steps."
        )
    if asks_compare:
        return (
            "Compare the items directly. Explain each one, then state the main difference and why it matters. "
            "Use about 4–6 short sentences, or a small list if that is clearer."
        )
    if asks_explain:
        return (
            "The user is asking to understand an idea. Give a complete, easy-English explanation in about 4–6 short sentences. "
            "Define it, explain how it works, and add a simple example or practical meaning when the evidence supports one. "
            "Explain any technical word the user needs. Include a limitation only when the papers mention one."
        )
    return (
        "Answer every part directly in about 2–4 short sentences. Add a brief clarification only if it helps the user understand the answer."
    )


def _has_usable_evidence(item: dict) -> bool:
    """Ignore cover-page and metadata-only chunks that cannot ground an answer."""
    section = str(item.get("section", "")).strip().casefold()
    if section in {"references", "bibliography", "works cited"}:
        return False
    text = re.sub(r"(?im)^\s*(?:paper|section):.*$", " ", item.get("text", ""))
    words = re.findall(r"[a-z0-9]+", text.casefold())
    return len(words) >= 12


def _correct_known_xg_wording(text: str) -> str:
    """Fix two recurring xG phrases that confuse expected goals with probability."""
    text = re.sub(
        r"Expected goals\s*\(xG\) is a way to estimate how likely a team is to score based on their individual shots",
        "Expected goals (xG) estimates the expected number of goals from a team's shots",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\baverage scoring probability\b", "sum of shot probabilities", text, flags=re.IGNORECASE)
    return re.sub(r"\bshould score\b", "is expected to score", text, flags=re.IGNORECASE)


def _trim_source_recommendation(question: str, text: str) -> str:
    """Keep paper-pick requests to a title and one short reason."""
    if not _SOURCE_RECOMMENDATION_RE.search(question):
        return text
    first_paragraph = re.split(r"\n\s*\n", text.strip(), maxsplit=1)[0]
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z\"“])", first_paragraph)
    return " ".join(sentences[:2]).strip()


def answer(question: str, retriever: "HybridRetriever", model: str = "gemma3:4b", limit: int = 4) -> dict:
    model = os.environ.get("RAG_ANSWER_MODEL", model)
    table_match = re.search(r"\btable\s+(\d+)\b", question, re.IGNORECASE)
    explanation_request = bool(re.search(
        r"\b(explain|how does|how do|why does|why do|describe|walk me through|what is|what are|"
        r"what does .+ mean|define|definition|summari[sz]e)\b",
        question,
        re.IGNORECASE,
    ))
    if table_match:
        # Table IDs repeat across papers, so search a wider set before choosing
        # the table that matches the user's title or subject.
        evidence = retriever.search(question, limit=30, candidate_k=100)
    else:
        # Explanations can use an extra relevant passage group; specific topics
        # also receive a focused query to improve evidence selection.
        evidence = retriever.search(question, limit=max(limit, 8) if explanation_request else limit)
        is_xg_question = bool(re.search(r"\bxg\b|\bexpected goals?\b", question, re.IGNORECASE))
        if explanation_request and is_xg_question:
            focused = retriever.search(
                "expected goals expected number of goals shot-level scoring probabilities football",
                limit=8,
            )
            focused_ids = {item["chunk_id"] for item in focused}
            evidence = focused + [item for item in evidence if item["chunk_id"] not in focused_ids]
        elif explanation_request and re.search(r"\bvaep\b", question, re.IGNORECASE):
            focused = retriever.search(
                "VAEP Valuing Actions by Estimating Probabilities offensive value defensive value",
                limit=8,
            )
            focused_ids = {item["chunk_id"] for item in focused}
            evidence = focused + [item for item in evidence if item["chunk_id"] not in focused_ids]
        else:
            named_study = re.search(
                r"\b([A-Z][A-Za-z]+(?:-[A-Z][A-Za-z]+)*)\s+et al\.\s*\((19\d{2}|20\d{2})\)",
                question,
            )
            if named_study:
                author, year = named_study.groups()
                # Years appear frequently in references, so inspect a wide
                # keyword set, then keep only chunks that name this author/year.
                exact_hits = retriever.store.search_bm25(f"{author} {year}", limit=2000)
                author_key = author.casefold().replace("-", " ")
                exact_hits = [
                    item for item in exact_hits
                    if author_key in item.get("text", "").casefold().replace("-", " ")
                    and year in item.get("text", "")
                ]
                if re.search(r"\btable\b", question, re.IGNORECASE):
                    exact_hits.sort(key=lambda item: "|" in item.get("text", ""), reverse=True)
                exact_ids = {item["chunk_id"] for item in exact_hits}
                evidence = exact_hits + [item for item in evidence if item["chunk_id"] not in exact_ids]
            elif re.search(r"\btracking\b", question, re.IGNORECASE) and re.search(r"\bcontrol\b", question, re.IGNORECASE):
                focused = retriever.search(
                    "football pitch control model player tracking locations control probability area",
                    limit=8,
                )
                focused_ids = {item["chunk_id"] for item in focused}
                evidence = focused + [item for item in evidence if item["chunk_id"] not in focused_ids]
        evidence = [item for item in evidence if _has_usable_evidence(item)]
    if not evidence:
        return {"answer": "I could not find relevant evidence in the indexed papers.", "sources": []}

    if not table_match:
        # Small models are easily distracted by unrelated passages. Keep a
        # single group for ordinary and xG definition questions. Other
        # explanations may use a second group when it adds useful support.
        selected_parents: list[str] = []
        compare_request = re.search(r"\b(compare|comparison|contrast|versus|vs\.?|difference|differ)\b", question, re.IGNORECASE)
        if explanation_request and not compare_request:
            selected_groups: list[tuple[str, str]] = []
            is_xg_question = bool(re.search(r"\bxg\b|\bexpected goals?\b", question, re.IGNORECASE))
            max_groups = 1 if is_xg_question else 2
            for item in evidence:
                document = str(item.get("document") or item.get("title") or "")
                parent_id = item.get("parent_chunk_id") or item["chunk_id"]
                group = (document, parent_id)
                if group not in selected_groups:
                    selected_groups.append((document, parent_id))
                if len(selected_groups) >= max_groups:
                    break
            evidence = [
                item for item in evidence
                if (str(item.get("document") or item.get("title") or ""),
                    item.get("parent_chunk_id") or item["chunk_id"]) in selected_groups
            ]
        else:
            max_parents = 2 if compare_request else 1
            for item in evidence:
                parent_id = item.get("parent_chunk_id") or item["chunk_id"]
                if parent_id not in selected_parents and len(selected_parents) < max_parents:
                    selected_parents.append(parent_id)
            evidence = [
                item for item in evidence
                if (item.get("parent_chunk_id") or item["chunk_id"]) in selected_parents
            ]

    # Table numbers repeat across papers. Search the local SQLite index for
    # every exact table label, then choose by topic only when the match is clear.
    anchors = []
    if table_match:
        table_number = table_match.group(1)
        candidates = retriever.store.find_table_candidates(table_number)
        selected_table = _select_table_candidate(question, candidates)
        if not candidates:
            return {
                "answer": f"I could not find Table {table_number} in the indexed papers. Please check the table number or name the paper.",
                "sources": [],
                "cited_sources": [],
                "citation_warning": False,
                "needs_clarification": True,
            }
        if not selected_table:
            return {
                "answer": f"I found several papers with a Table {table_number}, and I cannot tell which one you mean. Please include the paper name or a more specific table topic.",
                "sources": [],
                "cited_sources": [],
                "citation_warning": False,
                "needs_clarification": True,
            }
        evidence = selected_table["parts"]
        anchors = [
            item for item in evidence
            if re.search(rf"\btable\s+{re.escape(table_number)}\s*:", item.get("text", ""), re.IGNORECASE)
        ][:1]

    blocks = []
    if table_match and anchors:
        # Turn a split markdown table into labeled rows. Small local models
        # often confuse adjacent numeric columns when the header and rows are
        # sent as separate chunks.
        table_parent_ids = {
            item.get("parent_chunk_id") or item["chunk_id"]
            for item in anchors
        }
        table_items = [
            item for item in evidence
            if (item.get("parent_chunk_id") or item["chunk_id"]) in table_parent_ids
        ]
        header_cells = None
        data_rows = []
        for item in table_items:
            for line in item.get("text", "").splitlines():
                stripped = line.strip()
                if not stripped.startswith("|") or stripped.count("|") < 3:
                    continue
                cells = [cell.strip() for cell in stripped.strip("|").split("|")]
                if all(re.fullmatch(r":?-{2,}:?", cell.replace(" ", "")) for cell in cells):
                    continue
                if header_cells is None and any(re.search(r"[A-Za-z]", cell) for cell in cells):
                    header_cells = cells
                    continue
                if cells and cells[0].isdigit():
                    data_rows.append((cells, item["chunk_id"]))
        if header_cells and data_rows:
            # Answer simple rank/column lookups directly from the parsed row.
            # This avoids asking a small language model to do table arithmetic.
            player_index = next((i for i, name in enumerate(header_cells) if "player" in name.casefold()), None)
            observed_index = next((i for i, name in enumerate(header_cells) if "observed" in name.casefold() and "rank" not in name.casefold()), None)
            rank_index = next((i for i, name in enumerate(header_cells) if "rank" in name.casefold()), None)
            rank_match = re.search(
                r"\brank(?:ed)?\s+(?:no\.?\s*)?#?([0-9]+|first|second|third)\b",
                question,
                re.IGNORECASE,
            )
            rank_number = None
            if rank_match:
                rank_number = {"first": "1", "second": "2", "third": "3"}.get(
                    rank_match.group(1).casefold(), rank_match.group(1)
                )
            quantile_index = next((i for i, name in enumerate(header_cells) if "quantile" in name.casefold()), None)
            selected_row = None
            if rank_number and rank_index is not None:
                selected_row = next((entry for entry in data_rows if len(entry[0]) > rank_index and entry[0][rank_index] == rank_number), None)
            elif observed_index is not None and re.search(
                r"\b(?:most|highest|maximum|max)\b.{0,40}\bobserved\b|\bobserved\b.{0,40}\b(?:most|highest|maximum|max)\b",
                question,
                re.IGNORECASE,
            ):
                numeric_rows = []
                for entry in data_rows:
                    try:
                        numeric_rows.append((float(entry[0][observed_index]), entry))
                    except (ValueError, IndexError):
                        continue
                if numeric_rows:
                    selected_row = max(numeric_rows, key=lambda pair: pair[0])[1]
            elif quantile_index is not None and re.search(r"\b(highest|top)\b", question, re.IGNORECASE):
                numeric_rows = []
                for entry in data_rows:
                    try:
                        numeric_rows.append((float(entry[0][quantile_index]), entry))
                    except (ValueError, IndexError):
                        continue
                if numeric_rows:
                    selected_row = max(numeric_rows, key=lambda pair: pair[0])[1]
            elif player_index is not None:
                name_terms = [
                    entry for entry in data_rows
                    if len(entry[0]) > player_index
                    and entry[0][player_index].casefold() in question.casefold()
                ]
                if name_terms:
                    selected_row = name_terms[0]
            if selected_row and player_index is not None and observed_index is not None:
                cells, row_source = selected_row
                if len(cells) > max(player_index, observed_index):
                    player_name, observed_value = cells[player_index], cells[observed_index]
                    source_ids = list(dict.fromkeys([*(item["chunk_id"] for item in anchors), row_source]))
                    answer_text = (
                        f"The player ranked first is {player_name}, with {observed_value} observed goals."
                        if rank_number == "1" else
                        f"The player at rank {rank_number} is {player_name}, with {observed_value} observed goals."
                        if rank_number else f"{player_name} has {observed_value} observed goals."
                    )
                    if (not rank_number and quantile_index is not None and len(cells) > quantile_index
                            and not re.search(r"\bobserved\b", question, re.IGNORECASE)):
                        answer_text = f"{player_name} has the highest listed quantile and {observed_value} goals in the Observed column."
                    answer_text += " " + " ".join(f"[{source_id}]" for source_id in source_ids)
                    source_set = set(source_ids)
                    return {
                        "answer": answer_text,
                        "sources": evidence,
                        "cited_sources": [item for item in evidence if item["chunk_id"] in source_set],
                        "citation_warning": False,
                    }

    if table_match:
        return {
            "answer": f"I found Table {table_match.group(1)}, but I could not safely match the requested row and column. Please name the paper and the table topic.",
            "sources": evidence,
            "cited_sources": [],
            "citation_warning": True,
        }

    for source_number, item in enumerate(evidence, start=1):
        citation = item["chunk_id"]
        pages = f"pp. {item['page_start']}–{item['page_end']}" if item.get("page_start") else "page unavailable"
        blocks.append(f"[S{source_number}] {item.get('title') or item.get('document')} — {item.get('section', '')} ({pages})\n{item['text']}")
    length_guidance = _answer_length_guidance(question)
    system = (
        "You are a helpful football research assistant. Use only the supplied paper evidence. "
        "Explain the answer in clear, natural, easy English, as if helping a student understand the idea. "
        "Use your own words; do not copy full sentences from the papers. Briefly explain technical terms when useful. "
        "Start with the direct answer, then explain the detail needed to understand it. Answer every part in order. "
        "Do not make an explanation too short just to save words, and do not add filler. "
        "Use only details stated in the supplied evidence. Do not add specific model inputs or made-up football examples "
        "unless the supplied passages support them. If no example is supported, explain the idea without inventing one. "
        "For xG, total xG is the sum of shot probabilities and describes expected scoring volume. Never call total xG "
        "an average probability or say a team 'should score' a particular number of goals. Do not claim that a shot pattern "
        "raises or lowers scoring certainty unless the supplied evidence states that direction. "
        "Treat similar measures such as xG and xG+ as different. If comparing items, name each one and explain it separately. "
        f"{length_guidance} "
        "For a question about how a method works, explain the method and do not add unrelated model results or paper findings. "
        "Do not add unrelated background, guesses, or a follow-up question. "
        "Cite the evidence using its label, such as [S1] or [S2], at the end of each sentence. "
        "Never use numbered citations copied from inside a paper as your source citation. "
        "Do not add headings or repeat the question. "
        "If the evidence does not answer the question, reply exactly: The papers do not provide enough evidence to answer this."
    )
    payload = json.dumps({
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\nEvidence:\n\n" + "\n\n".join(blocks)
                    + f"\n\n{length_guidance} Focus on the question and use your own words. Cite each factual sentence with the matching source label, like [S1]. Do not copy a paper's own reference numbers."
                ),
            },
        ],
        "options": {"temperature": 0.0, "num_predict": 240, "num_ctx": 4096},
    }).encode("utf-8")
    endpoint = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/") + "/api/chat"
    req = urllib.request.Request(endpoint, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(
            f"Cannot reach Ollama at {endpoint}. Start the Ollama app and confirm that {model} is installed."
        ) from exc
    text = result.get("message", {}).get("content", "").strip()
    text = re.sub(r"^\[[A-Za-z0-9_-]{8,}(?:::[A-Za-z0-9_-]+)?\]\s*", "", text)
    # Gemma sometimes copies the source label after its citation. Remove that
    # copied metadata so the displayed answer stays readable.
    for item in evidence:
        pages = f"pp. {item['page_start']}–{item['page_end']}" if item.get("page_start") else "page unavailable"
        label = f"[{item['chunk_id']}] {item.get('title') or item.get('document')} — {item.get('section', '')} ({pages})"
        text = text.replace(label, f"[{item['chunk_id']}]")
    text = _correct_known_xg_wording(text)
    text = _trim_source_recommendation(question, text)
    # References like [7, 23] inside a paper are not source citations for this answer.
    text, citation_warning, cited_ids = _normalize_answer_citations(text, evidence)
    valid_ids = {item["chunk_id"] for item in evidence}
    return {
        "answer": text,
        "sources": evidence,
        "cited_sources": [item for item in evidence if item["chunk_id"] in cited_ids & valid_ids],
        "citation_warning": citation_warning,
    }
