"""Small Streamlit interface for the football research copilot."""

import os
import re
from pathlib import Path

import streamlit as st

from rag.generate import answer

ROOT = Path(__file__).resolve().parents[1]
DB = Path(os.environ.get("RAG_SQLITE_DB", ROOT / "data" / "index" / "chunks_bge_small_split_v2.db"))
CHROMA = Path(os.environ.get("RAG_CHROMA_PATH", ROOT / "data" / "chroma_db_bge_small_split_v2"))
COLLECTION = os.environ.get("RAG_CHROMA_COLLECTION", "football_papers_bge_small_split_v2")
ANSWER_MODEL = os.environ.get("RAG_ANSWER_MODEL", "gemma3:4b")

st.set_page_config(page_title="Football Research Copilot", page_icon="⚽", layout="wide")
st.title("⚽ Football Research Copilot")
st.caption("Ask questions about football research papers. Answers include traceable paper and page evidence.")

if not DB.exists():
    st.error("Split paper index not found. Follow the split-index build steps in rag/README.md.")
    st.stop()

@st.cache_resource
def get_retriever():
    # Search libraries load torch and the embedding model stack. Keep the
    # chat page light until the first question is submitted.
    from rag.retrieval import HybridRetriever

    return HybridRetriever(DB, CHROMA, collection_name=COLLECTION)

def render_answer(result: dict) -> None:
    source_items = result.get("sources", [])
    source_numbers = {item["chunk_id"]: index for index, item in enumerate(source_items, start=1)}

    def short_citation(match: re.Match[str]) -> str:
        number = source_numbers.get(match.group(1))
        return f"[{number}]" if number else match.group(0)

    display_answer = re.sub(
        r"\[([A-Za-z0-9_-]{8,}(?:::[A-Za-z0-9_-]+)?)\]",
        short_citation,
        result.get("answer", "I could not prepare an answer."),
    )
    st.markdown(display_answer)
    if result.get("needs_clarification"):
        st.info("Add the paper name or a more specific topic so I can choose the right source.")
    elif result.get("citation_warning"):
        st.warning("Gemma did not give a clear source label, so the app linked the first passage. Please check the Sources below.")

    if source_items:
        with st.expander(f"Sources ({len(source_items)})", expanded=False):
            for index, source in enumerate(source_items, start=1):
                pages = f"pp. {source['page_start']}–{source['page_end']}" if source.get("page_start") else "pages unavailable"
                title = source.get("title") or source.get("document", "Paper")
                section = f" · {source['section']}" if source.get("section") else ""
                st.markdown(f"**[{index}] {title}**{section} · {pages}")

        with st.expander("Show paper passages", expanded=False):
            st.caption("These paper excerpts support the answer. They are source evidence, not the chatbot’s answer.")
            for source in source_items:
                pages = f"pp. {source['page_start']}–{source['page_end']}" if source.get("page_start") else "pages unavailable"
                st.markdown(f"**{source.get('title') or source.get('document', 'Paper')}** · {pages}")
                if int(source.get("part_count") or 1) > 1:
                    st.caption(f"Part {source['part_index']} of {source['part_count']} from one longer passage.")
                if source.get("section"):
                    st.caption(source["section"])
                if source.get("table_needs_review"):
                    st.warning("This passage overlaps a table flagged for review during parsing.")
                st.write(source.get("text", "")[:1800] + ("…" if len(source.get("text", "")) > 1800 else ""))
                st.divider()


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

def clear_chat() -> None:
    st.session_state.chat_history = []


st.sidebar.button("Clear chat", on_click=clear_chat)

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.write(message["content"])
        else:
            render_answer(message["result"])

question = st.chat_input("Ask about methods, findings, datasets, or limitations…")
if question:
    st.session_state.chat_history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching papers and drafting a cited answer…"):
            try:
                result = answer(question, get_retriever(), model=ANSWER_MODEL)
                st.session_state.chat_history.append({"role": "assistant", "result": result})
                render_answer(result)
            except Exception as exc:
                st.error(str(exc))

st.sidebar.header("Try asking")
st.sidebar.markdown("- How is tracking data used to model playing style?\n- What methods are used for football event prediction?\n- What limitations do computer vision studies report?\n- Compare approaches to injury risk assessment.")
st.sidebar.caption(f"Local answer model: {ANSWER_MODEL}")
st.sidebar.caption("Answers use the indexed papers. Open Sources for paper names and pages, or Show paper passages to read the excerpts.")
