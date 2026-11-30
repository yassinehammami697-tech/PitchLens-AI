const conversation = document.querySelector("#conversation");
const form = document.querySelector("#chat-form");
const input = document.querySelector("#question-input");
const sendButton = document.querySelector(".send-button");
const emptyState = document.querySelector("#empty-state");
const recentQuestions = document.querySelector("#recent-questions");
const sourceMaps = new WeakMap();
const libraryGrid = document.querySelector("#library-grid");
const librarySearch = document.querySelector("#library-search");
const libraryResultsLabel = document.querySelector("#library-results-label");
const loadMoreButton = document.querySelector("#load-more");
let recent = [];
let libraryOffset = 0;
let libraryTotal = 0;
let libraryQuery = "";
const libraryPageSize = 24;
let libraryTimer;

function addRecentQuestion(question) {
  recent = [question, ...recent.filter((item) => item !== question)].slice(0, 4);
  recentQuestions.replaceChildren();
  for (const item of recent) {
    const button = document.createElement("button");
    button.className = "recent-item";
    button.type = "button";
    button.textContent = item;
    button.title = item;
    button.addEventListener("click", () => {
      input.value = item;
      input.focus();
      resizeInput();
    });
    recentQuestions.append(button);
  }
}

function appendUserMessage(question) {
  const article = document.createElement("article");
  article.className = "message user";
  const header = document.createElement("div");
  header.className = "message-head";
  header.textContent = "You";
  const body = document.createElement("div");
  body.className = "answer-body";
  body.textContent = question;
  article.append(header, body);
  conversation.append(article);
}

function renderAnswerText(container, text, sourceMap, sourceDetails) {
  const citationPattern = /\[([A-Za-z0-9_-]{8,}(?:::[A-Za-z0-9_-]+)?)\]/g;
  let cursor = 0;
  let match;
  while ((match = citationPattern.exec(text)) !== null) {
    container.append(document.createTextNode(text.slice(cursor, match.index)));
    const source = sourceMap.get(match[1]);
    if (source) {
      const sourceId = match[1];
      const button = document.createElement("button");
      button.type = "button";
      button.className = "citation";
      button.textContent = `[${source.number}]`;
      button.title = `${source.title} · ${source.pageLabel}`;
      button.addEventListener("click", () => {
        sourceDetails.hidden = false;
        sourceDetails.querySelectorAll(".citation").forEach((item) => item.classList.remove("selected"));
        button.classList.add("selected");
        const card = sourceDetails.querySelector(`[data-source-id="${CSS.escape(sourceId)}"]`);
        card?.scrollIntoView({ behavior: "smooth", block: "nearest" });
      });
      container.append(button);
    } else {
      container.append(document.createTextNode(match[0]));
    }
    cursor = citationPattern.lastIndex;
  }
  container.append(document.createTextNode(text.slice(cursor)));
}

function createAssistantMessage(result) {
  const article = document.createElement("article");
  article.className = "message assistant";
  const header = document.createElement("div");
  header.className = "message-head";
  const mark = document.createElement("span");
  mark.className = "assistant-mark";
  mark.textContent = "✦";
  const name = document.createElement("span");
  name.textContent = "PitchLens AI";
  const label = document.createElement("span");
  label.className = "message-label";
  label.textContent = "Answer from your library";
  label.style.marginLeft = "auto";
  label.style.color = "var(--muted)";
  label.style.fontSize = "10px";
  header.append(mark, name, label);

  const body = document.createElement("div");
  body.className = "answer-body";
  const sourceMap = new Map();
  const sources = result.sources || [];
  sources.forEach((source, index) => {
    const pageLabel = source.page_start
      ? source.page_start === source.page_end ? `p. ${source.page_start}` : `pp. ${source.page_start}–${source.page_end}`
      : "page unavailable";
    sourceMap.set(source.chunk_id, {
      number: index + 1,
      title: source.title || source.document || "Football research paper",
      pageLabel,
    });
  });
  const sourceDetails = document.createElement("div");
  sourceDetails.className = "source-details";
  sourceDetails.hidden = true;
  sourceMaps.set(article, sourceMap);

  if (sources.length) {
    sources.forEach((source, index) => {
      const card = document.createElement("section");
      card.className = "source-card";
      card.dataset.sourceId = source.chunk_id;
      const title = document.createElement("strong");
      title.textContent = `[${index + 1}] ${source.title || source.document || "Football research paper"}`;
      const meta = document.createElement("div");
      meta.className = "source-meta";
      const pageLabel = source.page_start
        ? source.page_start === source.page_end ? `p. ${source.page_start}` : `pp. ${source.page_start}–${source.page_end}`
        : "page unavailable";
      const sectionLabel = source.section && source.section.toLowerCase() !== "unspecified" ? source.section : "";
      meta.textContent = [sectionLabel, pageLabel].filter(Boolean).join(" · ");
      const passageButton = document.createElement("button");
      passageButton.className = "passage-toggle";
      passageButton.type = "button";
      passageButton.textContent = "Read supporting passage";
      const passage = document.createElement("div");
      passage.className = "passage-text";
      passage.hidden = true;
      passage.textContent = source.text || "No passage text is available.";
      passageButton.addEventListener("click", () => {
        passage.hidden = !passage.hidden;
        passageButton.textContent = passage.hidden ? "Read supporting passage" : "Hide supporting passage";
      });
      const paperLink = document.createElement("a");
      paperLink.className = "paper-open-link";
      paperLink.href = source.pdf_url || "#";
      paperLink.target = "_blank";
      paperLink.rel = "noopener";
      paperLink.textContent = "Open full paper ↗";
      card.append(title, meta, paperLink, passageButton, passage);
      sourceDetails.append(card);
    });
  }

  const answerText = String(result.answer || "I could not prepare an answer.");
  renderAnswerText(body, answerText, sourceMap, sourceDetails);

  if (result.citation_warning) {
    const warning = document.createElement("div");
    warning.className = "answer-warning";
    warning.textContent = "Gemma did not provide a clear source label. Check the linked paper before relying on this answer.";
    article.append(header, body, warning);
  } else if (result.needs_clarification) {
    const note = document.createElement("div");
    note.className = "answer-warning";
    note.textContent = "Add the paper name or a more specific topic so I can choose the right source.";
    article.append(header, body, note);
  } else {
    article.append(header, body);
  }

  if (sources.length) {
    const sourceButton = document.createElement("button");
    sourceButton.type = "button";
    sourceButton.className = "passage-toggle";
    sourceButton.textContent = `View sources (${sources.length})`;
    sourceButton.addEventListener("click", () => {
      sourceDetails.hidden = !sourceDetails.hidden;
      sourceButton.textContent = sourceDetails.hidden ? `View sources (${sources.length})` : "Hide sources";
    });
    article.append(sourceButton, sourceDetails);
  }
  return article;
}

function appendLoadingMessage() {
  const article = document.createElement("article");
  article.className = "message assistant loading-message";
  const header = document.createElement("div");
  header.className = "message-head";
  const mark = document.createElement("span");
  mark.className = "assistant-mark";
  mark.textContent = "✦";
  const name = document.createElement("span");
  name.textContent = "PitchLens AI";
  header.append(mark, name);
  const status = document.createElement("div");
  status.className = "answer-body";
  status.textContent = "Searching your papers and preparing an answer…";
  const dots = document.createElement("span");
  dots.className = "loading-dots";
  dots.setAttribute("aria-hidden", "true");
  dots.innerHTML = "<span></span><span></span><span></span>";
  article.append(header, status, dots);
  conversation.append(article);
  return article;
}

function resizeInput() {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 140)}px`;
}

async function loadStatus() {
  const badge = document.querySelector("#model-status");
  const dot = document.querySelector("#model-dot");
  try {
    const response = await fetch("/api/status");
    const status = await response.json();
    badge.textContent = status.ollama_model_installed ? `Local model · ${status.answer_model}` : "Local model not ready";
    if (!status.ollama_model_installed) document.querySelector(".model-pill").classList.add("offline");
  } catch {
    badge.textContent = "Local server not ready";
    document.querySelector(".model-pill").classList.add("offline");
    dot.style.background = "#f2bd65";
  }
}

async function loadLibrary() {
  const list = document.querySelector("#paper-list");
  try {
    const response = await fetch("/api/library?limit=5");
    if (!response.ok) throw new Error("Could not read the library.");
    const library = await response.json();
    document.querySelector("#library-count").textContent = `${library.total} indexed research papers`;
    document.querySelector("#library-total").textContent = String(library.total);
    document.querySelector("#catalog-count").textContent = String(library.total);
    document.querySelector("#top-library-link span").textContent = String(library.total);
    list.replaceChildren();
    for (const paper of library.papers) {
      const item = document.createElement("a");
      item.className = "paper-item";
      item.href = paper.pdf_url;
      item.target = "_blank";
      item.rel = "noopener";
      item.title = `Open ${paper.title}`;
      const icon = document.createElement("span");
      icon.className = "paper-icon";
      icon.textContent = "PAPER";
      const details = document.createElement("div");
      details.style.minWidth = "0";
      const title = document.createElement("div");
      title.className = "paper-title";
      title.textContent = paper.title;
      title.title = paper.title;
      const detail = document.createElement("div");
      detail.className = "paper-detail";
      detail.textContent = `${paper.chunk_count} indexed passages`;
      details.append(title, detail);
      item.append(icon, details);
      list.append(item);
    }
  } catch {
    document.querySelector("#library-count").textContent = "Local paper index";
    list.replaceChildren();
    const message = document.createElement("div");
    message.className = "library-error";
    message.textContent = "The local paper list could not be loaded.";
    list.append(message);
  }
}

async function loadLibraryPage(reset = false) {
  if (!libraryGrid) return;
  if (reset) {
    libraryOffset = 0;
    libraryGrid.replaceChildren();
    libraryResultsLabel.textContent = "Searching the collection…";
  }
  loadMoreButton.disabled = true;
  try {
    const params = new URLSearchParams({ q: libraryQuery, limit: String(libraryPageSize), offset: String(libraryOffset) });
    const response = await fetch(`/api/library?${params}`);
    if (!response.ok) throw new Error("The paper library could not be loaded.");
    const result = await response.json();
    libraryTotal = result.total;
    document.querySelector("#catalog-count").textContent = String(result.total);
    libraryResultsLabel.textContent = result.total === 1 ? "1 paper" : `${result.total} papers`;
    for (const paper of result.papers) {
      const card = document.createElement("article");
      card.className = "library-paper-card";
      const top = document.createElement("div");
      top.className = "library-card-top";
      const icon = document.createElement("span");
      icon.className = "library-paper-icon";
      icon.textContent = "P";
      const count = document.createElement("span");
      count.className = "passage-count";
      count.textContent = `${paper.chunk_count} passages`;
      top.append(icon, count);
      const title = document.createElement("h3");
      title.textContent = paper.title;
      const footer = document.createElement("div");
      footer.className = "library-card-footer";
      const ask = document.createElement("a");
      ask.href = `#assistant`;
      ask.className = "ask-paper-link";
      ask.textContent = "Ask about this paper";
      ask.addEventListener("click", () => {
        input.value = `Summarize the main findings of: ${paper.title}`;
        resizeInput();
      });
      const open = document.createElement("a");
      open.href = paper.pdf_url;
      open.target = "_blank";
      open.rel = "noopener";
      open.className = "open-paper-icon";
      open.setAttribute("aria-label", `Open PDF: ${paper.title}`);
      open.textContent = "↗";
      footer.append(ask, open);
      card.append(top, title, footer);
      libraryGrid.append(card);
    }
    libraryOffset += result.papers.length;
    loadMoreButton.hidden = libraryOffset >= libraryTotal;
    if (!result.total && !libraryQuery) libraryResultsLabel.textContent = "No indexed papers were found.";
    if (!result.total && libraryQuery) libraryResultsLabel.textContent = `No papers match “${libraryQuery}”.`;
  } catch (error) {
    libraryResultsLabel.textContent = error.message || "The local library could not be reached.";
  } finally {
    loadMoreButton.disabled = false;
  }
}

function updatePageFromHash() {
  const libraryOpen = location.hash === "#library";
  document.querySelector("#assistant-view").hidden = libraryOpen;
  document.querySelector("#library-view").hidden = !libraryOpen;
  document.querySelector("#assistant-link").classList.toggle("active", !libraryOpen);
  document.querySelector("#library-link").classList.toggle("active", libraryOpen);
  document.querySelector("#top-assistant-link").classList.toggle("active", !libraryOpen);
  document.querySelector("#top-library-link").classList.toggle("active", libraryOpen);
  document.querySelector(".breadcrumb").innerHTML = libraryOpen
    ? 'Football knowledge <span>/</span> Paper library'
    : 'Football knowledge <span>/</span> AI assistant';
  if (libraryOpen && !libraryGrid.children.length) loadLibraryPage(true);
  window.scrollTo({ top: 0, behavior: "smooth" });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = input.value.trim();
  if (!question || sendButton.disabled) return;
  emptyState?.remove();
  addRecentQuestion(question);
  appendUserMessage(question);
  const loading = appendLoadingMessage();
  sendButton.disabled = true;
  input.disabled = true;
  input.value = "";
  resizeInput();
  conversation.scrollTop = conversation.scrollHeight;

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "The local RAG service could not answer.");
    loading.replaceWith(createAssistantMessage(data));
  } catch (error) {
    const failure = document.createElement("div");
    failure.className = "answer-warning";
    failure.textContent = error.message || "Could not contact the local RAG backend.";
    loading.replaceChildren(failure);
  } finally {
    sendButton.disabled = false;
    input.disabled = false;
    input.focus();
    conversation.scrollTop = conversation.scrollHeight;
  }
});

input.addEventListener("input", resizeInput);
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});
document.querySelectorAll(".suggestion-chip, .topic-chip").forEach((button) => {
  button.addEventListener("click", () => {
    input.value = button.textContent.trim();
    input.focus();
    resizeInput();
  });
});

librarySearch.addEventListener("input", () => {
  libraryQuery = librarySearch.value.trim();
  clearTimeout(libraryTimer);
  libraryTimer = setTimeout(() => loadLibraryPage(true), 180);
});
loadMoreButton.addEventListener("click", () => loadLibraryPage(false));
window.addEventListener("hashchange", updatePageFromHash);

loadStatus();
loadLibrary();
updatePageFromHash();
