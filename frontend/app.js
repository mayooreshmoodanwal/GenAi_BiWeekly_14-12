import * as pdfjsLib from "/static/vendor/pdfjs/pdf.mjs";

pdfjsLib.GlobalWorkerOptions.workerSrc = "/static/vendor/pdfjs/pdf.worker.mjs";

const state = {
  activeView: "chat",
  documents: [],
  activeDocId: null,
  conversations: [],
  activeConvId: null,
  latestPassages: [],
  debugMode: localStorage.getItem("av_debug_mode") === "true",
  pdfDoc: null,
  pdfPage: 1,
  pdfScale: 1.05,
  pdfHighlightTerms: [],
  pendingFile: null,
  showRawText: false,
  allSections: [],
  allFacts: [],
};

// ---------- Safe HTML & Markdown Rendering ----------

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function renderSafeMarkdown(rawText) {
  const escaped = esc(rawText);
  const lines = escaped.split("\n");
  const out = [];
  let inList = false;

  const formatInline = (s) =>
    s
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*]+)\*/g, "<em>$1</em>");

  for (const line of lines) {
    const t = line.trim();
    if (!t) {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
      continue;
    }
    if (t.startsWith("- ") || t.startsWith("• ")) {
      if (!inList) {
        out.push("<ul>");
        inList = true;
      }
      out.push(`<li>${formatInline(t.slice(2))}</li>`);
    } else {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
      out.push(`<p>${formatInline(t)}</p>`);
    }
  }
  if (inList) out.push("</ul>");
  return out.join("");
}

function safeSetHTML(el, html) {
  if ("setHTML" in Element.prototype) {
    try {
      el.setHTML(html, {
        sanitizer: {
          elements: ["p", "ul", "ol", "li", "strong", "em", "code", "pre", "br", "table", "thead", "tbody", "tr", "th", "td"],
          attributes: ["class"],
        },
      });
      return;
    } catch {
      // Fallback below if browser Sanitizer differs on config shape
    }
  }
  el.innerHTML = html;
}

// ---------- API Helpers ----------

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  const isJson = (res.headers.get("content-type") || "").includes("application/json");
  const data = isJson ? await res.json() : await res.text();
  if (!res.ok) {
    const msg =
      typeof data === "object" && data?.detail
        ? typeof data.detail === "object"
          ? `${data.detail.error || "Error"} ${
              data.detail.setup_steps?.length ? " — " + data.detail.setup_steps.join(" | ") : ""
            }`
          : data.detail
        : `HTTP ${res.status}`;
    throw new Error(msg);
  }
  return data;
}

// ---------- Initialization ----------

async function init() {
  bindEvents();
  await refreshAll();
}

async function refreshAll() {
  await Promise.all([loadHealth(), loadDocuments(), loadConversations(), loadEvalSummary()]);
  if (!state.activeConvId) {
    if (state.conversations.length > 0) {
      await openConversation(state.conversations[0].conversation_id);
    } else {
      renderWelcomeState();
    }
  }
}

async function loadHealth() {
  try {
    const h = await api("/api/health");
    const d = h.dashboard;
    const cfg = h.active_config;

    document.getElementById("meta-pages").textContent = `${d.total_pages_processed} pages`;
    document.getElementById("meta-chunks").textContent = `${d.indexed_chunks} chunks`;
    document.getElementById("meta-embed").textContent = `embed: ${cfg.embedding_model}`;
    document.getElementById("meta-llm").textContent = `llm: ${cfg.llm_provider}`;

    renderDashboardMetrics(d);
    populateSettings(cfg, h.providers);
  } catch (err) {
    console.error("Health check failed:", err);
  }
}

async function loadDocuments() {
  const res = await api("/api/documents");
  state.documents = res.documents || [];
  if (state.documents.length > 0 && !state.activeDocId) {
    state.activeDocId = state.documents[0].document_id;
  }

  const activeDoc = state.documents.find((d) => d.document_id === state.activeDocId) || state.documents[0];
  if (activeDoc) {
    document.getElementById("active-doc-name").textContent = activeDoc.document_name;
    document.getElementById("active-doc-status").textContent = activeDoc.status;
    await loadDocumentDetails(activeDoc.document_id);
    await loadPdfViewer(activeDoc.document_id);
  } else {
    document.getElementById("active-doc-name").textContent = "No PDF uploaded";
    document.getElementById("active-doc-status").textContent = "empty";
  }
  renderDocumentsList();
}

async function loadDocumentDetails(docId) {
  const detail = await api(`/api/documents/${docId}`);
  state.allSections = detail.sections || [];
  state.allFacts = detail.facts || [];
  renderSuggestedQuestions(detail.suggested_questions || []);
  renderFactsTable();
  renderSectionsExplorer();
}

// ---------- Navigation & Layout ----------

function switchView(viewName) {
  state.activeView = viewName;
  document.querySelectorAll(".nav-item").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === viewName);
  });
  document.querySelectorAll(".view").forEach((v) => {
    v.classList.toggle("active", v.id === `view-${viewName}`);
  });
  document.getElementById("sidebar").classList.remove("open");
}

function bindEvents() {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  document.getElementById("btn-toggle-sidebar").addEventListener("click", () => {
    const sb = document.getElementById("sidebar");
    const open = sb.classList.toggle("open");
    document.getElementById("btn-toggle-sidebar").setAttribute("aria-expanded", String(open));
  });

  const btnInsp = document.getElementById("btn-toggle-inspector");
  btnInsp.addEventListener("click", () => {
    const shell = document.getElementById("app-shell");
    const collapsed = shell.classList.toggle("inspector-collapsed");
    btnInsp.textContent = collapsed ? "Show Sources & PDF" : "Hide Sources & PDF";
    btnInsp.setAttribute("aria-expanded", String(!collapsed));
  });

  document.querySelectorAll(".tab-btn").forEach((tab) => {
    tab.addEventListener("click", () => switchInspectorTab(tab.dataset.tab));
  });

  document.getElementById("btn-new-chat").addEventListener("click", createNewConversation);
  document.getElementById("chat-form").addEventListener("submit", onSendChat);
  document.getElementById("chat-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      document.getElementById("chat-form").requestSubmit();
    }
  });

  document.getElementById("btn-rename-chat").addEventListener("click", openRenameDialog);
  document.getElementById("btn-export-md").addEventListener("click", exportActiveConversation);
  document.getElementById("btn-clear-chat").addEventListener("click", clearActiveConversation);

  // Upload
  const dz = document.getElementById("dropzone");
  const fileIn = document.getElementById("pdf-file-input");
  dz.addEventListener("click", () => fileIn.click());
  dz.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileIn.click();
    }
  });
  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("dragover");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    if (e.dataTransfer.files?.length) stageUploadFile(e.dataTransfer.files[0]);
  });
  fileIn.addEventListener("change", () => {
    if (fileIn.files?.length) stageUploadFile(fileIn.files[0]);
  });
  document.getElementById("btn-cancel-upload").addEventListener("click", () => {
    state.pendingFile = null;
    fileIn.value = "";
    document.getElementById("upload-preview").classList.add("hidden");
  });
  document.getElementById("btn-confirm-upload").addEventListener("click", executeUpload);
  document.getElementById("btn-refresh-docs").addEventListener("click", refreshAll);

  // Explorer filters
  document.getElementById("explorer-filter").addEventListener("input", renderSectionsExplorer);
  document.getElementById("explorer-show-bp").addEventListener("change", renderSectionsExplorer);

  // Search & Compare
  document.getElementById("search-form").addEventListener("submit", onSearchSubmit);
  document.getElementById("compare-form").addEventListener("submit", onCompareSubmit);

  // Eval
  document.getElementById("btn-run-eval").addEventListener("click", onRunEvaluation);

  // Settings
  document.getElementById("settings-form").addEventListener("submit", onSaveSettings);

  // PDF Controls
  document.getElementById("pdf-prev").addEventListener("click", () => jumpPdfPage(state.pdfPage - 1));
  document.getElementById("pdf-next").addEventListener("click", () => jumpPdfPage(state.pdfPage + 1));
  document.getElementById("pdf-page-input").addEventListener("change", (e) => {
    jumpPdfPage(parseInt(e.target.value, 10) || 1);
  });
  document.getElementById("pdf-zoom-in").addEventListener("click", () => {
    state.pdfScale = Math.min(2.2, +(state.pdfScale + 0.15).toFixed(2));
    renderCurrentPdfPage();
  });
  document.getElementById("pdf-zoom-out").addEventListener("click", () => {
    state.pdfScale = Math.max(0.6, +(state.pdfScale - 0.15).toFixed(2));
    renderCurrentPdfPage();
  });
  document.getElementById("pdf-search-btn").addEventListener("click", searchInPdf);
  document.getElementById("pdf-search-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      searchInPdf();
    }
  });
  document.getElementById("pdf-toggle-text").addEventListener("click", () => {
    state.showRawText = !state.showRawText;
    renderCurrentPdfPage();
  });
}

function switchInspectorTab(tab) {
  document.querySelectorAll(".tab-btn").forEach((t) => {
    const active = t.dataset.tab === tab;
    t.classList.toggle("active", active);
    t.setAttribute("aria-selected", String(active));
  });
  document.getElementById("pane-sources").classList.toggle("active", tab === "sources");
  document.getElementById("pane-pdf").classList.toggle("active", tab === "pdf");
  const shell = document.getElementById("app-shell");
  if (shell.classList.contains("inspector-collapsed")) {
    shell.classList.remove("inspector-collapsed");
    document.getElementById("btn-toggle-inspector").textContent = "Hide Sources & PDF";
  }
  if (tab === "pdf" && state.pdfDoc) {
    requestAnimationFrame(() => renderCurrentPdfPage());
  }
}

// ---------- Conversations & Chat ----------

async function loadConversations() {
  const res = await api("/api/conversations");
  state.conversations = res.conversations || [];
  renderConversationList();
}

function renderConversationList() {
  const el = document.getElementById("conversation-list");
  el.replaceChildren();
  for (const c of state.conversations) {
    const row = document.createElement("div");
    row.className = `conv-item ${c.conversation_id === state.activeConvId ? "active" : ""}`;
    row.setAttribute("role", "listitem");

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "conv-title-btn";
    btn.textContent = c.title;
    btn.addEventListener("click", () => {
      switchView("chat");
      openConversation(c.conversation_id);
    });

    const del = document.createElement("button");
    del.type = "button";
    del.className = "conv-del-btn";
    del.textContent = "✕";
    del.setAttribute("aria-label", `Delete conversation ${c.title}`);
    del.addEventListener("click", async (e) => {
      e.stopPropagation();
      await api(`/api/conversations/${c.conversation_id}`, { method: "DELETE" });
      if (state.activeConvId === c.conversation_id) state.activeConvId = null;
      await loadConversations();
      if (!state.activeConvId) renderWelcomeState();
    });

    row.append(btn, del);
    el.appendChild(row);
  }
}

async function createNewConversation() {
  const res = await api("/api/conversations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title: "New Session", document_id: state.activeDocId }),
  });
  state.activeConvId = res.conversation.conversation_id;
  await loadConversations();
  switchView("chat");
  renderWelcomeState(res.conversation.title);
}

async function openConversation(convId) {
  const res = await api(`/api/conversations/${convId}`);
  const conv = res.conversation;
  state.activeConvId = conv.conversation_id;
  document.getElementById("chat-session-title").textContent = conv.title;
  renderConversationList();

  const container = document.getElementById("chat-messages");
  container.replaceChildren();
  if (!conv.messages.length) {
    renderWelcomeState(conv.title);
    return;
  }

  let lastAssistantPassages = [];
  for (const m of conv.messages) {
    appendMessageNode(m);
    if (m.role === "assistant" && m.retrieved_passages?.length) {
      lastAssistantPassages = m.retrieved_passages;
    }
  }
  if (lastAssistantPassages.length) {
    renderSourcesPanel(lastAssistantPassages);
  }
  container.scrollTop = container.scrollHeight;
}

function renderWelcomeState(title = "AeroVantage X9 Maintenance Assistant") {
  document.getElementById("chat-session-title").textContent = title;
  const container = document.getElementById("chat-messages");
  container.replaceChildren();
  const card = document.createElement("div");
  card.className = "welcome-card";
  card.innerHTML = `
    <h2>Document-Grounded Technical Assistant</h2>
    <p class="muted-text">Ask about AeroVantage X9 diagnostics, LiPo battery cutoffs, wind limits, calibration procedures, or follow up on earlier answers. Every factual claim is verified against retrieved PDF passages and cited by page and section.</p>
  `;
  container.appendChild(card);
}

function renderSuggestedQuestions(items) {
  const strip = document.getElementById("suggested-strip");
  strip.replaceChildren();
  for (const item of items) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "suggested-pill";
    btn.textContent = item.question;
    btn.addEventListener("click", () => {
      document.getElementById("chat-input").value = item.question;
      document.getElementById("chat-form").requestSubmit();
    });
    strip.appendChild(btn);
  }
}

async function onSendChat(e) {
  e.preventDefault();
  const input = document.getElementById("chat-input");
  const question = input.value.trim();
  if (!question) return;
  input.value = "";
  await submitQuestion(question);
}

async function submitQuestion(question) {
  const btn = document.getElementById("btn-send-chat");
  btn.disabled = true;

  const container = document.getElementById("chat-messages");
  if (container.querySelector(".welcome-card")) {
    container.replaceChildren();
  }

  // Render immediate user bubble
  appendMessageNode({
    message_id: "pending_u",
    role: "user",
    content: question,
    created_at: new Date().toISOString(),
  });

  // Render streaming assistant placeholder
  const tempRow = document.createElement("div");
  tempRow.className = "msg-row msg-assistant";
  const bodyEl = document.createElement("div");
  bodyEl.className = "msg-body";
  bodyEl.textContent = "Retrieving verified passages and cross-checking facts...";
  tempRow.appendChild(bodyEl);
  container.appendChild(tempRow);
  container.scrollTop = container.scrollHeight;

  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        conversation_id: state.activeConvId,
        document_id: state.activeDocId,
        include_debug: state.debugMode,
        stream: true,
      }),
    });

    if (!resp.ok) {
      const errText = await resp.text();
      throw new Error(errText || `HTTP ${resp.status}`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let streamedText = "";
    let finalPayload = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() || "";

      for (const blk of blocks) {
        const lines = blk.split(/\r?\n/);
        let evType = "message";
        let evData = "";
        for (const ln of lines) {
          if (ln.startsWith("event:")) evType = ln.slice(6).trim();
          if (ln.startsWith("data:")) evData += ln.slice(5).trim();
        }
        if (!evData) continue;
        const parsed = JSON.parse(evData);
        if (evType === "token") {
          streamedText += parsed.text || "";
          safeSetHTML(bodyEl, renderSafeMarkdown(streamedText));
          container.scrollTop = container.scrollHeight;
        } else if (evType === "done") {
          finalPayload = parsed;
        } else if (evType === "error") {
          throw new Error(
            parsed.setup_steps?.length
              ? `${parsed.error} — ${parsed.setup_steps.join(" | ")}`
              : parsed.error || "Chat error"
          );
        }
      }
    }

    tempRow.remove();
    if (finalPayload) {
      state.activeConvId = finalPayload.conversation_id;
      const msg = finalPayload.message;
      appendMessageNode(msg, question);
      if (msg.retrieved_passages?.length) {
        renderSourcesPanel(msg.retrieved_passages);
      }
      await loadConversations();
      const conv = state.conversations.find((c) => c.conversation_id === state.activeConvId);
      if (conv) document.getElementById("chat-session-title").textContent = conv.title;
    }
  } catch (err) {
    tempRow.classList.add("unanswerable");
    bodyEl.textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
    container.scrollTop = container.scrollHeight;
  }
}

function appendMessageNode(msg, originalQuestion = "") {
  const container = document.getElementById("chat-messages");
  const row = document.createElement("div");

  if (msg.role === "user") {
    row.className = "msg-row msg-user";
    row.textContent = msg.content;
    container.appendChild(row);
    return;
  }

  row.className = `msg-row msg-assistant ${msg.answerable === false ? "unanswerable" : ""}`;

  const header = document.createElement("div");
  header.className = "msg-header";
  const left = document.createElement("span");
  left.textContent = `AeroVantage Assistant · ${msg.provider_used || "grounded"}`;
  const right = document.createElement("span");
  right.className = `badge ${
    msg.confidence === "high" ? "badge-olive" : msg.confidence === "medium" ? "badge-peach" : "badge-rust"
  }`;
  right.textContent = `confidence: ${msg.confidence || "medium"}`;
  header.append(left, right);

  const body = document.createElement("div");
  body.className = "msg-body";
  safeSetHTML(body, renderSafeMarkdown(msg.content));
  row.append(header, body);

  if (msg.citations?.length) {
    const citRow = document.createElement("div");
    citRow.className = "citation-row";
    for (const c of msg.citations) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "citation-chip";
      chip.textContent = `Page ${c.page}${c.section ? ` · Sec ${c.section}` : ""}`;
      chip.addEventListener("click", () => openCitedPageInPdf(c.page, c.excerpt));
      citRow.appendChild(chip);
    }
    row.appendChild(citRow);
  }

  if (msg.limitations?.length) {
    const lim = document.createElement("div");
    lim.className = "tiny-text muted-text";
    lim.textContent = `Note: ${msg.limitations.join(" ")}`;
    row.appendChild(lim);
  }

  const actions = document.createElement("div");
  actions.className = "msg-actions";

  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "btn-ghost btn-xs";
  copyBtn.textContent = "Copy";
  copyBtn.addEventListener("click", () => {
    navigator.clipboard?.writeText(msg.content);
    copyBtn.textContent = "Copied";
    setTimeout(() => (copyBtn.textContent = "Copy"), 1200);
  });
  actions.appendChild(copyBtn);

  if (originalQuestion) {
    const regenBtn = document.createElement("button");
    regenBtn.type = "button";
    regenBtn.className = "btn-ghost btn-xs";
    regenBtn.textContent = "Regenerate";
    regenBtn.addEventListener("click", () => submitQuestion(originalQuestion));
    actions.appendChild(regenBtn);
  }

  for (const [label, text] of [
    ["helpful", "Helpful"],
    ["incorrect", "Incorrect"],
    ["missing_information", "Missing Info"],
    ["incorrect_citation", "Bad Citation"],
  ]) {
    const fb = document.createElement("button");
    fb.type = "button";
    fb.className = "feedback-btn";
    fb.textContent = text;
    fb.addEventListener("click", async () => {
      await api("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message_id: msg.message_id,
          conversation_id: msg.conversation_id || state.activeConvId || "none",
          label,
        }),
      });
      actions.querySelectorAll(".feedback-btn").forEach((b) => b.classList.remove("selected"));
      fb.classList.add("selected");
    });
    actions.appendChild(fb);
  }
  row.appendChild(actions);

  if (state.debugMode && msg.debug_trace) {
    const dbg = document.createElement("details");
    dbg.className = "debug-box";
    const sum = document.createElement("summary");
    sum.textContent = `Developer Debug Trace (${msg.debug_trace.retrieval_latency_ms} ms retrieval, ${msg.debug_trace.generation_latency_ms} ms gen)`;
    const pre = document.createElement("pre");
    pre.textContent = JSON.stringify(msg.debug_trace, null, 2);
    dbg.append(sum, pre);
    row.appendChild(dbg);
  }

  container.appendChild(row);
}

async function openRenameDialog() {
  if (!state.activeConvId) return;
  const current = document.getElementById("chat-session-title").textContent;
  showModal("Rename Conversation", (body, dialog) => {
    const form = document.createElement("form");
    form.className = "stack-form";
    const inp = document.createElement("input");
    inp.className = "input-field";
    inp.value = current;
    inp.required = true;
    const save = document.createElement("button");
    save.type = "submit";
    save.className = "btn-primary";
    save.textContent = "Save Title";
    form.append(inp, save);
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      await api(`/api/conversations/${state.activeConvId}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: inp.value.trim() }),
      });
      document.getElementById("chat-session-title").textContent = inp.value.trim();
      await loadConversations();
      dialog.close();
    });
    body.appendChild(form);
  });
}

function exportActiveConversation() {
  if (!state.activeConvId) return;
  window.open(`/api/conversations/${state.activeConvId}/export?format=markdown`, "_blank");
}

async function clearActiveConversation() {
  if (!state.activeConvId) return;
  await api(`/api/conversations/${state.activeConvId}/clear`, { method: "POST" });
  await openConversation(state.activeConvId);
}

// ---------- Sources & Built-in PDF Viewer ----------

function renderSourcesPanel(passages) {
  state.latestPassages = passages || [];
  const el = document.getElementById("sources-list");
  el.replaceChildren();
  if (!passages.length) {
    el.innerHTML = `<div class="empty-state"><p class="muted-text">No matched passages for this turn.</p></div>`;
    return;
  }

  for (const p of passages) {
    const card = document.createElement("div");
    card.className = "source-card";

    const head = document.createElement("div");
    head.className = "source-card-head";
    const title = document.createElement("strong");
    title.className = "mono small-text";
    title.textContent = `Page ${p.page_number} · ${p.section ? "Sec " + p.section : "Mod " + p.module}`;

    const badge = document.createElement("span");
    badge.className = `badge ${p.is_boilerplate ? "badge-rust" : "badge-olive"}`;
    badge.textContent = p.is_boilerplate ? "boilerplate" : `score ${p.final_score}`;
    head.append(title, badge);

    const sub = document.createElement("div");
    sub.className = "tiny-text muted-text";
    sub.textContent = `${p.section_title || p.module_title || ""}`;

    const excerpt = document.createElement("div");
    excerpt.className = "source-excerpt";
    excerpt.textContent = p.text;

    const foot = document.createElement("div");
    foot.className = "source-card-head";
    const scores = document.createElement("span");
    scores.className = "mono tiny-text muted-text";
    scores.textContent = `dense:${p.dense_score} bm25:${p.bm25_score} rerank:${p.rerank_score}`;

    const jumpBtn = document.createElement("button");
    jumpBtn.type = "button";
    jumpBtn.className = "btn-secondary btn-xs";
    jumpBtn.textContent = `Open Page ${p.page_number}`;
    jumpBtn.addEventListener("click", () => openCitedPageInPdf(p.page_number, p.text));

    foot.append(scores, jumpBtn);
    card.append(head, sub, excerpt, foot);
    el.appendChild(card);
  }
}

async function loadPdfViewer(docId) {
  try {
    const loadingTask = pdfjsLib.getDocument(`/api/documents/${docId}/file`);
    state.pdfDoc = await loadingTask.promise;
    document.getElementById("pdf-page-total").textContent = `/ ${state.pdfDoc.numPages}`;
    document.getElementById("pdf-page-input").max = String(state.pdfDoc.numPages);
    await jumpPdfPage(1);
  } catch (err) {
    console.error("PDF.js load error:", err);
  }
}

async function openCitedPageInPdf(pageNum, highlightExcerpt = "") {
  const terms = String(highlightExcerpt)
    .split(/[^A-Za-z0-9._-]+/)
    .filter((t) => t.length >= 3)
    .slice(0, 8);
  state.pdfHighlightTerms = terms;
  switchInspectorTab("pdf");
  await jumpPdfPage(pageNum);
}

async function jumpPdfPage(pageNum) {
  if (!state.pdfDoc) return;
  const clamped = Math.max(1, Math.min(state.pdfDoc.numPages, pageNum));
  state.pdfPage = clamped;
  document.getElementById("pdf-page-input").value = String(clamped);
  await renderCurrentPdfPage();
}

async function renderCurrentPdfPage() {
  if (!state.pdfDoc || !state.activeDocId) return;
  const page = await state.pdfDoc.getPage(state.pdfPage);
  const stage = document.getElementById("pdf-stage");
  const availWidth = Math.max(280, stage.clientWidth - 28);
  const unscaled = page.getViewport({ scale: 1 });
  const fitScale = (availWidth / unscaled.width) * state.pdfScale;
  const viewport = page.getViewport({ scale: fitScale });

  const canvas = document.getElementById("pdf-canvas");
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.floor(viewport.width * dpr);
  canvas.height = Math.floor(viewport.height * dpr);
  canvas.style.width = `${Math.floor(viewport.width)}px`;
  canvas.style.height = `${Math.floor(viewport.height)}px`;

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  await page.render({ canvasContext: ctx, viewport }).promise;
  document.getElementById("pdf-zoom-label").textContent = `${Math.round(state.pdfScale * 100)}%`;

  // Highlight matching text boxes on PDF canvas
  const hlLayer = document.getElementById("pdf-highlight-layer");
  hlLayer.replaceChildren();
  const textContent = await page.getTextContent();
  if (state.pdfHighlightTerms.length) {
    const termsLow = state.pdfHighlightTerms.map((t) => t.toLowerCase());
    for (const item of textContent.items) {
      const s = (item.str || "").toLowerCase();
      if (!s.trim()) continue;
      if (termsLow.some((term) => s.includes(term))) {
        const tx = pdfjsLib.Util.transform(viewport.transform, item.transform);
        const h = Math.hypot(tx[2], tx[3]) || 10;
        const w = item.width * fitScale;
        const box = document.createElement("div");
        box.className = "pdf-hl-box";
        box.style.left = `${tx[4]}px`;
        box.style.top = `${tx[5] - h}px`;
        box.style.width = `${Math.max(8, w)}px`;
        box.style.height = `${h + 3}px`;
        hlLayer.appendChild(box);
      }
    }
  }

  // Fetch page metadata + raw/cleaned text from backend
  try {
    const pgData = await api(`/api/documents/${state.activeDocId}/pages/${state.pdfPage}`);
    const p = pgData.page;
    document.getElementById("pdf-meta-strip").textContent =
      `Page ${p.page_number} · Ch ${p.chapter ?? "—"} · Mod ${p.module ?? "—"} · ${
        p.section ? "Sec " + p.section : p.reference_clause || "No clause"
      }${p.is_boilerplate ? " · [Boilerplate]" : " · [Technical Spec]"}`;
    const pre = document.getElementById("pdf-text-fallback");
    pre.textContent = p.cleaned_text;
    pre.classList.toggle("hidden", !state.showRawText);
    document.getElementById("pdf-canvas-wrap").classList.toggle("hidden", state.showRawText);
  } catch {
    document.getElementById("pdf-meta-strip").textContent = `Page ${state.pdfPage}`;
  }
}

async function searchInPdf() {
  const q = document.getElementById("pdf-search-input").value.trim();
  if (!q || !state.activeDocId) return;
  const res = await api("/api/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query: q, document_id: state.activeDocId, include_boilerplate: true, top_k: 5 }),
  });
  if (res.passages?.length) {
    state.pdfHighlightTerms = q.split(/\s+/).filter(Boolean);
    await jumpPdfPage(res.passages[0].page_number);
  }
}

// ---------- Document Library & Upload ----------

function renderDashboardMetrics(d) {
  const grid = document.getElementById("dashboard-metrics");
  const items = [
    ["Uploaded Docs", d.uploaded_documents],
    ["Pages Processed", d.total_pages_processed],
    ["Extracted Pages", d.extracted_pages],
    ["Indexed Chunks", d.indexed_chunks],
    ["Unique Sections", d.unique_content_sections],
    ["Boilerplate Pages", d.duplicate_boilerplate_pages],
    ["Technical Facts", d.technical_facts_indexed],
    ["Warnings", d.ingestion_warnings_count],
  ];
  grid.replaceChildren();
  for (const [label, val] of items) {
    const box = document.createElement("div");
    box.className = "metric-box";
    box.innerHTML = `<div class="metric-label">${esc(label)}</div><div class="metric-val">${esc(val)}</div>`;
    grid.appendChild(box);
  }
}

function stageUploadFile(file) {
  state.pendingFile = file;
  document.getElementById("preview-file-name").textContent = file.name;
  document.getElementById("preview-file-info").textContent = `${(file.size / 1024).toFixed(1)} KB · ${file.type || "application/pdf"}`;
  document.getElementById("upload-preview").classList.remove("hidden");
  document.getElementById("upload-status-banner").classList.add("hidden");
}

async function executeUpload() {
  if (!state.pendingFile) return;
  const banner = document.getElementById("upload-status-banner");
  banner.classList.remove("hidden", "error");
  banner.textContent = "Validating, extracting, auditing, and indexing PDF...";

  const fd = new FormData();
  fd.append("file", state.pendingFile);
  fd.append("force_reindex", String(document.getElementById("force-reindex-checkbox").checked));

  try {
    const res = await api("/api/documents/upload", { method: "POST", body: fd });
    banner.textContent = res.message;
    state.pendingFile = null;
    document.getElementById("upload-preview").classList.add("hidden");
    state.activeDocId = res.document.document_id;
    await refreshAll();
  } catch (err) {
    banner.classList.add("error");
    banner.textContent = `Upload failed: ${err.message}`;
  }
}

function renderDocumentsList() {
  const el = document.getElementById("documents-list");
  el.replaceChildren();
  if (!state.documents.length) {
    el.innerHTML = `<p class="muted-text">No documents indexed yet.</p>`;
    return;
  }
  for (const doc of state.documents) {
    const card = document.createElement("div");
    card.className = "doc-card";

    const info = document.createElement("div");
    info.innerHTML = `
      <strong>${esc(doc.document_name)}</strong>
      <div class="mono tiny-text muted-text">
        ${doc.total_pages} pages · ${doc.chunk_count} chunks · ${doc.unique_section_count} unique sections · ${doc.fact_count} facts · SHA ${esc(doc.sha256.slice(0, 10))}
      </div>
    `;

    const acts = document.createElement("div");
    acts.className = "doc-actions";

    const addBtn = (label, cls, fn) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = cls;
      b.textContent = label;
      b.addEventListener("click", fn);
      acts.appendChild(b);
    };

    addBtn("Audit Report", "btn-secondary btn-xs", () => {
      showModal(`Audit Report — ${doc.document_name}`, (body) => {
        const pre = document.createElement("pre");
        pre.className = "pdf-text-fallback";
        pre.textContent = JSON.stringify(doc.audit_report, null, 2);
        body.appendChild(pre);
      });
    });

    addBtn("Summary", "btn-secondary btn-xs", () => {
      showModal(`Document Summary — ${doc.document_name}`, (body) => {
        const pre = document.createElement("pre");
        pre.className = "pdf-text-fallback";
        pre.textContent = JSON.stringify(doc.summary, null, 2);
        body.appendChild(pre);
      });
    });

    addBtn("Chunks", "btn-secondary btn-xs", async () => {
      const res = await api(`/api/documents/${doc.document_id}/chunks`);
      showModal(`Indexed Chunks (${res.chunks.length})`, (body) => {
        const pre = document.createElement("pre");
        pre.className = "pdf-text-fallback";
        pre.textContent = res.chunks
          .slice(0, 40)
          .map((c) => `[${c.chunk_id} | p${c.page_number} | bp=${c.is_boilerplate} | ${c.token_count} tok]\n${c.text}`)
          .join("\n\n---\n\n");
        body.appendChild(pre);
      });
    });

    addBtn("Re-index", "btn-secondary btn-xs", async () => {
      await api(`/api/documents/${doc.document_id}/index`, { method: "POST" });
      await refreshAll();
    });

    addBtn("Delete", "btn-ghost btn-xs", async () => {
      await api(`/api/documents/${doc.document_id}`, { method: "DELETE" });
      if (state.activeDocId === doc.document_id) state.activeDocId = null;
      await refreshAll();
    });

    card.append(info, acts);
    el.appendChild(card);
  }
}

// ---------- Section Explorer ----------

function renderFactsTable() {
  document.getElementById("facts-count-badge").textContent = `${state.allFacts.length} verified facts`;
  const tbody = document.getElementById("facts-table-body");
  tbody.replaceChildren();
  for (const f of state.allFacts) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="mono tiny-text">${esc(f.fact_type)}</td>
      <td>${esc(f.name)}</td>
      <td class="mono"><strong>${esc(f.value)}</strong></td>
      <td class="mono">${esc(f.unit || "—")}</td>
      <td><button type="button" class="citation-chip" data-pg="${f.page}">Page ${f.page}</button></td>
      <td class="mono">${esc(f.section || "—")}</td>
    `;
    tr.querySelector("button").addEventListener("click", () => openCitedPageInPdf(f.page, f.source_text));
    tbody.appendChild(tr);
  }
}

function renderSectionsExplorer() {
  const q = document.getElementById("explorer-filter").value.trim().toLowerCase();
  const showBp = document.getElementById("explorer-show-bp").checked;
  const grid = document.getElementById("sections-grid");
  grid.replaceChildren();

  const filtered = state.allSections.filter((s) => {
    if (!showBp && s.is_boilerplate) return false;
    if (!q) return true;
    return `${s.section || ""} ${s.section_title || ""} ${s.module_title || ""} ${s.reference_clause || ""} ${s.page_number}`
      .toLowerCase()
      .includes(q);
  });

  if (!filtered.length) {
    grid.innerHTML = `<p class="muted-text">No matching sections.</p>`;
    return;
  }

  for (const s of filtered) {
    const card = document.createElement("div");
    card.className = `section-card ${s.is_boilerplate ? "" : "unique-spec"}`;
    card.innerHTML = `
      <div class="source-card-head">
        <span class="mono tiny-text">Page ${s.page_number} · Ch ${s.chapter ?? "—"} · Mod ${s.module ?? "—"}</span>
        <span class="badge ${s.is_boilerplate ? "badge-peach" : "badge-olive"}">${s.is_boilerplate ? "Boilerplate" : "Unique Spec"}</span>
      </div>
      <strong>${esc(s.section ? `Section ${s.section}: ` : "")}${esc(s.section_title || s.module_title || "")}</strong>
      <div class="tiny-text muted-text">${esc(s.text.slice(0, 180))}...</div>
    `;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn-secondary btn-xs";
    btn.textContent = `View Page ${s.page_number}`;
    btn.addEventListener("click", () => openCitedPageInPdf(s.page_number, s.text));
    card.appendChild(btn);
    grid.appendChild(card);
  }
}

// ---------- Search & Compare ----------

async function onSearchSubmit(e) {
  e.preventDefault();
  const query = document.getElementById("search-query").value.trim();
  const pgVal = document.getElementById("search-page").value;
  const secVal = document.getElementById("search-section").value.trim();
  const incBp = document.getElementById("search-include-bp").checked;

  const res = await api("/api/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query,
      document_id: state.activeDocId,
      page_number: pgVal ? parseInt(pgVal, 10) : null,
      section: secVal || null,
      include_boilerplate: incBp,
      top_k: 8,
    }),
  });

  const out = document.getElementById("search-results");
  out.replaceChildren();
  if (!res.passages?.length) {
    out.innerHTML = `<p class="muted-text">No passages matched.</p>`;
    return;
  }
  for (const p of res.passages) {
    const item = document.createElement("div");
    item.className = "source-card";
    item.innerHTML = `
      <div class="source-card-head">
        <strong class="mono small-text">Page ${p.page_number} · ${p.section ? "Sec " + p.section : "Mod " + p.module}</strong>
        <span class="badge badge-olive">score ${p.final_score}</span>
      </div>
      <div class="source-excerpt">${esc(p.text)}</div>
    `;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn-secondary btn-xs";
    btn.textContent = `Open Page ${p.page_number} in PDF`;
    btn.addEventListener("click", () => openCitedPageInPdf(p.page_number, p.text));
    item.appendChild(btn);
    out.appendChild(item);
  }
}

async function onCompareSubmit(e) {
  e.preventDefault();
  const items = document
    .getElementById("compare-items")
    .value.split(",")
    .map((s) => s.trim())
    .filter(Boolean)
    .slice(0, 5);
  if (items.length < 2) return;

  const res = await api("/api/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ items, document_id: state.activeDocId }),
  });

  const grid = document.getElementById("compare-results");
  grid.replaceChildren();
  for (const c of res.comparisons || []) {
    const card = document.createElement("div");
    card.className = "compare-card";
    const h = document.createElement("strong");
    h.textContent = c.item;
    const body = document.createElement("div");
    body.className = "msg-body small-text";
    safeSetHTML(body, renderSafeMarkdown(c.answer));
    const cits = document.createElement("div");
    cits.className = "citation-row";
    for (const cit of c.citations || []) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "citation-chip";
      chip.textContent = `Page ${cit.page}`;
      chip.addEventListener("click", () => openCitedPageInPdf(cit.page, cit.excerpt));
      cits.appendChild(chip);
    }
    card.append(h, body, cits);
    grid.appendChild(card);
  }
}

// ---------- Evaluation Centre ----------

async function loadEvalSummary() {
  try {
    const res = await api("/api/evaluation/summary");
    const runs = res.runs || [];
    renderEvalHistory(runs);
    if (runs.length > 0) {
      renderEvalRun(runs[0]);
    }
  } catch (err) {
    console.error("Failed loading eval summary:", err);
  }
}

async function onRunEvaluation() {
  const btn = document.getElementById("btn-run-eval");
  btn.disabled = true;
  btn.textContent = "Running 28 Cases...";
  try {
    const top_k = parseInt(document.getElementById("eval-topk").value, 10) || 5;
    const use_hybrid = document.getElementById("eval-hybrid").checked;
    const use_reranker = document.getElementById("eval-rerank").checked;
    const label = document.getElementById("eval-label").value.trim() || null;

    const res = await api("/api/evaluation/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        document_id: state.activeDocId,
        top_k,
        use_hybrid,
        use_reranker,
        label,
      }),
    });
    renderEvalRun(res.summary);
    await loadEvalSummary();
  } finally {
    btn.disabled = false;
    btn.textContent = "Run 28-Case Benchmark";
  }
}

function renderEvalRun(summary) {
  const m = summary.metrics || {};
  const k = summary.config?.top_k || 5;
  const grid = document.getElementById("eval-metrics-grid");
  const cards = [
    ["Pass Rate", `${(m.overall_pass_rate * 100).toFixed(1)}%`],
    [`Recall@${k}`, `${(m[`recall_at_${k}`] * 100).toFixed(1)}%`],
    ["MRR", m.mrr?.toFixed(3)],
    ["Context Recall", `${(m.context_recall * 100).toFixed(1)}%`],
    ["Context Precision", `${(m.context_precision * 100).toFixed(1)}%`],
    ["Key-Fact Acc", `${(m.key_fact_accuracy * 100).toFixed(1)}%`],
    ["Faithfulness", `${(m.faithfulness * 100).toFixed(1)}%`],
    ["Citation Acc", `${(m.citation_accuracy * 100).toFixed(1)}%`],
    ["Unanswerable Acc", `${(m.unanswerable_accuracy * 100).toFixed(1)}%`],
    ["Latency p95", `${m.latency_p95_ms} ms`],
  ];
  grid.replaceChildren();
  for (const [lbl, val] of cards) {
    const b = document.createElement("div");
    b.className = "metric-box";
    b.innerHTML = `<div class="metric-label">${esc(lbl)}</div><div class="metric-val">${esc(val ?? "—")}</div>`;
    grid.appendChild(b);
  }

  const catBody = document.getElementById("eval-cat-body");
  catBody.replaceChildren();
  for (const [cat, stats] of Object.entries(summary.category_breakdown || {})) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="mono">${esc(cat)}</td>
      <td class="mono">${stats.count}</td>
      <td class="mono">${(stats.pass_rate * 100).toFixed(0)}%</td>
      <td class="mono">${stats.mrr.toFixed(2)}</td>
      <td class="mono">${(stats.key_fact_accuracy * 100).toFixed(0)}%</td>
      <td class="mono">${(stats.citation_accuracy * 100).toFixed(0)}%</td>
    `;
    catBody.appendChild(tr);
  }

  const casesBody = document.getElementById("eval-cases-body");
  casesBody.replaceChildren();
  for (const r of summary.results || []) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="mono">${esc(r.case_id)}</td>
      <td class="mono tiny-text">${esc(r.category)}</td>
      <td>${esc(r.question)}</td>
      <td class="mono">${r.should_refuse ? "REFUSE" : `p${r.expected_page} (${r.expected_section || "—"})`}</td>
      <td class="mono">${r.cited_pages.length ? r.cited_pages.map((p) => "p" + p).join(",") : "—"}</td>
      <td class="mono">${(r.key_fact_accuracy * 100).toFixed(0)}%</td>
      <td><span class="badge ${r.passed ? "badge-olive" : "badge-rust"}">${r.passed ? "PASS" : "FAIL"}</span></td>
    `;
    casesBody.appendChild(tr);
  }
}

function renderEvalHistory(runs) {
  const body = document.getElementById("eval-history-body");
  body.replaceChildren();
  for (const run of runs) {
    const m = run.metrics || {};
    const k = run.config?.top_k || 5;
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${esc(run.label)}</td>
      <td class="mono">${(m.overall_pass_rate * 100).toFixed(1)}%</td>
      <td class="mono">${((m[`recall_at_${k}`] || 0) * 100).toFixed(1)}%</td>
      <td class="mono">${(m.mrr || 0).toFixed(3)}</td>
      <td class="mono">${((m.key_fact_accuracy || 0) * 100).toFixed(1)}%</td>
      <td class="mono">${((m.unanswerable_accuracy || 0) * 100).toFixed(1)}%</td>
      <td class="mono">${m.latency_p95_ms}</td>
    `;
    tr.style.cursor = "pointer";
    tr.addEventListener("click", () => renderEvalRun(run));
    body.appendChild(tr);
  }
}

// ---------- Settings ----------

function populateSettings(cfg, providers) {
  document.getElementById("cfg-llm-provider").value = cfg.llm_provider;
  document.getElementById("cfg-ollama-model").value = cfg.ollama_model;
  document.getElementById("cfg-gemini-model").value = cfg.gemini_model;
  document.getElementById("cfg-emb-provider").value = cfg.embedding_provider;
  document.getElementById("cfg-reranker").value = cfg.reranker_provider;
  document.getElementById("cfg-chunk-target").value = cfg.chunk_target_tokens;
  document.getElementById("cfg-chunk-overlap").value = cfg.chunk_overlap_tokens;
  document.getElementById("cfg-topk").value = cfg.final_top_k;
  document.getElementById("cfg-debug-mode").checked = state.debugMode;

  const panel = document.getElementById("provider-health-panel");
  panel.replaceChildren();
  const entries = [
    ["Ollama Chat", providers.llm?.ollama],
    ["Google Gemini", providers.llm?.gemini],
    ["Extractive Fallback", providers.llm?.extractive],
    ["Active Embeddings", providers.embedding],
  ];
  for (const [title, info] of entries) {
    if (!info) continue;
    const box = document.createElement("div");
    box.className = "source-card";
    box.innerHTML = `
      <div class="source-card-head">
        <strong>${esc(title)}</strong>
        <span class="badge ${info.available ? "badge-olive" : "badge-peach"}">${info.available ? "Ready" : "Unavailable"}</span>
      </div>
      <div class="small-text">${esc(info.detail || "")}</div>
      ${
        info.setup_steps?.length
          ? `<div class="mono tiny-text muted-text">${esc(info.setup_steps.join(" · "))}</div>`
          : ""
      }
    `;
    panel.appendChild(box);
  }
}

async function onSaveSettings(e) {
  e.preventDefault();
  state.debugMode = document.getElementById("cfg-debug-mode").checked;
  localStorage.setItem("av_debug_mode", String(state.debugMode));

  const status = document.getElementById("settings-status");
  status.classList.remove("hidden", "error");
  status.textContent = "Applying settings...";

  try {
    const res = await api("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        llm_provider: document.getElementById("cfg-llm-provider").value,
        ollama_model: document.getElementById("cfg-ollama-model").value.trim(),
        gemini_model: document.getElementById("cfg-gemini-model").value.trim(),
        embedding_provider: document.getElementById("cfg-emb-provider").value,
        reranker_provider: document.getElementById("cfg-reranker").value,
        chunk_target_tokens: parseInt(document.getElementById("cfg-chunk-target").value, 10),
        chunk_overlap_tokens: parseInt(document.getElementById("cfg-chunk-overlap").value, 10),
        final_top_k: parseInt(document.getElementById("cfg-topk").value, 10),
      }),
    });
    status.textContent = res.reindexed
      ? "Settings saved and corpus re-indexed with new embedding provider."
      : "Settings saved.";
    await loadHealth();
  } catch (err) {
    status.classList.add("error");
    status.textContent = `Error: ${err.message}`;
  }
}

// ---------- Native Modal Helper ----------

function showModal(title, renderFn) {
  const dialog = document.getElementById("modal-dialog");
  document.getElementById("modal-title").textContent = title;
  const body = document.getElementById("modal-body");
  body.replaceChildren();
  renderFn(body, dialog);
  dialog.showModal();
}

init();
