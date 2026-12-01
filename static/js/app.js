(() => {
  "use strict";

  const form = document.getElementById("chat-form");
  const questionInput = document.getElementById("question");
  const sendButton = document.getElementById("send-button");
  const welcomeView = document.getElementById("welcome-view");
  const messages = document.getElementById("messages");
  const typingIndicator = document.getElementById("typing-indicator");
  const conversationEnd = document.getElementById("conversation-end");
  const historyList = document.getElementById("history-list");
  const newChatButton = document.getElementById("new-chat-button");
  const chatAttachmentInput = document.getElementById("chat-attachment");
  const attachButton = document.getElementById("attach-button");
  const attachmentPreview = document.getElementById("chat-attachment-preview");
  const attachmentName = document.getElementById("chat-attachment-name");
  const removeAttachmentButton = document.getElementById("remove-chat-attachment");
  const fileInput = document.getElementById("document-file");
  const fileLabel = document.getElementById("file-label");
  const uploadButton = document.getElementById("upload-button");
  const uploadStatus = document.getElementById("upload-status");
  const menuButton = document.getElementById("menu-button");
  const sidebar = document.getElementById("sidebar");
  const mobileBackdrop = document.getElementById("mobile-backdrop");
  const historyKey = "rabbit-it-recent-questions";
  let busy = false;

  function setBusy(value) {
    busy = value;
    sendButton.disabled = value || !questionInput.value.trim();
    questionInput.disabled = value;
    attachButton.disabled = value;
    typingIndicator.hidden = !value;
    if (value) scrollToBottom();
  }

  function scrollToBottom() {
    requestAnimationFrame(() => conversationEnd.scrollIntoView({ behavior: "smooth", block: "end" }));
  }

  function addUserMessage(text, attachedFilename = "") {
    const row = document.createElement("article");
    row.className = "message user-message";
    const bubble = document.createElement("div");
    bubble.className = "user-bubble";
    bubble.textContent = text;
    if (attachedFilename) {
      const attachment = document.createElement("span");
      attachment.className = "user-attachment";
      attachment.textContent = "Attached: " + attachedFilename;
      bubble.append(document.createElement("br"), attachment);
    }
    row.append(bubble);
    messages.append(row);
  }

  function appendInline(parent, text) {
    const pattern = /(\*\*[^*]+\*\*|`[^`]+`)/g;
    let cursor = 0;
    for (const match of text.matchAll(pattern)) {
      if (match.index > cursor) parent.append(document.createTextNode(text.slice(cursor, match.index)));
      const element = document.createElement(match[0].startsWith("**") ? "strong" : "code");
      element.textContent = match[0].slice(2, -2);
      parent.append(element);
      cursor = match.index + match[0].length;
    }
    if (cursor < text.length) parent.append(document.createTextNode(text.slice(cursor)));
  }

  function renderAnswer(answer) {
    const container = document.createElement("div");
    container.className = "assistant-answer";
    const lines = String(answer || "").replace(/\r\n/g, "\n").split("\n");
    let list = null;
    let listType = "";
    let paragraph = [];

    const flushParagraph = () => {
      if (!paragraph.length) return;
      const p = document.createElement("p");
      appendInline(p, paragraph.join(" "));
      container.append(p);
      paragraph = [];
    };
    const closeList = () => {
      if (list) container.append(list);
      list = null;
      listType = "";
    };

    for (const line of lines) {
      const trimmed = line.trim();
      const heading = trimmed.match(/^(#{1,3})\s+(.+)$/);
      const unordered = trimmed.match(/^[-*]\s+(.+)$/);
      const ordered = trimmed.match(/^\d+[.)]\s+(.+)$/);
      if (heading) {
        flushParagraph();
        closeList();
        const title = document.createElement(heading[1].length === 1 ? "h2" : "h3");
        appendInline(title, heading[2]);
        container.append(title);
      } else if (unordered || ordered) {
        flushParagraph();
        const type = ordered ? "ol" : "ul";
        if (!list || listType !== type) {
          closeList();
          listType = type;
          list = document.createElement(type);
        }
        const item = document.createElement("li");
        appendInline(item, (unordered || ordered)[1]);
        list.append(item);
      } else if (!trimmed) {
        flushParagraph();
        closeList();
      } else {
        closeList();
        paragraph.push(trimmed);
      }
    }
    flushParagraph();
    closeList();
    return container;
  }

  function sourceName(source) {
    if (source === "attachment") return "Attached document";
    if (source === "private_kb") return "Company knowledge";
    if (source === "web_search" || source === "web") return "Web search";
    if (source === "insufficient_evidence") return "Evidence unavailable";
    return "Direct response";
  }

  function addAssistantMessage(data) {
    const row = document.createElement("article");
    row.className = "message";
    const mark = document.createElement("span");
    mark.className = "assistant-mark";
    mark.setAttribute("aria-label", "Rabbit");
    mark.textContent = "✳";
    const content = document.createElement("div");
    content.className = "message-content";
    content.append(renderAnswer(data.answer));

    const meta = document.createElement("div");
    meta.className = "answer-meta";
    const badge = document.createElement("span");
    const source = String(data.source_used || "direct");
    badge.className = "source-badge" + (source === "web_search" || source === "web" ? " web" : source === "direct" ? " direct" : "");
    badge.textContent = sourceName(source);
    meta.append(badge);
    content.append(meta);

    if (Array.isArray(data.citations) && data.citations.length) {
      const citations = document.createElement("div");
      citations.className = "citations";
      for (const citation of data.citations) {
        const title = String(citation.title || citation.url || "Source");
        let linkUrl = "";
        try {
          const parsed = new URL(citation.url || "");
          if (parsed.protocol === "https:" || parsed.protocol === "http:") linkUrl = parsed.href;
        } catch (_) {
          linkUrl = "";
        }
        if (linkUrl) {
          const link = document.createElement("a");
          link.className = "citation-link";
          link.href = linkUrl;
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          link.title = title;
          const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
          icon.setAttribute("viewBox", "0 0 24 24");
          icon.setAttribute("aria-hidden", "true");
          const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
          path.setAttribute("d", "M14 4h6v6m-11 5L20 4M18 13v6a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h6");
          icon.append(path);
          link.append(icon, document.createTextNode(title));
          citations.append(link);
        } else {
          const label = document.createElement("span");
          label.className = "citation-label";
          label.title = title;
          label.textContent = title.split(/[\\/]/).pop();
          citations.append(label);
        }
      }
      content.append(citations);
    }

    if (Array.isArray(data.trace) && data.trace.length) {
      const details = document.createElement("details");
      details.className = "trace-details";
      const summary = document.createElement("summary");
      summary.textContent = "View how this answer was found";
      const list = document.createElement("ol");
      list.className = "trace-list";
      for (const item of data.trace) {
        const li = document.createElement("li");
        li.textContent = String(item);
        list.append(li);
      }
      details.append(summary, list);
      content.append(details);
    }
    row.append(mark, content);
    messages.append(row);
  }

  function readHistory() {
    try {
      const value = JSON.parse(localStorage.getItem(historyKey) || "[]");
      return Array.isArray(value) ? value.filter(item => typeof item === "string") : [];
    } catch (_) {
      return [];
    }
  }

  function saveHistory(question) {
    const history = [question, ...readHistory().filter(item => item !== question)].slice(0, 8);
    try {
      localStorage.setItem(historyKey, JSON.stringify(history));
    } catch (_) {
      // Recent prompts are a convenience; the conversation works without storage.
    }
    renderHistory();
  }

  function renderHistory() {
    historyList.replaceChildren();
    const history = readHistory();
    if (!history.length) {
      const empty = document.createElement("p");
      empty.className = "empty-history";
      empty.textContent = "Your conversations will appear here.";
      historyList.append(empty);
      return;
    }
    for (const question of history) {
      const button = document.createElement("button");
      button.className = "history-item";
      button.type = "button";
      button.textContent = question;
      button.title = question;
      button.addEventListener("click", () => {
        questionInput.value = question;
        updateComposer();
        questionInput.focus();
        closeSidebar();
      });
      historyList.append(button);
    }
  }

  function updateComposer() {
    sendButton.disabled = busy || !questionInput.value.trim();
    questionInput.style.height = "auto";
    questionInput.style.height = Math.min(questionInput.scrollHeight, 150) + "px";
  }

  async function submitQuestion(question) {
    const prompt = question.trim();
    if (!prompt || busy) return;
    const attachment = chatAttachmentInput.files && chatAttachmentInput.files[0];
    welcomeView.hidden = true;
    addUserMessage(prompt, attachment ? attachment.name : "");
    questionInput.value = "";
    updateComposer();
    saveHistory(prompt);
    setBusy(true);

    try {
      let response;
      if (attachment) {
        const body = new FormData();
        body.append("question", prompt);
        body.append("file", attachment);
        response = await fetch("/api/chat/attachment", { method: "POST", body });
      } else {
        response = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question: prompt })
        });
      }
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        const detail = typeof data.detail === "string" ? data.detail : "The assistant could not process your request.";
        throw new Error(detail);
      }
      addAssistantMessage(data);
    } catch (error) {
      addAssistantMessage({
        answer: "I couldn’t reach the support assistant just now. Please try again in a moment.\n\n" + error.message,
        source_used: "insufficient_evidence"
      });
    } finally {
      chatAttachmentInput.value = "";
      attachmentPreview.hidden = true;
      attachmentName.textContent = "";
      setBusy(false);
      scrollToBottom();
      questionInput.focus();
    }
  }

  async function checkHealth() {
    const indicator = document.getElementById("health-indicator");
    const label = document.getElementById("health-label");
    try {
      const response = await fetch("/api/health");
      if (!response.ok) throw new Error("Health check failed");
      indicator.classList.add("online");
      label.textContent = "Assistant ready";
    } catch (_) {
      indicator.classList.add("offline");
      label.textContent = "Assistant unavailable";
    }
  }

  function setUploadMessage(message, type) {
    uploadStatus.textContent = message;
    uploadStatus.className = "upload-status" + (type ? " " + type : "");
  }

  async function uploadDocument() {
    const file = fileInput.files && fileInput.files[0];
    if (!file || uploadButton.disabled) return;
    const key = document.getElementById("admin-key").value;
    const body = new FormData();
    body.append("file", file);
    uploadButton.disabled = true;
    uploadButton.textContent = "Uploading…";
    setUploadMessage("", "");
    try {
      const response = await fetch("/api/ingest", {
        method: "POST",
        headers: { "X-Admin-Key": key },
        body
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        const detail = typeof data.detail === "string" ? data.detail : "The document could not be indexed.";
        throw new Error(detail);
      }
      setUploadMessage(data.message + " · " + data.chunks + " chunks", "success");
      fileInput.value = "";
      fileLabel.textContent = "Choose PDF, DOCX, TXT or MD";
    } catch (error) {
      setUploadMessage(error.message, "error");
    } finally {
      uploadButton.textContent = "Upload document";
      uploadButton.disabled = !fileInput.files || !fileInput.files.length;
    }
  }

  function openSidebar() {
    sidebar.classList.add("open");
    mobileBackdrop.classList.add("visible");
    menuButton.setAttribute("aria-expanded", "true");
  }
  function closeSidebar() {
    sidebar.classList.remove("open");
    mobileBackdrop.classList.remove("visible");
    menuButton.setAttribute("aria-expanded", "false");
  }

  form.addEventListener("submit", event => {
    event.preventDefault();
    submitQuestion(questionInput.value);
  });
  attachButton.addEventListener("click", () => chatAttachmentInput.click());
  chatAttachmentInput.addEventListener("change", () => {
    const file = chatAttachmentInput.files && chatAttachmentInput.files[0];
    attachmentName.textContent = file ? file.name : "";
    attachmentPreview.hidden = !file;
  });
  removeAttachmentButton.addEventListener("click", () => {
    chatAttachmentInput.value = "";
    attachmentName.textContent = "";
    attachmentPreview.hidden = true;
  });
  questionInput.addEventListener("input", updateComposer);
  questionInput.addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      form.requestSubmit();
    }
  });
  document.querySelectorAll("[data-prompt]").forEach(button => {
    button.addEventListener("click", () => submitQuestion(button.dataset.prompt || ""));
  });
  newChatButton.addEventListener("click", () => {
    messages.replaceChildren();
    welcomeView.hidden = false;
    questionInput.value = "";
    chatAttachmentInput.value = "";
    attachmentName.textContent = "";
    attachmentPreview.hidden = true;
    updateComposer();
    closeSidebar();
    questionInput.focus();
  });
  document.getElementById("clear-history").addEventListener("click", () => {
    try {
      localStorage.removeItem(historyKey);
    } catch (_) {
      // The list will still clear for this page load.
    }
    renderHistory();
  });
  fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0];
    fileLabel.textContent = file ? file.name : "Choose PDF, DOCX, TXT or MD";
    uploadButton.disabled = !file;
    setUploadMessage("", "");
  });
  uploadButton.addEventListener("click", uploadDocument);
  menuButton.addEventListener("click", () => sidebar.classList.contains("open") ? closeSidebar() : openSidebar());
  mobileBackdrop.addEventListener("click", closeSidebar);
  document.addEventListener("keydown", event => {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
      event.preventDefault();
      newChatButton.click();
    }
    if (event.key === "Escape") closeSidebar();
  });

  renderHistory();
  checkHealth();
  updateComposer();
})();