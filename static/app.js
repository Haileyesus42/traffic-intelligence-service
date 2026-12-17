"use strict";

const MAX_BYTES = 10 * 1024 * 1024;
const ACCEPTED_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);

const imageInput = document.getElementById("image-input");
const dropzone = document.getElementById("dropzone");
const previewWrap = document.getElementById("preview-wrap");
const preview = document.getElementById("preview");
const previewMeta = document.getElementById("preview-meta");
const questionInput = document.getElementById("question");
const contextInput = document.getElementById("context");
const analyzeButton = document.getElementById("analyze-btn");
const analyzeLabel = document.getElementById("analyze-label");
const spinner = document.getElementById("spinner");
const clearButton = document.getElementById("clear-btn");
const resultCard = document.getElementById("result-card");
const answerEl = document.getElementById("answer");
const metaEl = document.getElementById("meta");
const errorEl = document.getElementById("error");

let previewUrl = null;
let analyzing = false;

function humanBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function setError(message) {
  if (!message) {
    errorEl.textContent = "";
    errorEl.classList.add("hidden");
    return;
  }
  errorEl.textContent = message;
  errorEl.classList.remove("hidden");
}

function updateButton() {
  const hasFile = imageInput.files && imageInput.files.length > 0;
  const hasQuestion = questionInput.value.trim().length > 0;
  analyzeButton.disabled = analyzing || !hasFile || !hasQuestion;
}

function setAnalyzing(value) {
  analyzing = value;
  spinner.classList.toggle("hidden", !value);
  analyzeLabel.textContent = value ? "Analyzing…" : "Analyze image";
  updateButton();
}

function clearPreview() {
  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
    previewUrl = null;
  }
  preview.removeAttribute("src");
  previewWrap.classList.add("hidden");
  previewMeta.textContent = "";
}

function handleFile(file) {
  setError("");
  resultCard.classList.add("hidden");

  if (!file) {
    clearPreview();
    updateButton();
    return;
  }

  if (file.type && !ACCEPTED_TYPES.has(file.type)) {
    setError("Please choose a JPEG, PNG or WebP image.");
    imageInput.value = "";
    clearPreview();
    updateButton();
    return;
  }

  if (file.size > MAX_BYTES) {
    setError("That image is larger than the 10 MB upload limit.");
    imageInput.value = "";
    clearPreview();
    updateButton();
    return;
  }

  clearPreview();
  previewUrl = URL.createObjectURL(file);
  preview.src = previewUrl;
  previewMeta.textContent = `${file.name} · ${humanBytes(file.size)}`;
  previewWrap.classList.remove("hidden");
  updateButton();
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function renderInline(value) {
  let text = escapeHtml(value);
  text = text.replace(/`([^`]+)`/g, "<code>$1</code>");
  text = text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  text = text.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");
  return text;
}

function renderAnswer(raw) {
  const lines = String(raw || "")
    .replace(/\r\n?/g, "\n")
    .split("\n");
  const out = [];
  let listType = null;
  let paragraph = [];

  const flushParagraph = () => {
    if (!paragraph.length) return;
    out.push(`<p>${paragraph.map(renderInline).join("<br>")}</p>`);
    paragraph = [];
  };
  const closeList = () => {
    if (!listType) return;
    out.push(`</${listType}>`);
    listType = null;
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      flushParagraph();
      closeList();
      continue;
    }
    const unordered = line.match(/^[-*•]\s+(.*)$/);
    const ordered = line.match(/^\d+[.)]\s+(.*)$/);
    if (unordered || ordered) {
      flushParagraph();
      const type = unordered ? "ul" : "ol";
      if (listType !== type) {
        closeList();
        out.push(`<${type}>`);
        listType = type;
      }
      out.push(`<li>${renderInline((unordered || ordered)[1])}</li>`);
      continue;
    }
    closeList();
    paragraph.push(line);
  }
  flushParagraph();
  closeList();
  return out.join("");
}

function addMeta(label, value) {
  const dt = document.createElement("dt");
  dt.textContent = label;
  const dd = document.createElement("dd");
  dd.textContent = value;
  metaEl.append(dt, dd);
}

function renderResult(data) {
  answerEl.innerHTML = renderAnswer(data.answer || "");
  metaEl.replaceChildren();
  addMeta("Model", data.model || "unknown");
  addMeta("Latency", `${data.latency_ms ?? "?"} ms`);
  if (data.image) {
    addMeta(
      "Image",
      `${data.image.format} · ${data.image.width}×${data.image.height} · ${humanBytes(
        data.image.size_bytes
      )}`
    );
  }
  resultCard.classList.remove("hidden");
  resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function analyze() {
  const file = imageInput.files && imageInput.files[0];
  const question = questionInput.value.trim();
  const context = contextInput.value.trim();
  if (!file || !question || analyzing) return;

  setError("");
  setAnalyzing(true);

  try {
    const form = new FormData();
    form.append("image", file);
    form.append("question", question);
    if (context) form.append("context", context);

    const response = await fetch("/api/v1/vision/analyze", {
      method: "POST",
      body: form,
    });

    let data = null;
    try {
      data = await response.json();
    } catch (_error) {
      data = null;
    }

    if (!response.ok) {
      const message =
        (data && data.message) || `Request failed with status ${response.status}.`;
      throw new Error(message);
    }

    renderResult(data);
  } catch (error) {
    resultCard.classList.add("hidden");
    setError(
      error instanceof TypeError
        ? "Could not reach the server. Check that the backend is running."
        : error.message || "Something went wrong. Please try again."
    );
  } finally {
    setAnalyzing(false);
  }
}

function reset() {
  imageInput.value = "";
  questionInput.value = "";
  contextInput.value = "";
  clearPreview();
  resultCard.classList.add("hidden");
  setError("");
  updateButton();
  imageInput.focus();
}

imageInput.addEventListener("change", () => handleFile(imageInput.files[0]));
questionInput.addEventListener("input", updateButton);
analyzeButton.addEventListener("click", analyze);
clearButton.addEventListener("click", reset);

questionInput.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    analyze();
  }
});

["dragenter", "dragover"].forEach((name) => {
  dropzone.addEventListener(name, (event) => {
    event.preventDefault();
    dropzone.classList.add("dragging");
  });
});

["dragleave", "drop"].forEach((name) => {
  dropzone.addEventListener(name, (event) => {
    event.preventDefault();
    dropzone.classList.remove("dragging");
  });
});

dropzone.addEventListener("drop", (event) => {
  const file = event.dataTransfer && event.dataTransfer.files[0];
  if (!file) return;
  // Assign through the input so the selected file and preview stay in sync.
  const transfer = new DataTransfer();
  transfer.items.add(file);
  imageInput.files = transfer.files;
  handleFile(file);
});

updateButton();
