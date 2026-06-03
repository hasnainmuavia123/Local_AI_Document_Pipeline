/* ═══════════════════════════════════════════════════════════════════
   Local AI Document Pipeline — Frontend Controller
   ═══════════════════════════════════════════════════════════════════ */

const API = "http://localhost:8000";

// ── DOM Elements ───────────────────────────────────────────────────
const statusPill         = document.getElementById("status-pill");
const statusDot          = document.getElementById("status-dot");
const statusText         = document.getElementById("status-text");

const uploadZone         = document.getElementById("upload-zone");
const fileInput          = document.getElementById("file-input");
const progressWrap       = document.getElementById("upload-progress-wrap");
const progressBar        = document.getElementById("upload-progress-bar");
const uploadBanners      = document.getElementById("upload-banners");

const refreshBtn         = document.getElementById("refresh-btn");
const resultsList        = document.getElementById("results-list");

// Stats counters
const statTotal          = document.getElementById("stat-total");
const statInvoices       = document.getElementById("stat-invoices");
const statResumes        = document.getElementById("stat-resumes");
const statBills          = document.getElementById("stat-bills");
const statOther          = document.getElementById("stat-other");

// Search & RAG Tabs
const tabSemantic        = document.getElementById("tab-semantic");
const tabRAG             = document.getElementById("tab-rag");
const panelSemantic      = document.getElementById("panel-semantic");
const panelRAG           = document.getElementById("panel-rag");

// Semantic Search
const searchInput        = document.getElementById("search-input");
const searchBtn          = document.getElementById("search-btn");
const searchResultsList  = document.getElementById("search-results-list");

// RAG Q&A
const ragInput           = document.getElementById("rag-input");
const ragBtn             = document.getElementById("rag-btn");
const typingIndicator    = document.getElementById("typing-indicator");
const brailleSpinner     = document.getElementById("braille-spinner");
const ragAnswerBox       = document.getElementById("rag-answer-box");
const ragAnswerText      = document.getElementById("rag-answer-text");
const ragSourcesList     = document.getElementById("rag-sources-list");


// ── Initialization & Auto-Run ──────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  setupEventListeners();
  fetchStatus();
  fetchResults();
});


// ── Set Up Event Listeners ─────────────────────────────────────────
function setupEventListeners() {
  // Refresh button
  refreshBtn.addEventListener("click", () => fetchResults());

  // Tabs Switching
  tabSemantic.addEventListener("click", () => switchTab("semantic"));
  tabRAG.addEventListener("click", () => switchTab("rag"));

  // Semantic Search trigger
  searchBtn.addEventListener("click", () => {
    const q = searchInput.value.trim();
    if (q) semanticSearch(q);
  });
  searchInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      const q = searchInput.value.trim();
      if (q) semanticSearch(q);
    }
  });

  // RAG Q&A trigger
  ragBtn.addEventListener("click", () => {
    const q = ragInput.value.trim();
    if (q) ragAsk(q);
  });

  // ── Drag & Drop Events ────────────────────────────────────────────
  uploadZone.addEventListener("click", () => fileInput.click());

  uploadZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    uploadZone.classList.add("dragover");
  });

  uploadZone.addEventListener("dragleave", () => {
    uploadZone.classList.remove("dragover");
  });

  uploadZone.addEventListener("drop", (e) => {
    e.preventDefault();
    uploadZone.classList.remove("dragover");
    const files = e.dataTransfer.files;
    if (files.length > 0) {
      handleFilesUpload(files);
    }
  });

  fileInput.addEventListener("change", () => {
    const files = fileInput.files;
    if (files.length > 0) {
      handleFilesUpload(files);
    }
  });
}


// ── Toggle Tab UI ──────────────────────────────────────────────────
function switchTab(tabName) {
  if (tabName === "semantic") {
    tabSemantic.classList.add("active");
    tabRAG.classList.remove("active");
    panelSemantic.classList.add("active");
    panelRAG.classList.remove("active");
  } else {
    tabRAG.classList.add("active");
    tabSemantic.classList.remove("active");
    panelRAG.classList.add("active");
    panelSemantic.classList.remove("active");
  }
}


// ── Fetch Status: GET /api/status ──────────────────────────────────
async function fetchStatus() {
  try {
    const response = await fetch(`${API}/api/status`);
    if (!response.ok) throw new Error("Status endpoint failed");

    const data = await response.json();
    statusPill.className = "online";
    statusDot.className = "status-dot online";
    statusText.innerText = `● ONLINE | ${data.documents_loaded} docs | ${data.model}`;
  } catch (error) {
    statusPill.className = "offline";
    statusDot.className = "status-dot offline";
    statusText.innerText = "● OFFLINE";
    console.error("Status fetch failed:", error);
  }
}


// ── Fetch Results: GET /api/results ────────────────────────────────
async function fetchResults() {
  try {
    setLoading(refreshBtn, true);
    const response = await fetch(`${API}/api/results`);
    if (!response.ok) throw new Error("Could not fetch documents metadata.");

    const data = await response.json();

    // Check if empty state or message response
    if (data.message || Object.keys(data).length === 0) {
      renderResults({});
    } else {
      renderResults(data);
    }
    // Update status bar just in case count changed
    fetchStatus();
  } catch (error) {
    showBanner(`Failed to load results: ${error.message}`, "error");
  } finally {
    setLoading(refreshBtn, false);
  }
}


// ── Multiple Files Sequentially Upload ─────────────────────────────
async function handleFilesUpload(files) {
  progressWrap.style.display = "block";
  progressBar.style.width = "0%";
  uploadBanners.innerHTML = "";

  const total = files.length;
  for (let i = 0; i < total; i++) {
    const file = files[i];

    // Check frontend extension
    const ext = file.name.slice(((file.name.lastIndexOf(".") - 1) >>> 0) + 2).toLowerCase();
    if (ext !== "pdf" && ext !== "txt") {
      showBanner(`${file.name} → Unsupported file type`, "error");
      addUploadResultBanner(`${file.name} → Unsupported file type`, "error");
      continue;
    }

    try {
      const pct = Math.round((i / total) * 100);
      progressBar.style.width = `${pct}%`;

      const result = await uploadFile(file);

      // Analyze class extraction
      const docClass = result.classification?.class || "Other";
      let detailsText = "";

      if (docClass === "Invoice") {
        detailsText = `Invoice | ${result.classification.company || "Unknown"} | ${result.classification.total_amount || "N/A"}`;
      } else if (docClass === "Resume") {
        detailsText = `Resume | ${result.classification.name || "Unknown"} | Years Exp: ${result.classification.experience_years || "N/A"}`;
      } else if (docClass === "Bill") {
        detailsText = `Utility Bill | ${result.classification.provider || "Unknown"} | Due: ${result.classification.amount_due || "N/A"}`;
      } else {
        detailsText = `Other | ${result.classification.summary || "No description"}`;
      }

      addUploadResultBanner(`${result.filename} → ${detailsText}`, "success");
      showBanner(`Successfully processed ${result.filename}!`, "success");

    } catch (err) {
      addUploadResultBanner(`${file.name} → Upload failed: ${err.message}`, "error");
      showBanner(`Error uploading ${file.name}: ${err.message}`, "error");
    }
  }

  progressBar.style.width = "100%";
  setTimeout(() => {
    progressWrap.style.display = "none";
  }, 1000);

  // Re-fetch all documents cards and stats from server
  fetchResults();
}


// ── Upload a single file: POST /api/upload ────────────────────────
async function uploadFile(file) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${API}/api/upload`, {
    method: "POST",
    body: formData
  });

  if (!response.ok) {
    const errorData = await response.json();
    throw new Error(errorData.detail || "Server upload rejected");
  }

  return await response.json();
}


// ── Semantic Search: POST /api/search ──────────────────────────────
async function semanticSearch(query) {
  try {
    setLoading(searchBtn, true);
    const response = await fetch(`${API}/api/search`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: query })
    });

    if (!response.ok) throw new Error("Search server error");
    const data = await response.json();
    renderSearchResults(data.results);
  } catch (error) {
    showBanner(`Search error: ${error.message}`, "error");
  } finally {
    setLoading(searchBtn, false);
  }
}


// ── RAG Q&A: POST /api/rag ─────────────────────────────────────────
async function ragAsk(question) {
  // Clear layout and start loading typing animation
  ragAnswerBox.style.display = "none";
  typingIndicator.style.display = "flex";
  setLoading(ragBtn, true);

  // Rotate Braille spinner characters
  const spinChars = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
  let spinIdx = 0;
  const spinnerTimer = setInterval(() => {
    brailleSpinner.innerText = spinChars[spinIdx];
    spinIdx = (spinIdx + 1) % spinChars.length;
  }, 100);

  try {
    const response = await fetch(`${API}/api/rag`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: question })
    });

    if (!response.ok) throw new Error("RAG Server Error");
    const data = await response.json();

    // Populate answer text
    ragAnswerText.innerText = data.answer;

    // Populate sources tags
    ragSourcesList.innerHTML = "";
    if (data.sources && data.sources.length > 0) {
      const titleSpan = document.createElement("span");
      titleSpan.innerText = "Sources: ";
      ragSourcesList.appendChild(titleSpan);

      data.sources.forEach(src => {
        const span = document.createElement("span");
        span.className = "source-tag";
        span.innerText = src;
        ragSourcesList.appendChild(span);
      });
    }

    // Toggle visible answer
    ragAnswerBox.style.display = "block";
  } catch (error) {
    showBanner(`RAG error: ${error.message}`, "error");
  } finally {
    clearInterval(spinnerTimer);
    typingIndicator.style.display = "none";
    setLoading(ragBtn, false);
  }
}


// ── Render Structured Document Cards ──────────────────────────────
function renderResults(data) {
  resultsList.innerHTML = "";

  const filenames = Object.keys(data);

  if (filenames.length === 0) {
    // Empty state fallback
    resultsList.innerHTML = `
      <div class="empty-state">
        <span class="empty-icon">📂</span>
        <span>No documents yet — upload PDF or TXT files above</span>
      </div>`;

    statTotal.innerText = "0";
    statInvoices.innerText = "0";
    statResumes.innerText = "0";
    statBills.innerText = "0";
    statOther.innerText = "0";
    return;
  }

  // Count stats
  let invoices = 0, resumes = 0, bills = 0, others = 0;

  filenames.forEach((filename, index) => {
    const details = data[filename];
    const docClass = details.class || "Other";

    if (docClass === "Invoice") invoices++;
    else if (docClass === "Resume") resumes++;
    else if (docClass === "Bill") bills++;
    else others++;

    // Generate Card DOM Elements
    const cardDiv = document.createElement("div");
    cardDiv.className = "doc-card";
    cardDiv.style.animationDelay = `${index * 80}ms`;

    // Map correct badges color and text
    let badgeClass = "badge-other";
    if (docClass === "Invoice") badgeClass = "badge-invoice";
    else if (docClass === "Resume") badgeClass = "badge-resume";
    else if (docClass === "Bill") badgeClass = "badge-bill";
    else if (docClass === "Unclassifiable") badgeClass = "badge-unclassifiable";

    // Header structure
    const headerDiv = document.createElement("div");
    headerDiv.className = "doc-card-header";
    headerDiv.innerHTML = `
      <div class="doc-filename">
        <span>📄</span> ${filename}
      </div>
      <div class="doc-card-right">
        <span class="badge ${badgeClass}">${docClass}</span>
        <span class="chevron">▼</span>
      </div>`;

    // Collapsible Body fields
    const bodyDiv = document.createElement("div");
    bodyDiv.className = "doc-card-body";

    const fieldsDiv = document.createElement("div");
    fieldsDiv.className = "doc-fields";

    const table = document.createElement("table");
    table.className = "field-table";

    // Build key-values rows based on document class
    let rowsHTML = "";
    if (docClass === "Invoice") {
      rowsHTML += `
        <tr><td>Invoice Number</td><td>${details.invoice_number || "—"}</td></tr>
        <tr><td>Date</td><td>${details.date || "—"}</td></tr>
        <tr><td>Company</td><td>${details.company || "—"}</td></tr>
        <tr><td>Total Amount</td><td>${details.total_amount || "—"}</td></tr>`;
    } else if (docClass === "Resume") {
      // Map skills list tags
      let skillsHTML = "—";
      if (Array.isArray(details.skills) && details.skills.length > 0) {
        skillsHTML = `<div class="skill-tags">` +
          details.skills.map(s => `<span class="skill-tag">${s}</span>`).join("") +
          `</div>`;
      }
      rowsHTML += `
        <tr><td>Name</td><td>${details.name || "—"}</td></tr>
        <tr><td>Email</td><td>${details.email || "—"}</td></tr>
        <tr><td>Phone</td><td>${details.phone || "—"}</td></tr>
        <tr><td>Experience Years</td><td>${details.experience_years || "—"}</td></tr>
        <tr><td>Skills</td><td>${skillsHTML}</td></tr>`;
    } else if (docClass === "Bill") {
      rowsHTML += `
        <tr><td>Account Number</td><td>${details.account_number || "—"}</td></tr>
        <tr><td>Date</td><td>${details.date || "—"}</td></tr>
        <tr><td>Usage (kWh)</td><td>${details.usage_kwh || "—"}</td></tr>
        <tr><td>Amount Due</td><td>${details.amount_due || "—"}</td></tr>`;

    } else if (docClass === "Unclassifiable") {
      rowsHTML += `<tr><td style="color: var(--error);">Extraction Error</td><td style="color: var(--error);">${details.error || "—"}</td></tr>`;
    } else {
      rowsHTML += `<tr><td>Summary Description</td><td>${details.summary || "—"}</td></tr>`;
    }

    table.innerHTML = rowsHTML;
    fieldsDiv.appendChild(table);
    bodyDiv.appendChild(fieldsDiv);
    cardDiv.appendChild(headerDiv);
    cardDiv.appendChild(bodyDiv);

    // Expand / collapse logic
    headerDiv.addEventListener("click", () => {
      const isOpen = cardDiv.classList.contains("open");
      // Close other opened cards (accordion-style optional, here we just toggle)
      cardDiv.classList.toggle("open");
    });

    resultsList.appendChild(cardDiv);
  });

  // Update counters
  statTotal.innerText = filenames.length.toString();
  statInvoices.innerText = invoices.toString();
  statResumes.innerText = resumes.toString();
  statBills.innerText = bills.toString();
  statOther.innerText = others.toString();
}


// ── Render Semantic Search Chunks ───────────────────────────────────
function renderSearchResults(results) {
  searchResultsList.innerHTML = "";

  if (!results || results.length === 0) {
    searchResultsList.innerHTML = `
      <div class="empty-state">
        <span class="empty-icon">⌕</span>
        <span>No results found. Try a different query.</span>
      </div>`;
    return;
  }

  // Find minimum/maximum score for relative percentage computation
  const scores = results.map(r => r.score);
  const maxScore = Math.max(...scores, 1.0);

  results.forEach((res, index) => {
    // Score helper: smaller L2 distance = closer match
    // map score: 0 is complete match, higher is less match
    const relevancePct = Math.max(0, Math.min(100, Math.round((1 - res.score / maxScore) * 100)));

    // Try to guess document badge class from the filename
    let inferredClass = "badge-other";
    const nameLower = res.filename.toLowerCase();
    if (nameLower.includes("invoice")) inferredClass = "badge-invoice";
    else if (nameLower.includes("resume") || nameLower.includes("cv")) inferredClass = "badge-resume";
    else if (nameLower.includes("bill") || nameLower.includes("utility")) inferredClass = "badge-bill";

    const card = document.createElement("div");
    card.className = "search-result-card";
    card.style.animationDelay = `${index * 60}ms`;

    card.innerHTML = `
      <div class="search-result-meta">
        <span class="result-filename">${res.filename}</span>
        <div class="relevance-wrap">
          <div class="relevance-label">Semantic Relevance: ${relevancePct}%</div>
          <div class="relevance-bar-bg">
            <div class="relevance-bar-fill" style="width: ${relevancePct}%"></div>
          </div>
        </div>
      </div>
      <div class="chunk-text">
        "...${escapeHTML(res.chunk)}..."
      </div>`;

    searchResultsList.appendChild(card);
  });
}


// ── UI Helper: Set button loading spinner ──────────────────────────
function setLoading(btn, isLoading) {
  if (isLoading) {
    btn.disabled = true;
    btn.dataset.originalText = btn.innerHTML;
    btn.innerHTML = `<span class="spinner-ring"></span> Loading...`;
  } else {
    btn.disabled = false;
    if (btn.dataset.originalText) {
      btn.innerHTML = btn.dataset.originalText;
    }
  }
}


// ── UI Helper: Display temporary flash alert banner ────────────────
function showBanner(message, type = "info") {
  const container = document.getElementById("upload-banners");
  const banner = document.createElement("div");
  banner.className = `banner ${type}`;
  banner.innerHTML = `<span>${type === "success" ? "✓" : "✗"}</span> ${message}`;

  container.appendChild(banner);

  // Auto-remove banner after 4 seconds
  setTimeout(() => {
    banner.style.opacity = "0";
    banner.style.transform = "translateY(-10px)";
    banner.style.transition = "opacity 0.4s ease, transform 0.4s ease";
    setTimeout(() => {
      banner.remove();
    }, 400);
  }, 4000);
}


// ── UI Helper: Upload progress details log ─────────────────────────
function addUploadResultBanner(msg, type) {
  // Let banners accumulate during batch uploads (processed manually)
}


// ── Escape dangerous HTML strings ──────────────────────────────────
function escapeHTML(str) {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}
