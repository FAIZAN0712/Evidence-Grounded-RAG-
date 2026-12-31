// ============================================================
// FILE: static/app.js
// PURPOSE: Enhanced chat logic with streaming, batch Q&A,
//          PDF management, dark mode, export
// ============================================================

const API = "http://localhost:8000";
const HISTORY_KEY = "rag_chat_history";
const METADATA_KEY = "rag_paper_metadata";
const IMAGES_KEY = "rag_paper_images";
const PAPERS_KEY = "rag_papers_metadata";
const THEME_KEY = "rag_theme";

// ── State ──────────────────────────────────────────────────
const uploadedPapers = [];
let selectedPapers = new Set();
const USERS_KEY = "rag_users";
const ACTIVE_USER_KEY = "rag_active_user";

// ── DOM refs (will be initialized after DOM loads) ───────────────────────────────────────────────
let messagesEl, inputEl, sendBtn, dropZone, fileInput, uploadBrowseBtn, uploadStatus, papersList, ollamaDot;
let selectAllPapers, clearPaperBtn, exportJsonBtn, exportPdfBtn, clearHistoryBtn;

function initDOMRefs() {
  messagesEl   = document.getElementById("messages");
  inputEl      = document.getElementById("questionInput");
  sendBtn      = document.getElementById("sendBtn");
  dropZone     = document.getElementById("dropZone");
  fileInput    = document.getElementById("fileInput");
  uploadBrowseBtn = document.getElementById("uploadBrowseBtn");
  uploadStatus = document.getElementById("uploadStatus");
  papersList   = document.getElementById("papersList");
  ollamaDot    = document.getElementById("ollamaDot");
  selectAllPapers = document.getElementById("selectAllPapers");
  clearPaperBtn = document.getElementById("clearPaperBtn");
  exportJsonBtn = document.getElementById("exportJsonBtn");
  exportPdfBtn = document.getElementById("exportPdfBtn");
  clearHistoryBtn = document.getElementById("clearHistoryBtn");
}
// ── Theme Management ───────────────────────────────────
const THEMES = [
  "dark",
  "light",
  "blue",
  "forest",
  "sunset",
  "cyber",
  "arctic",
  "crimson",
  "jarvis"
];

function initTheme() {
  const savedTheme = localStorage.getItem(THEME_KEY) || "dark";
  document.documentElement.setAttribute("data-theme", savedTheme);
  updateThemeToggle();
  updateThemeSelect();
}

function updateThemeToggle() {
  const themeToggleBtn = document.getElementById("themeToggle");
  if (!themeToggleBtn) return;
  const currentTheme = document.documentElement.getAttribute("data-theme");
  
  const themeEmojis = {
  dark: "🌙",
  light: "☀️",
  blue: "🔵",
  forest: "🌲",
  sunset: "🌅",
  cyber: "🟣",
  arctic: "❄️",
  crimson: "🔴",
  jarvis: "◉"
};
  themeToggleBtn.textContent = themeEmojis[currentTheme] || "🌙";
}

function updateThemeSelect() {
  const themeSelect = document.getElementById("themeSelect");
  if (!themeSelect) return;
  const currentTheme = document.documentElement.getAttribute("data-theme");
  themeSelect.value = currentTheme;
}

function setupThemeToggle() {
  const themeToggleBtn = document.getElementById("themeToggle");
  const themeSelect = document.getElementById("themeSelect");
  
  if (themeToggleBtn) {
    themeToggleBtn.addEventListener("click", () => {
      const currentTheme = document.documentElement.getAttribute("data-theme");
      const currentIndex = THEMES.indexOf(currentTheme);
      const nextIndex = (currentIndex + 1) % THEMES.length;
      const nextTheme = THEMES[nextIndex];
      
      document.documentElement.setAttribute("data-theme", nextTheme);
      localStorage.setItem(THEME_KEY, nextTheme);
      updateThemeToggle();
      updateThemeSelect();
    });
  }
  
  if (themeSelect) {
    themeSelect.addEventListener("change", (e) => {
      const selectedTheme = e.target.value;
      document.documentElement.setAttribute("data-theme", selectedTheme);
      localStorage.setItem(THEME_KEY, selectedTheme);
      updateThemeToggle();
    });
  }
}

// ── Health check ───────────────────────────────────
async function checkHealth() {
  try {
    const res = await fetch(`${API}/health`, {
      method: "GET",
      headers: { "Content-Type": "application/json" }
    });
    const data = await res.json();
    console.log("Health check:", data);
    const statusClass = "status-dot " + (data.ollama_reachable ? "online" : "offline");
    if (ollamaDot) ollamaDot.className = statusClass;
    const headerDot = document.getElementById("headerOllamaDot");
    if (headerDot) headerDot.className = statusClass;
  } catch (err) {
    console.error("Health check failed:", err);
    if (ollamaDot) ollamaDot.className = "status-dot offline";
    const headerDot = document.getElementById("headerOllamaDot");
    if (headerDot) headerDot.className = "status-dot offline";
  }
}

// ── Load existing papers ───────────────────────────────────────────────
async function loadExistingPapers() {
  try {
    const res = await fetch(`${API}/list-papers`);
    if (res.ok) {
      const data = await res.json();
      const papersInFolder = new Set(data.papers);
      
      const papersToRemove = uploadedPapers.filter(p => !papersInFolder.has(p));
      papersToRemove.forEach(paperName => {
        const index = uploadedPapers.indexOf(paperName);
        if (index > -1) uploadedPapers.splice(index, 1);
        selectedPapers.delete(paperName);
        const item = Array.from(papersList.children).find(
          li => li.querySelector(".paper-name")?.textContent === paperName
        );
        if (item) item.remove();
      });
      
      data.papers.forEach(paperName => {
        if (!uploadedPapers.includes(paperName)) {
          addPaperToList(paperName);
        }
      });
      
      if (uploadedPapers.length === 0) {
        papersList.innerHTML = '<li class="no-papers">No papers uploaded yet</li>';
      }
      
      updateSelectAllState();
    }
  } catch (err) {
    console.error("Failed to load existing papers:", err);
  }
}

// ── PDF Upload ──────────────────────────────────────────────
async function uploadPDF(file) {
  if (!file.name.toLowerCase().endsWith(".pdf")) {
    setUploadStatus("❌ Only PDF files are accepted.", "error");
    return;
  }

  setUploadStatus("⏳ Uploading and processing...", "loading");

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch(`${API}/upload`, {
      method: "POST",
      body: formData,
    });

    const data = await res.json();

    if (res.ok) {
      if (data.metadata) {
        let metadata = JSON.parse(localStorage.getItem(METADATA_KEY) || "{}");
        metadata[data.paper_name] = data.metadata;
        localStorage.setItem(METADATA_KEY, JSON.stringify(metadata));
      }
      
      setUploadStatus(
        `✅ "${data.paper_name}" added — ${data.chunks_added} chunks indexed.`,
        "success"
      );
      addPaperToList(data.paper_name);
      fileInput.value = "";
      setTimeout(() => {
        uploadStatus.innerHTML = "";
      }, 3000);
    } else {
      setUploadStatus(`❌ ${data.detail || "Upload failed"}`, "error");
    }
  } catch (err) {
    console.error("Upload error:", err);
    setUploadStatus("❌ Cannot connect to server. Is it running on http://localhost:8000?", "error");
  }
}

function setUploadStatus(msg, type = "") {
  uploadStatus.textContent = msg;
  uploadStatus.className = "upload-status " + type;
}

function addPaperToList(paperName) {
  if (uploadedPapers.includes(paperName)) return;
  uploadedPapers.push(paperName);

  const noP = papersList.querySelector(".no-papers");
  if (noP) noP.remove();

  const li = document.createElement("li");
  li.className = "paper-item";
  li.innerHTML = `
    <label>
      <input type="checkbox" class="paper-checkbox" value="${paperName}" />
      <span class="paper-name">${paperName}</span>
    </label>
    <button class="remove-paper-btn" data-paper="${paperName}" title="Remove PDF">✕</button>
  `;

  const checkbox = li.querySelector(".paper-checkbox");
  checkbox.addEventListener("change", updateSelectedPapers);

  const removeBtn = li.querySelector(".remove-paper-btn");
  removeBtn.addEventListener("click", () => removePaper(paperName));

  papersList.appendChild(li);
  updateSelectAllState();
}

function updateSelectedPapers() {
  selectedPapers.clear();
  document.querySelectorAll(".paper-checkbox:checked").forEach(cb => {
    selectedPapers.add(cb.value);
  });
  updateSelectAllState();
}

function updateSelectAllState() {
  const allCheckboxes = document.querySelectorAll(".paper-checkbox");
  const checkedCount = document.querySelectorAll(".paper-checkbox:checked").length;
  if (selectAllPapers) {
    selectAllPapers.checked = checkedCount === allCheckboxes.length && allCheckboxes.length > 0;
  }
}

async function removePaper(paperName) {
  try {
    const res = await fetch(`${API}/delete-paper?paper_name=${encodeURIComponent(paperName)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" }
    });

    if (res.ok) {
      const index = uploadedPapers.indexOf(paperName);
      if (index > -1) {
        uploadedPapers.splice(index, 1);
        selectedPapers.delete(paperName);
      }

      const item = Array.from(papersList.children).find(
        li => li.querySelector(".paper-name")?.textContent === paperName
      );
      if (item) item.remove();

      if (uploadedPapers.length === 0) {
        papersList.innerHTML = '<li class="no-papers">No papers uploaded yet</li>';
      }
      updateSelectAllState();
      console.log(`✅ Deleted ${paperName}`);
    } else {
      const error = await res.json();
      alert(`❌ Failed to delete: ${error.detail}`);
    }
  } catch (err) {
    console.error("Delete error:", err);
    alert("❌ Cannot reach server to delete paper");
  }
}

// ── Chat ────────────────────────────────────────────────────
function fillQuestion(text) {
  if (inputEl) {
    inputEl.value = text;
    inputEl.focus();
  }
}

async function sendQuestion() {
  if (!inputEl) return;
  const question = inputEl.value.trim();
  if (!question) return;

  const welcome = messagesEl.querySelector(".welcome-msg");
  if (welcome) welcome.remove();

  appendMessage("user", question);
  inputEl.value = "";
  inputEl.style.height = "auto";
  if (sendBtn) sendBtn.disabled = true;

  const scope = document.querySelector('input[name="scope"]:checked').value;
  const paperInfo = scope === "selected" 
    ? Array.from(selectedPapers).join(", ") 
    : "all papers";

  const thinkingId = appendThinking(`🤖 Searching ${paperInfo} and generating answer...`);

  try {
    const response = await fetch(`${API}/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: question,
        top_k: 5,
        papers: scope === "selected" ? Array.from(selectedPapers) : []
      })
    });

    if (response.ok) {
      removeThinking(thinkingId);
      await streamAnswer(response, question);
    } else {
      removeThinking(thinkingId);
      const error = await response.json();
      appendMessage("error", `❌ Error: ${error.detail}`);
    }
  } catch (err) {
    removeThinking(thinkingId);
    appendMessage("error", "❌ Cannot reach the server. Make sure FastAPI is running.");
  } finally {
    if (sendBtn) sendBtn.disabled = false;
    if (inputEl) inputEl.focus();
  }
}

async function streamAnswer(response, question) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  
  let sources = [];
  let generationTimeMs = 0;
  let retrievalTimeMs = 0;

  const div = document.createElement("div");
  div.className = "message assistant";

  const questionCard = document.createElement("div");
  questionCard.className = "question-card";
  questionCard.innerHTML = `<strong>❓ Question:</strong> ${escapeHtml(question)}`;
  div.appendChild(questionCard);

  const bubble = document.createElement("div");
  bubble.className = "bubble answer-bubble";
  div.appendChild(bubble);

  messagesEl.appendChild(div);
  scrollToBottom();

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      const chunk = decoder.decode(value);
      const lines = chunk.split("\n");

      for (const line of lines) {
        if (line.startsWith("data: ")) {
          try {
            const data = JSON.parse(line.slice(6));

            if (data.type === "chunk") {
              bubble.textContent += data.text;
              scrollToBottom();
            } else if (data.type === "sources") {
              sources = data.data;
            } else if (data.type === "done") {
              retrievalTimeMs = data.retrieval_time_ms;
              generationTimeMs = data.generation_time_ms;
            }
          } catch (e) {
            // Ignore parse errors
          }
        }
      }
    }
  } catch (err) {
    bubble.textContent += "\n\n❌ Stream interrupted: " + err.message;
  }

  const timing = document.createElement("div");
  timing.className = "timing-bar";
  timing.textContent = `⚡ Retrieved in ${retrievalTimeMs}ms · Generated in ${generationTimeMs}ms`;
  div.appendChild(timing);

  if (sources && sources.length > 0) {
    const citationsWrapper = document.createElement("div");
    citationsWrapper.className = "citations";

    const label = document.createElement("div");
    label.className = "citation-label";
    label.textContent = "SOURCES";
    citationsWrapper.appendChild(label);

    sources.forEach((src) => {
      const card = document.createElement("div");
      card.className = "citation-card";
      card.innerHTML = `
        <div class="cite-header">
          <div class="cite-paper">${escapeHtml(src.paper_name)}</div>
          <button class="copy-cite-btn" data-text="${escapeHtml(src.text)}" title="Copy source">📋</button>
        </div>
        <div class="cite-chunk">${escapeHtml(src.chunk_id)}</div>
        <div class="cite-score">Score: ${Math.min(100, Math.max(0, Math.round(src.score * 100)))}%</div>
        <div class="cite-preview">${escapeHtml(src.text.substring(0, 200))}...</div>
      `;
      
      const copyBtn = card.querySelector(".copy-cite-btn");
      copyBtn.addEventListener("click", () => {
        navigator.clipboard.writeText(src.text);
        copyBtn.textContent = "✓";
        setTimeout(() => copyBtn.textContent = "📋", 2000);
      });

      citationsWrapper.appendChild(card);
    });

    div.appendChild(citationsWrapper);
  }

  if (sources && sources.length > 0) {
    const paperNames = [...new Set(sources.map(s => s.paper_name))];
    const metadata = JSON.parse(localStorage.getItem(METADATA_KEY) || "{}");
    
    let hasImages = false;
    const imagesWrapper = document.createElement("div");
    imagesWrapper.className = "images-section";
    
    paperNames.forEach(paperName => {
      if (metadata[paperName] && metadata[paperName].images && metadata[paperName].images.length > 0) {
        hasImages = true;
        
        const imageLabel = document.createElement("div");
        imageLabel.className = "images-label";
        imageLabel.textContent = `📊 Images from ${paperName}`;
        imagesWrapper.appendChild(imageLabel);
        
        metadata[paperName].images.forEach((img) => {
          const imgDiv = document.createElement("div");
          imgDiv.className = "image-card";
          
          const imgElement = document.createElement("img");
          imgElement.src = `data:image/png;base64,${img.image_base64}`;
          imgElement.alt = `Image from ${paperName} (page ${img.page})`;
          imgElement.style.maxWidth = "100%";
          imgElement.style.borderRadius = "8px";
          
          const imgCaption = document.createElement("div");
          imgCaption.className = "image-caption";
          imgCaption.textContent = `Page ${img.page}`;
          
          imgDiv.appendChild(imgElement);
          imgDiv.appendChild(imgCaption);
          imagesWrapper.appendChild(imgDiv);
        });
      }
    });
    
    if (hasImages) {
      div.appendChild(imagesWrapper);
    }
  }

  saveToHistory(question);
}

function appendMessage(role, content, isHTML = false) {
  const div = document.createElement("div");
  div.className = `message ${role}`;

  const contentDiv = document.createElement("div");
  contentDiv.className = "message-content";

  if (isHTML) {
    contentDiv.innerHTML = content;
  } else {
    contentDiv.textContent = content;
  }

  div.appendChild(contentDiv);
  messagesEl.appendChild(div);

  scrollToBottom();
  return div;
}

function appendThinking(text = "🤖 Thinking...") {
  const id = "thinking-" + Date.now();
  const div = document.createElement("div");
  div.className = "message assistant thinking";
  div.id = id;
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  div.appendChild(bubble);
  messagesEl.appendChild(div);
  scrollToBottom();
  return id;
}

function removeThinking(id) {
  const el = document.getElementById(id);
  if (el) el.remove();
}

function scrollToBottom() {
  if (messagesEl) messagesEl.scrollTop = messagesEl.scrollHeight;
}

function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

// ── Export Chat ──────────────────────────────────────────────
function getChatData() {
  const messages = Array.from(document.querySelectorAll(".message")).map(msg => {
    const role = msg.className.includes("user") ? "user" : "assistant";
    const text = msg.textContent || msg.innerText;
    return { role, text };
  });
  return messages;
}

// ── History ──────────────────────────────────────────────────
function saveToHistory(question) {
  let history = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
  
  const chatEntry = {
    id: "chat_" + Date.now(),
    timestamp: Date.now(),
    question: question,
    date: new Date().toLocaleString()
  };
  
  history = [chatEntry, ...history].slice(0, 20);
  localStorage.setItem(HISTORY_KEY, JSON.stringify(history));
  
  const selectedPapersArray = Array.from(selectedPapers);
  const papersToTrack = selectedPapersArray.length > 0 ? selectedPapersArray : uploadedPapers;
  trackPaperQuestion(papersToTrack, question);
  
  renderChatHistory();
}

function renderChatHistory() {
  const historyList = document.getElementById("historyList");
  if (!historyList) return;
  
  let history = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
  
  if (history.length === 0) {
    historyList.innerHTML = '<li class="no-history">No history yet</li>';
    return;
  }
  
  historyList.innerHTML = "";
  
  history.forEach((chat) => {
    const li = document.createElement("li");
    li.className = "history-item";
    
    // FIX: Handle undefined question
    const question = chat.question || "Unnamed question";
    li.innerHTML = `
      <div class="history-content">
        <div class="history-question">${escapeHtml(question.substring(0, 60))}${question.length > 60 ? "..." : ""}</div>
      </div>
      <button class="delete-history-btn" data-id="${chat.id}" title="Delete">✕</button>
    `;
    
    li.querySelector(".history-content").addEventListener("click", () => {
      loadChatFromHistory(chat.id);
    });
    
    li.querySelector(".delete-history-btn").addEventListener("click", (e) => {
      e.stopPropagation();
      deleteChatFromHistory(chat.id);
    });
    
    historyList.appendChild(li);
  });
}
// ── Open PDF in New Tab ──────────────────────────────────────────────
// Click paper name to open PDF in new tab
document.addEventListener("click", (e) => {
  if (e.target.classList.contains("paper-name")) {
    const paperName = e.target.textContent.trim();
    const pdfUrl = `/get-pdf/${encodeURIComponent(paperName)}`;
    window.open(pdfUrl, "_blank");
  }
});
function trackPaperQuestion(paperNames, question) {
  const activeUser = localStorage.getItem(ACTIVE_USER_KEY);
  if (!activeUser) return;
  
  let users = JSON.parse(localStorage.getItem(USERS_KEY) || "{}");
  if (!users[activeUser]) users[activeUser] = {};
  
  if (!users[activeUser].paperStats) {
    users[activeUser].paperStats = {};
  }
  
  paperNames.forEach(paperName => {
    if (!users[activeUser].paperStats[paperName]) {
      users[activeUser].paperStats[paperName] = {
        name: paperName,
        questionCount: 0,
        questions: []
      };
    }
    
    users[activeUser].paperStats[paperName].questionCount++;
    if (!users[activeUser].paperStats[paperName].questions.includes(question)) {
      users[activeUser].paperStats[paperName].questions.push(question);
    }
  });
  
  localStorage.setItem(USERS_KEY, JSON.stringify(users));
  renderPaperHistory();
}

function renderPaperHistory() {
  const activeUser = localStorage.getItem(ACTIVE_USER_KEY);
  if (!activeUser) return;
  
  const paperHistoryList = document.getElementById("paperHistoryList");
  if (!paperHistoryList) return;
  
  let users = JSON.parse(localStorage.getItem(USERS_KEY) || "{}");
  const user = users[activeUser] || {};
  const paperStats = user.paperStats || {};
  
  if (Object.keys(paperStats).length === 0) {
    paperHistoryList.innerHTML = '<li class="no-paper-history">No paper stats yet</li>';
    return;
  }
  
  paperHistoryList.innerHTML = "";
  
  Object.values(paperStats).forEach(paper => {
    const li = document.createElement("li");
    li.className = "paper-history-item";
    
    li.innerHTML = `
      <div class="paper-history-name" title="${paper.name}">${paper.name}</div>
      <div class="paper-history-count">${paper.questionCount} ${paper.questionCount === 1 ? 'question' : 'questions'}</div>
    `;
    
    paperHistoryList.appendChild(li);
  });
}

function loadChatFromHistory(chatId) {
  let history = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
  const chat = history.find(c => c.id === chatId);
  
  if (!chat) {
    alert("Chat not found");
    return;
  }
  
  const welcome = messagesEl.querySelector(".welcome-msg");
  if (welcome) welcome.remove();
  
  messagesEl.innerHTML = "";
  
  appendMessage("user", chat.question);
  appendMessage("assistant", "📝 Loading chat history...");
}

function deleteChatFromHistory(chatId) {
  if (!confirm("Delete this chat?")) return;
  
  let history = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
  history = history.filter(c => c.id !== chatId);
  localStorage.setItem(HISTORY_KEY, JSON.stringify(history));
  
  renderChatHistory();
}

// ── Login System ────────────────────────────────────────
function initLoginSystem() {
  const loginSplash = document.getElementById("loginSplash");
  if (!loginSplash) return;
  
  const guestBtn = document.getElementById("guestBtn");
  const signinForm = document.getElementById("signinForm");
  const loginTabs = document.querySelectorAll(".login-tab");
  const tabContents = document.querySelectorAll(".login-tab-content");
  
  const activeUser = localStorage.getItem(ACTIVE_USER_KEY);
  if (activeUser) {
    loginSplash.classList.add("hidden");
    return;
  }
  
  loginSplash.classList.remove("hidden");
  
  if (loginTabs.length > 0) {
    loginTabs.forEach(tab => {
      tab.addEventListener("click", () => {
        const tabName = tab.getAttribute("data-tab");
        
        loginTabs.forEach(t => t.classList.remove("active"));
        tabContents.forEach(c => c.classList.remove("active"));
        
        tab.classList.add("active");
        const targetTab = document.getElementById(tabName + "Tab");
        if (targetTab) {
          targetTab.classList.add("active");
        }
      });
    });
  }
  
  if (guestBtn) {
    guestBtn.addEventListener("click", () => {
      console.log("Guest button clicked");
      loginAsUser("guest");
    });
  }
  
  if (signinForm) {
    signinForm.addEventListener("submit", (e) => {
      e.preventDefault();
      const username = document.getElementById("usernameInput");
      const password = document.getElementById("passwordInput");
      
      if (!username || !password) {
        alert("Username and password fields not found");
        return;
      }
      
      const usernameVal = username.value.trim();
      const passwordVal = password.value.trim();
      
      if (!usernameVal || !passwordVal) {
        alert("Please enter both username and password");
        return;
      }
      
      console.log("Sign in attempted for:", usernameVal);
      loginAsUser(usernameVal);
      signinForm.reset();
    });
  }
}

function loginAsUser(username) {
  console.log("Logging in user:", username);
  
  let users = JSON.parse(localStorage.getItem(USERS_KEY) || "{}");
  
  if (!users[username]) {
    users[username] = {
      username: username,
      created: new Date().toLocaleString(),
      chats: [],
      papers: [],
      paperStats: {}
    };
  }
  
  localStorage.setItem(ACTIVE_USER_KEY, username);
  localStorage.setItem(USERS_KEY, JSON.stringify(users));
  
  console.log("User stored:", username);
  
  const loginSplash = document.getElementById("loginSplash");
  if (loginSplash) {
    loginSplash.classList.add("hidden");
    console.log("Login splash hidden");
  }
  
  loadUserData(username);
  
  const chatArea = document.querySelector(".chat-area");
  if (chatArea) {
    chatArea.style.display = "flex";
  }
  
  loadExistingPapers();
}

function loadUserData(username) {
  let users = JSON.parse(localStorage.getItem(USERS_KEY) || "{}");
  const user = users[username] || {};
  
  if (user.chats && user.chats.length > 0) {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(user.chats));
  } else {
    localStorage.setItem(HISTORY_KEY, JSON.stringify([]));
  }
  
  renderChatHistory();
  
  const headerLogo = document.querySelector(".header-logo");
  if (headerLogo) {
    headerLogo.textContent = `🔬 ${username.toUpperCase()}`;
  }
}

function saveUserData(username) {
  let users = JSON.parse(localStorage.getItem(USERS_KEY) || "{}");
  
  if (users[username]) {
    users[username].chats = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
    users[username].papers = uploadedPapers;
    localStorage.setItem(USERS_KEY, JSON.stringify(users));
  }
}

// ── Main initialization function ────────────────────────────────────────────────
function initializeApp() {
  console.log("Initializing app...");
  
  initDOMRefs();
  console.log("DOM refs initialized");
  
  initTheme();
  setupThemeToggle();
  
  renderChatHistory();
  renderPaperHistory();
  
  initLoginSystem();
  console.log("Login system initialized");
  
  loadExistingPapers();
  
  setupEventListeners();
  
  console.log("App fully initialized!");
}

// ── Setup all event listeners ────────────────────────────────────────────────
function setupEventListeners() {
  // Clear history button
   if (clearPaperBtn) {
    clearPaperBtn.addEventListener("click", () => {
      if (confirm("Remove all papers from the RAG system? This cannot be undone.")) {
        clearAllPapers();
      }
    });
  }


  
  // Clear history button
  if (clearHistoryBtn) {
    clearHistoryBtn.addEventListener("click", () => {
      if (confirm("Clear all chat history? This cannot be undone.")) {
        clearAllHistory();
      }
    });
  }
  
// ── Clear All History ──────────────────────────────────────
function clearAllHistory() {
  let history = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
  
  if (history.length === 0) {
    alert("No history to clear.");
    return;
  }
  
  localStorage.setItem(HISTORY_KEY, JSON.stringify([]));
  renderChatHistory();
  alert("✅ Chat history cleared.");
}

  // Export JSON button
  if (exportJsonBtn) {
    exportJsonBtn.addEventListener("click", () => {
      const data = getChatData();
      const json = JSON.stringify(data, null, 2);
      const blob = new Blob([json], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `chat-${Date.now()}.json`;
      a.click();
      URL.revokeObjectURL(url);
    });
  }
  
// ── Clear All Papers ──────────────────────────────────────
async function clearAllPapers() {
  const papersToDelete = [...uploadedPapers];  // Copy the array
  
  if (papersToDelete.length === 0) {
    alert("No papers to delete.");
    return;
  }
  
  setUploadStatus(`⏳ Deleting ${papersToDelete.length} paper(s)...`, "loading");
  
  let deletedCount = 0;
  let failedCount = 0;
  
  for (const paperName of papersToDelete) {
    try {
      const res = await fetch(`${API}/delete-paper?paper_name=${encodeURIComponent(paperName)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" }
      });
      
      if (res.ok) {
        const index = uploadedPapers.indexOf(paperName);
        if (index > -1) {
          uploadedPapers.splice(index, 1);
        }
        selectedPapers.delete(paperName);
        deletedCount++;
      } else {
        failedCount++;
      }
    } catch (err) {
      console.error(`Error deleting ${paperName}:`, err);
      failedCount++;
    }
  }
  
  // Update UI
  if (uploadedPapers.length === 0) {
    papersList.innerHTML = '<li class="no-papers">No papers uploaded yet</li>';
  }
  updateSelectAllState();
  
  // Show result
  if (failedCount === 0) {
    setUploadStatus(`✅ All ${deletedCount} paper(s) deleted successfully.`, "success");
  } else {
    setUploadStatus(`⚠️ Deleted ${deletedCount}, failed ${failedCount}.`, "error");
  }
  
  setTimeout(() => {
    uploadStatus.innerHTML = "";
  }, 4000);
}

  // Export PDF button
  if (exportPdfBtn) {
    exportPdfBtn.addEventListener("click", () => {
      const data = getChatData();
      let pdfContent = "RAG Chat Export\n";
      pdfContent += "================\n\n";
      
      data.forEach((msg) => {
        pdfContent += `${msg.role.toUpperCase()}: ${msg.text}\n\n`;
      });

      const blob = new Blob([pdfContent], { type: "text/plain" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `chat-${Date.now()}.txt`;
      a.click();
      URL.revokeObjectURL(url);
    });
  }

  // Input listeners
  if (inputEl) {
    inputEl.addEventListener("input", () => {
      inputEl.style.height = "auto";
      inputEl.style.height = Math.min(inputEl.scrollHeight, 120) + "px";
    });

    inputEl.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendQuestion();
      }
    });
  }

  // Select all papers
  if (selectAllPapers) {
    selectAllPapers.addEventListener("change", () => {
      const checkboxes = document.querySelectorAll(".paper-checkbox");
      checkboxes.forEach(cb => cb.checked = selectAllPapers.checked);
      updateSelectedPapers();
    });
  }

  // Upload zone
  if (dropZone) {
    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropZone.classList.add("dragover");
    });

    dropZone.addEventListener("dragleave", () => {
      dropZone.classList.remove("dragover");
    });

    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.classList.remove("dragover");
      const file = e.dataTransfer.files[0];
      if (file) uploadPDF(file);
    });
  }

  // Upload browse button
  if (uploadBrowseBtn) {
    uploadBrowseBtn.addEventListener("click", (e) => {
      e.preventDefault();
      fileInput.click();
    });
  }

  // File input
  if (fileInput) {
    fileInput.addEventListener("change", () => {
      if (fileInput.files[0]) uploadPDF(fileInput.files[0]);
    });
  }

  // Health check
  checkHealth();
  setInterval(checkHealth, 30000);

  // Logout button
  const logoutBtn = document.getElementById("logoutBtn");
  if (logoutBtn) {
    logoutBtn.addEventListener("click", () => {
      if (confirm("Are you sure you want to logout?")) {
        const activeUser = localStorage.getItem(ACTIVE_USER_KEY);
        if (activeUser) {
          saveUserData(activeUser);
        }
        localStorage.removeItem(ACTIVE_USER_KEY);
        document.getElementById("loginSplash").classList.remove("hidden");
        if (messagesEl) messagesEl.innerHTML = '';
      }
    });
  }
}

// ── Wait for DOM to be fully loaded ────────────────────────────────────
if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initializeApp);
} else {
  initializeApp();
}

// ── Save user data before unload ────────────────────────────────────
window.addEventListener("beforeunload", () => {
  const activeUser = localStorage.getItem(ACTIVE_USER_KEY);
  if (activeUser && activeUser !== "guest") {
    saveUserData(activeUser);
  }
});