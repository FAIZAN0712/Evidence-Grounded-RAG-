# 🔬 Evidence-Grounded Explainable RAG for Scientific Literature QA

**Final Year BTech Project**
A fully offline, local RAG (Retrieval-Augmented Generation) system that answers questions from research papers with citations — no internet required after setup.

---

## 🎯 What This System Does

1. You add research paper PDFs to the `data/` folder
2. The system extracts, chunks, and embeds the text
3. You ask a question
4. It finds the most relevant passages from the papers
5. A local LLM (Mistral) generates a grounded answer
6. Every answer comes with source citations (paper name + chunk ID)
7. If the answer isn't in the papers → returns **"No answer found"**

---

## 🧱 Tech Stack

| Component | Tool | Purpose |
|---|---|---|
| PDF Parsing | PyMuPDF | Extract text from research papers |
| Embeddings | sentence-transformers (MiniLM) | Convert text to vectors |
| Vector DB | FAISS | Fast similarity search |
| Local LLM | Ollama + Mistral | Generate grounded answers |
| UI | Streamlit | Web interface |

### Retrieval Strategy: Hybrid BM25 + Semantic

As of Feature #2, the system uses **hybrid retrieval**:

| Method | Purpose | Strength |
|---|---|---|
| BM25 | Keyword/lexical matching | Catches exact terminology ("Transformer", "BERT") |
| Semantic (FAISS) | Conceptual similarity | Catches paraphrasing ("self-attention" vs "query-key mechanism") |
| **Fusion** | Weighted ranking | Best of both: exact terms + conceptual understanding |

**How it works:**
1. Query → Semantic search retrieves top-10 conceptually similar chunks
2. Query → BM25 search retrieves top-10 keyword-matching chunks
3. Fusion: Normalize both scores, combine with weights (60% semantic, 40% BM25)
4. Return top-5 ranked results

**Tuning:**
- `SEMANTIC_WEIGHT = 0.6` — favor conceptual matching
- `BM25_WEIGHT = 0.4` — favor keyword matching
- Edit in `src/hybrid_retrieve.py` lines 18-21
---

## 📂 Folder Structure

```
project/
│── data/                    ← Put your PDF papers here
│── processed/               ← Extracted text + chunks (auto-generated)
│── embeddings/              ← FAISS index + chunk map (auto-generated)
│── src/
│   ├── extract.py           ← PDF → clean text
│   ├── chunk.py             ← text → chunks
│   ├── embed.py             ← chunks → embeddings + FAISS index
│   ├── retrieve.py          ← query → top-k relevant chunks
│   ├── llm.py               ← chunks + query → LLM answer
│   ├── main.py              ← CLI interface
│   └── app.py               ← Streamlit web UI
│── setup_pipeline.py        ← Run entire setup in one command
│── requirements.txt
│── README.md
```

---

## ⚙️ Installation Guide (Step by Step)

### Step 1 — Install Python dependencies

```bash
pip install -r requirements.txt
```

> ⏱️ This downloads ~500MB (mostly the MiniLM model). Do this once on WiFi.

---

### Step 2 — Install Ollama

Ollama lets you run LLMs locally on your laptop.

**On Linux/Mac:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**On Windows:**
- Download from: https://ollama.com/download
- Run the installer

---

### Step 3 — Download the Mistral model

```bash
ollama pull mistral
```

> ⚠️ This is ~4GB. Do on WiFi. After download, works fully offline.

**Alternative smaller models (if RAM is limited):**
```bash
ollama pull phi          # ~1.6GB, faster, less accurate
ollama pull gemma:2b     # ~1.4GB, good for 8GB RAM
```

> If using a different model, update `MODEL_NAME` in `src/llm.py`

---

### Step 4 — Add your PDF papers

Copy 3–10 research paper PDFs into the `data/` folder:

```
data/
├── attention_is_all_you_need.pdf
├── bert_paper.pdf
├── gpt2_paper.pdf
├── resnet_paper.pdf
└── yolo_paper.pdf
```

**Where to find free papers:**
- https://arxiv.org (search any ML topic)
- https://paperswithcode.com

---

## 🚀 Running the System

### Option A — One Command Setup (Recommended)

```bash
python setup_pipeline.py
```

This runs extract → chunk → embed automatically.

---

### Option B — Step by Step

```bash
# Step 1: Extract text from PDFs
python src/extract.py

# Step 2: Split into chunks
python src/chunk.py

# Step 3: Generate embeddings + FAISS index
python src/embed.py
```

---

### Start the System

**CLI mode (terminal):**
```bash
python src/main.py
```

**Web UI (Streamlit):**
```bash
# First, start Ollama in a separate terminal:
ollama serve

# Then run the web app:
streamlit run src/app.py
```
Open browser at: `http://localhost:8501`

**Single question mode:**
```bash
python src/main.py "What is the attention mechanism?"
```

**Batch test mode:**
```bash
python src/main.py --test
```

---

## 🧪 Sample Queries & Expected Output

### ✅ Valid Question (answer exists in papers)

**Input:**
```
What is the self-attention mechanism?
```

**Output:**
```
────────────────────────────────────────────────────────────
❓ Question: What is the self-attention mechanism?
────────────────────────────────────────────────────────────

💡 Answer:
Self-attention, also called intra-attention, is a mechanism that relates
different positions of a single sequence to compute a representation of
the same sequence. It allows the model to attend to all positions in the
input simultaneously and compute attention weights based on query-key
compatibility.

📚 Sources:
   [attention_is_all_you_need — attention_is_all_you_need_chunk_12] (score: 0.23)
   [attention_is_all_you_need — attention_is_all_you_need_chunk_8]  (score: 0.31)
────────────────────────────────────────────────────────────
```

---

### ❌ Invalid Question (answer not in papers)

**Input:**
```
What is the recipe for biryani?
```

**Output:**
```
────────────────────────────────────────────────────────────
❓ Question: What is the recipe for biryani?
────────────────────────────────────────────────────────────

💡 Answer:
No answer found. The question may be outside the scope of the loaded papers.

📚 Sources:
   No sources cited.
────────────────────────────────────────────────────────────
```

---

## 🔧 Tuning Parameters

| Parameter | File | Default | What it does |
|---|---|---|---|
| `CHUNK_SIZE` | chunk.py | 400 | Words per chunk |
| `CHUNK_OVERLAP` | chunk.py | 50 | Overlap between chunks |
| `TOP_K` | retrieve.py | 3 | How many chunks to retrieve |
| `SIMILARITY_THRESHOLD` | retrieve.py | 1.2 | Max L2 distance to accept |
| `temperature` | llm.py | 0.1 | LLM creativity (lower = more factual) |
| `MODEL_NAME` | llm.py | mistral | Which Ollama model to use |

---

## ❓ Troubleshooting

**"Cannot connect to Ollama"**
→ Run `ollama serve` in a separate terminal window

**"No PDF files found"**
→ Add PDFs to the `data/` folder

**"No answer found" for valid questions**
→ Lower `SIMILARITY_THRESHOLD` in retrieve.py (try 1.5)

**Very slow answers**
→ Switch to a smaller model: change `MODEL_NAME = "phi"` in llm.py

**Out of memory**
→ Reduce `batch_size` in embed.py from 32 to 16

---

## 📊 System Architecture

```
User Query
    │
    ▼
[Embedding Model]  ←── all-MiniLM-L6-v2
    │
    ▼
[FAISS Search]     ←── vector similarity
    │
    ▼
[Top-K Chunks]     ←── with paper + chunk ID
    │
    ▼
[Prompt Builder]   ←── strict grounding prompt
    │
    ▼
[Ollama/Mistral]   ←── local LLM
    │
    ▼
[Answer + Citations]
```

---

*Built as a Final Year BTech Project in Computer Science – Data Science*
