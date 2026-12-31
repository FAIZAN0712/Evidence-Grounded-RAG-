# ============================================================
# FILE: src/app.py
# PURPOSE: Streamlit Web UI for the RAG QA System
#          Run with: streamlit run src/app.py
# ============================================================

import streamlit as st
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.retrieve import retrieve, format_retrieved_chunks
from src.llm import ask_llm

# Initialize question history
if "history" not in st.session_state:
    st.session_state["history"] = []
# ─────────────────────────────────────────────
# PAGE CONFIGURATION
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Scientific QA",
    page_icon="🔬",
    layout="wide"
)

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.title("🔬 Evidence-Grounded Scientific Literature QA")
st.markdown("""
**Final Year Project** | RAG System powered by FAISS + sentence-transformers + Ollama (Mistral)

> Answers are grounded in your uploaded research papers. No external knowledge used.
""")

st.divider()

# ─────────────────────────────────────────────
# SIDEBAR — System Info
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ System Info")
    st.markdown("""
    **Stack:**
    - 🧠 Embeddings: `all-MiniLM-L6-v2`
    - 📦 Vector DB: `FAISS`
    - 🤖 LLM: `Mistral` (via Ollama)
    - 📄 PDF Parser: `PyMuPDF`

    **Mode:** Fully Offline (Local)
    """)

    st.divider()

    top_k = st.slider("Top-K Chunks to Retrieve", 1, 5, 3)
    show_chunks = st.checkbox("Show Retrieved Chunks", value=True)
    show_scores = st.checkbox("Show Similarity Scores", value=True)

    st.divider()
    st.markdown("**Sample Questions:**")
    sample_qs = [
        "What is the attention mechanism?",
        "How does BERT handle pre-training?",
        "Explain transformer encoder layers.",
        "What is gradient descent?",
    ]
    for q in sample_qs:
        if st.button(f"💬 {q[:35]}...", key=q):
            st.session_state["prefill_question"] = q
            st.divider()
st.markdown("### 🕘 Question History")

if st.session_state["history"]:
    # Show last 5 questions (latest first)
    for i, q in enumerate(reversed(st.session_state["history"][-5:])):
        if st.button(f"📝 {q[:30]}...", key=f"history_{i}"):
            st.session_state["prefill_question"] = q
else:
    st.caption("No history yet.")

# ─────────────────────────────────────────────
# MAIN INTERFACE
# ─────────────────────────────────────────────
col1, col2 = st.columns([3, 1])

with col1:
    # Pre-fill if a sample question was clicked
    default_q = st.session_state.get("prefill_question", "")
    question = st.text_input(
        "❓ Enter your question:",
        value=default_q,
        placeholder="e.g., What is the self-attention mechanism in transformers?"
    )

with col2:
    st.write("")
    st.write("")
    search_btn = st.button("🔍 Search & Answer", type="primary", use_container_width=True)

# ─────────────────────────────────────────────
# PROCESSING
# ─────────────────────────────────────────────
if search_btn and question.strip():

    # Save question to history (avoid duplicates)
    if question not in st.session_state["history"]:
        st.session_state["history"].append(question)

    # Clear prefill after use
    st.session_state["prefill_question"] = ""

    with st.spinner("🔍 Retrieving relevant chunks from papers..."):
        results = retrieve(question.strip(), top_k=top_k)

    # ── No Results ──
    if not results:
        st.error("❌ **No answer found.**")
        st.info("The question may be outside the scope of the loaded research papers.")

    else:
        # ── Retrieved Chunks (optional display) ──
        if show_chunks:
            with st.expander(f"📄 Retrieved {len(results)} relevant chunk(s)", expanded=False):
                for i, r in enumerate(results):
                    score_label = f" | Score: `{r['score']}`" if show_scores else ""
                    st.markdown(f"**Source {i+1}:** `{r['paper_name']}`{score_label}")
                    st.caption(f"Chunk ID: {r['chunk_id']}")
                    st.text(r["text"][:500] + "..." if len(r["text"]) > 500 else r["text"])
                    st.divider()

        # ── LLM Answer ──
        context = format_retrieved_chunks(results)

        with st.spinner("🤖 Generating answer with Mistral (may take 10–60 seconds)..."):
            answer = ask_llm(question.strip(), context)

        # Display Answer
        st.subheader("💡 Answer")
        st.success(answer)

        # Display Citations
        st.subheader("📚 Sources")
        for r in results:
            score_str = f" *(similarity score: {r['score']})*" if show_scores else ""
            st.markdown(f"- **{r['paper_name']}** — `{r['chunk_id']}`{score_str}")

elif search_btn and not question.strip():
    st.warning("⚠️ Please enter a question first.")

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.divider()
st.caption("🔒 Fully offline system | No data sent to external servers | Built for BTech Final Year Project")
