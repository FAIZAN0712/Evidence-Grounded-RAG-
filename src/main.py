# ============================================================
# FILE: src/main.py
# PURPOSE: Main CLI interface for the RAG Question Answering system
#          Ties together retrieval + LLM + citation output
# ============================================================

import sys
import os

# Add parent folder to path so imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.retrieve import retrieve, format_retrieved_chunks
from src.llm import ask_llm

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
TOP_K = 5           # How many chunks to retrieve
SHOW_SCORES = True   # Show similarity scores in output


def format_final_output(question, answer, results):
    """
    Formats the final answer with citations in a clean, readable format.

    Output structure:
    ─────────────────────────────────
    ❓ Question: ...
    ─────────────────────────────────
    💡 Answer:
    <generated answer>

    📚 Sources:
    [paper_name - chunk_id] (score: 0.34)
    ─────────────────────────────────
    """
    separator = "─" * 60

    output = f"""
{separator}
❓ Question: {question}
{separator}

💡 Answer:
{answer}

📚 Sources:"""

    if results:
        for r in results:
            score_str = f" (similarity score: {r['score']})" if SHOW_SCORES else ""
            output += f"\n   [{r['paper_name']} — {r['chunk_id']}]{score_str}"
    else:
        output += "\n   No sources cited."

    output += f"\n{separator}\n"
    return output


def answer_question(question):
    """
    Full RAG pipeline for a single question:
    1. Retrieve relevant chunks
    2. Check if any relevant chunks exist
    3. Build context from chunks
    4. Ask LLM
    5. Format and return output
    """
    print(f"\n🔍 Searching knowledge base for: '{question}'")

    # Step 1: Retrieve top-k relevant chunks
    results = retrieve(question, top_k=TOP_K)

    # Step 2: No relevant chunks found → return "No answer found"
    if not results:
        output = format_final_output(
            question=question,
            answer="No answer found. The question may be outside the scope of the loaded papers.",
            results=[]
        )
        print(output)
        return

    # Step 3: Build context string from retrieved chunks
    context = format_retrieved_chunks(results)

    # Step 4: Ask the local LLM
    answer = ask_llm(question, context)

    # Step 5: If LLM also says no answer → keep it
    # Otherwise show the grounded answer with citations
    output = format_final_output(question, answer, results)
    print(output)


def run_interactive_cli():
    """
    Interactive command-line loop.
    User can type questions and get answers.
    Type 'quit' or 'exit' to stop.
    """
    print("""
╔══════════════════════════════════════════════════════════╗
║   Evidence-Grounded RAG for Scientific Literature QA    ║
║   Powered by: FAISS + sentence-transformers + Ollama    ║
╚══════════════════════════════════════════════════════════╝

ℹ️  Type your question and press Enter.
ℹ️  Type 'quit' or 'exit' to stop.
ℹ️  Type 'help' to see sample questions.
""")

    sample_questions = [
        "What is the attention mechanism in transformers?",
        "How does BERT handle pre-training?",
        "What is gradient descent used for?",
        "What is the capital of France?",   # Out-of-domain test
        "Who won the cricket world cup?",    # Out-of-domain test
    ]

    while True:
        try:
            question = input("📝 Your Question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n👋 Exiting. Goodbye!")
            break

        if not question:
            print("   ⚠️  Please enter a question.\n")
            continue

        if question.lower() in ["quit", "exit", "q"]:
            print("\n👋 Exiting. Goodbye!")
            break

        if question.lower() == "help":
            print("\n📖 Sample questions you can try:\n")
            for i, q in enumerate(sample_questions, 1):
                print(f"   {i}. {q}")
            print()
            continue

        # Process the question
        answer_question(question)


def run_batch_test():
    """
    Run a set of test questions automatically.
    Useful for evaluating the system without manual input.
    """
    test_questions = [
        # --- Valid questions (should find answers in ML papers) ---
        "What is the self-attention mechanism?",
        "How does the transformer encoder work?",
        "What is BERT and how was it pre-trained?",
        "Explain the concept of embeddings in NLP.",

        # --- Invalid / out-of-domain questions (should return "No answer found") ---
        "What is the recipe for biryani?",
        "Who is the president of India?",
        "What is the speed of light?",
    ]

    print("\n" + "═" * 60)
    print("🧪 RUNNING BATCH TEST")
    print("═" * 60)

    for q in test_questions:
        answer_question(q)
        print()  # spacing


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # Check for command-line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == "--test":
            # Run batch test: python src/main.py --test
            run_batch_test()
        else:
            # Single question mode: python src/main.py "What is attention?"
            question = " ".join(sys.argv[1:])
            answer_question(question)
    else:
        # Default: interactive CLI mode
        run_interactive_cli()
