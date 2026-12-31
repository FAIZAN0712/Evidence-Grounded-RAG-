# ============================================================
# FILE: benchmark.py
# PURPOSE: Evaluation harness for RAG system
#          Tests retrieval accuracy, answer quality, latency
# ============================================================

import json
import time
from typing import List, Dict
import requests

API_URL = "http://localhost:8000"

# Test questions: mix of in-domain (answerable) and out-of-domain
TEST_QUESTIONS = [
    # ─── IN-DOMAIN (should find relevant chunks) ───
    {
        "question": "What is the self-attention mechanism?",
        "type": "in-domain",
        "expected_keywords": ["attention", "mechanism", "query", "key", "value"]
    },
    {
        "question": "How does the transformer encoder work?",
        "type": "in-domain",
        "expected_keywords": ["transformer", "encoder", "layer", "attention"]
    },
    {
        "question": "What is BERT and how was it pre-trained?",
        "type": "in-domain",
        "expected_keywords": ["BERT", "pre-training", "masked", "language"]
    },
    {
        "question": "Explain the concept of embeddings in NLP.",
        "type": "in-domain",
        "expected_keywords": ["embedding", "vector", "representation"]
    },
    {
        "question": "What is gradient descent?",
        "type": "in-domain",
        "expected_keywords": ["gradient", "descent", "optimization"]
    },
    
    # ─── OUT-OF-DOMAIN (should say "no answer found") ───
    {
        "question": "What is the recipe for biryani?",
        "type": "out-of-domain",
        "expected_answer": "No answer found"
    },
    {
        "question": "Who won the cricket world cup 2023?",
        "type": "out-of-domain",
        "expected_answer": "No answer found"
    },
    {
        "question": "What is the capital of France?",
        "type": "out-of-domain",
        "expected_answer": "No answer found"
    },
]

def calculate_bleu_score(answer: str, expected_keywords: List[str]) -> float:
    """
    Simplified BLEU-like score: how many expected keywords appear in answer?
    Range: 0-1 (1 = all keywords found)
    """
    if not expected_keywords:
        return 1.0
    
    answer_lower = answer.lower()
    found = sum(1 for keyword in expected_keywords if keyword.lower() in answer_lower)
    return found / len(expected_keywords)

def calculate_token_overlap(answer: str, expected_keywords: List[str]) -> float:
    """
    Token-level overlap: percentage of answer tokens that match keywords
    """
    if not expected_keywords:
        return 1.0
    
    answer_tokens = set(answer.lower().split())
    keyword_tokens = set(" ".join(expected_keywords).lower().split())
    
    if not keyword_tokens:
        return 1.0
    
    overlap = len(answer_tokens & keyword_tokens)
    return overlap / len(keyword_tokens)

def run_benchmark():
    """Run full benchmark suite"""
    print("\n" + "="*70)
    print("🧪 RAG SYSTEM BENCHMARK")
    print("="*70 + "\n")
    
    results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_questions": len(TEST_QUESTIONS),
        "tests": [],
        "metrics": {}
    }
    
    retrieval_times = []
    generation_times = []
    in_domain_bleu_scores = []
    in_domain_token_overlaps = []
    out_of_domain_correct = 0
    
    for i, test in enumerate(TEST_QUESTIONS, 1):
        question = test["question"]
        test_type = test["type"]
        
        print(f"[{i}/{len(TEST_QUESTIONS)}] {test_type.upper()}: {question[:50]}...")
        
        try:
            t0 = time.perf_counter()
            
            response = requests.post(
                f"{API_URL}/query",
                json={"question": question, "top_k": 5},
                timeout=120
            )
            
            t1 = time.perf_counter()
            
            if response.status_code == 200:
                data = response.json()
                answer = data["answer"]
                sources = data["sources"]
                retrieval_time = data["retrieval_time_ms"]
                generation_time = data["generation_time_ms"]
                
                retrieval_times.append(retrieval_time)
                generation_times.append(generation_time)
                
                # Evaluate based on test type
                if test_type == "in-domain":
                    expected_keywords = test.get("expected_keywords", [])
                    bleu = calculate_bleu_score(answer, expected_keywords)
                    token_overlap = calculate_token_overlap(answer, expected_keywords)
                    
                    in_domain_bleu_scores.append(bleu)
                    in_domain_token_overlaps.append(token_overlap)
                    
                    print(f"  ✓ Answer length: {len(answer)} chars")
                    print(f"  ✓ Sources retrieved: {len(sources)}")
                    print(f"  ✓ Keyword BLEU: {bleu:.2%}")
                    print(f"  ✓ Token overlap: {token_overlap:.2%}")
                
                elif test_type == "out-of-domain":
                    if "No answer found" in answer or "no answer" in answer.lower():
                        out_of_domain_correct += 1
                        print(f"  ✓ Correctly returned 'No answer found'")
                    else:
                        print(f"  ✗ Should have returned 'No answer found', got: {answer[:50]}...")
                
                results["tests"].append({
                    "question": question,
                    "type": test_type,
                    "answer": answer[:200],  # First 200 chars
                    "sources": len(sources),
                    "retrieval_time_ms": retrieval_time,
                    "generation_time_ms": generation_time,
                    "bleu_score": in_domain_bleu_scores[-1] if test_type == "in-domain" else None,
                })
                
            else:
                print(f"  ✗ API Error: {response.status_code}")
                results["tests"].append({
                    "question": question,
                    "error": response.json()
                })
                
        except requests.exceptions.Timeout:
            print(f"  ✗ Timeout (>120s)")
            results["tests"].append({"question": question, "error": "Timeout"})
        except Exception as e:
            print(f"  ✗ Exception: {str(e)}")
            results["tests"].append({"question": question, "error": str(e)})
        
        print()
    
    # Calculate aggregate metrics
    if retrieval_times:
        results["metrics"]["avg_retrieval_time_ms"] = round(sum(retrieval_times) / len(retrieval_times), 2)
        results["metrics"]["max_retrieval_time_ms"] = max(retrieval_times)
        results["metrics"]["min_retrieval_time_ms"] = min(retrieval_times)
    
    if generation_times:
        results["metrics"]["avg_generation_time_ms"] = round(sum(generation_times) / len(generation_times), 2)
        results["metrics"]["max_generation_time_ms"] = max(generation_times)
        results["metrics"]["min_generation_time_ms"] = min(generation_times)
    
    if in_domain_bleu_scores:
        results["metrics"]["avg_bleu_score"] = round(sum(in_domain_bleu_scores) / len(in_domain_bleu_scores), 2)
        results["metrics"]["bleu_score_range"] = [min(in_domain_bleu_scores), max(in_domain_bleu_scores)]
    
    if in_domain_token_overlaps:
        results["metrics"]["avg_token_overlap"] = round(sum(in_domain_token_overlaps) / len(in_domain_token_overlaps), 2)
    
    in_domain_count = sum(1 for t in TEST_QUESTIONS if t["type"] == "in-domain")
    results["metrics"]["out_of_domain_accuracy"] = round(out_of_domain_correct / (len(TEST_QUESTIONS) - in_domain_count), 2) if (len(TEST_QUESTIONS) - in_domain_count) > 0 else 1.0
    
    # Print summary
    print("="*70)
    print("📊 BENCHMARK RESULTS")
    print("="*70)
    print(f"Timestamp: {results['timestamp']}")
    print(f"Total questions tested: {len(TEST_QUESTIONS)}")
    print()
    
    print("⏱️  LATENCY:")
    print(f"  Retrieval (avg): {results['metrics'].get('avg_retrieval_time_ms', 0):.2f}ms")
    print(f"  Generation (avg): {results['metrics'].get('avg_generation_time_ms', 0):.2f}ms")
    print(f"  Total per query: {results['metrics'].get('avg_retrieval_time_ms', 0) + results['metrics'].get('avg_generation_time_ms', 0):.2f}ms")
    print()
    
    print("📈 QUALITY:")
    print(f"  Keyword BLEU (in-domain): {results['metrics'].get('avg_bleu_score', 0):.2%}")
    print(f"  Token overlap (in-domain): {results['metrics'].get('avg_token_overlap', 0):.2%}")
    print(f"  Out-of-domain accuracy: {results['metrics'].get('out_of_domain_accuracy', 0):.2%}")
    print()
    
    # Save results to markdown
    save_benchmark_report(results)
    
    return results

def save_benchmark_report(results: Dict):
    """Save results as markdown report"""
    report = f"""# RAG System Benchmark Report

**Generated:** {results['timestamp']}

## Summary
- Total questions tested: {results['total_questions']}
- Tests completed: {len(results['tests'])}

## Performance Metrics

### Latency
- **Average retrieval time:** {results['metrics'].get('avg_retrieval_time_ms', 0):.2f}ms
- **Average generation time:** {results['metrics'].get('avg_generation_time_ms', 0):.2f}ms
- **Average total time:** {results['metrics'].get('avg_retrieval_time_ms', 0) + results['metrics'].get('avg_generation_time_ms', 0):.2f}ms

### Quality Metrics
- **Keyword BLEU Score (in-domain):** {results['metrics'].get('avg_bleu_score', 0):.2%}
- **Token Overlap (in-domain):** {results['metrics'].get('avg_token_overlap', 0):.2%}
- **Out-of-domain Accuracy:** {results['metrics'].get('out_of_domain_accuracy', 0):.2%}

## Detailed Results

"""
    
    for i, test in enumerate(results['tests'], 1):
        report += f"### Test {i}: {test.get('question', 'N/A')}\n"
        if 'error' in test:
            report += f"❌ Error: {test['error']}\n\n"
        else:
            report += f"- **Type:** {test.get('type', 'N/A')}\n"
            report += f"- **Sources found:** {test.get('sources', 0)}\n"
            report += f"- **Retrieval time:** {test.get('retrieval_time_ms', 0):.2f}ms\n"
            report += f"- **Generation time:** {test.get('generation_time_ms', 0):.2f}ms\n"
            if test.get('bleu_score') is not None:
                report += f"- **BLEU score:** {test['bleu_score']:.2%}\n"
            report += f"- **Answer preview:** {test.get('answer', 'N/A')[:100]}...\n\n"
    
    report += f"""
## Interpretation

- **Latency:** Lower is better. Ideal <5s total for real-world use.
- **BLEU Score:** Higher is better (0-1). >0.7 = good keyword coverage.
- **Token Overlap:** Higher is better. Shows semantic relevance.
- **Out-of-domain Accuracy:** Higher is better. Should reject irrelevant questions.

---
Generated by RAG Benchmark Suite
"""
    
    with open("benchmark_report.md", "w") as f:
        f.write(report)
    
    print("📄 Report saved: benchmark_report.md")

if __name__ == "__main__":
    try:
        run_benchmark()
    except Exception as e:
        print(f"\n❌ Benchmark failed: {e}")
        print("\nMake sure:")
        print("1. FastAPI server is running: python -m uvicorn src.api:app --reload --port 8000")
        print("2. Ollama is running: ollama serve")
        print("3. FAISS index exists: run setup_pipeline.py first")
        