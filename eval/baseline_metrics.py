"""
Uzhavar (KisanSaathi) - Baseline Metrics Reporting Script
Evaluates Baseline RAG pipeline across test questions covering PM-KISAN, PMFBY, KCC,
Soil Health Card, and Tamil Nadu state schemes in English and Tamil.

Computes:
1. Recall@1, Recall@3, Recall@4
2. Mean Reciprocal Rank (MRR)
3. Citation Accuracy (% of answers citing retrieved chunk IDs)
4. Latency breakdown (Retrieval ms, Generation ms, Total ms)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.config import get_settings
from app.retrieval import BaselineRAG, HybridRetriever

# Benchmark evaluation dataset with ground-truth relevant chunk IDs
BENCHMARK_QUERIES: List[Dict[str, Any]] = [
    {
        "id": "q1",
        "question": "What is the annual financial benefit under PM-KISAN?",
        "scheme": "PM-KISAN",
        "expected_chunk_id": "pmkisan_benefits_001",
        "language": "en"
    },
    {
        "id": "q2",
        "question": "Who is excluded from PM-KISAN benefits due to income tax or government employment?",
        "scheme": "PM-KISAN",
        "expected_chunk_id": "pmkisan_exclusions_001",
        "language": "en"
    },
    {
        "id": "q3",
        "question": "What documents are required to apply for PM-KISAN?",
        "scheme": "PM-KISAN",
        "expected_chunk_id": "pmkisan_documents_001",
        "language": "en"
    },
    {
        "id": "q4",
        "question": "What was the cutoff deadline for Kharif 2024 PMFBY crop insurance?",
        "scheme": "PMFBY",
        "expected_chunk_id": "pmfby_deadlines_001",
        "language": "en"
    },
    {
        "id": "q5",
        "question": "What risks and losses are excluded from PMFBY crop insurance coverage?",
        "scheme": "PMFBY",
        "expected_chunk_id": "pmfby_exclusions_001",
        "language": "en"
    },
    {
        "id": "q6",
        "question": "What are the interest rates, subvention, and credit limits under Kisan Credit Card?",
        "scheme": "Kisan Credit Card",
        "expected_chunk_id": "kcc_benefits_001",
        "language": "en"
    },
    {
        "id": "q7",
        "question": "How often are Soil Health Cards issued and how many nutrients are tested?",
        "scheme": "Soil Health Card",
        "expected_chunk_id": "shc_benefits_001",
        "language": "en"
    },
    {
        "id": "q8",
        "question": "Who is eligible for Kalaignarin All Village Integrated Agriculture Development Programme in Tamil Nadu?",
        "scheme": "KAVIADP",
        "expected_chunk_id": "tn_kaviadp_eligibility_001",
        "language": "en"
    },
    {
        "id": "q9",
        "question": "What subsidies for paddy seeds and fertilizers are provided under Kuruvai Cultivation Package Scheme?",
        "scheme": "Kuruvai Cultivation Package",
        "expected_chunk_id": "tn_kuruvai_benefits_001",
        "language": "en"
    },
    {
        "id": "q10",
        "question": "பிஎம் கிசான் திட்டத்தின் பலன்கள் என்ன? எவ்வளவு பணம் கிடைக்கும்?",
        "scheme": "PM-KISAN",
        "expected_chunk_id": "pmkisan_benefits_001",
        "language": "ta"
    }
]


def run_baseline_evaluation() -> Dict[str, Any]:
    settings = get_settings()
    rag = BaselineRAG(settings=settings)

    print("\n" + "=" * 80)
    print("🌾 UZHAVAR BASELINE RAG EVALUATION REPORT")
    print("=" * 80)
    print(f"Embedding Model: {settings.EMBEDDING_MODEL}")
    print(f"Reranker Model:  {settings.RERANKER_MODEL}")
    print(f"LLM Provider:    {settings.LLM_PROVIDER} ({settings.LLM_MODEL})")
    print(f"RRF k-constant:  {settings.RRF_K}")
    print(f"Retrieval Top-K: {settings.RETRIEVAL_TOP_K} | Rerank Top-K: {settings.RERANK_TOP_K}")
    print("-" * 80)

    total_queries = len(BENCHMARK_QUERIES)
    recall_at_1_count = 0
    recall_at_3_count = 0
    recall_at_4_count = 0
    reciprocal_ranks: List[float] = []
    valid_citation_count = 0

    retrieval_times: List[float] = []
    generation_times: List[float] = []
    total_times: List[float] = []

    print(f"{'ID':<4} | {'Lang':<4} | {'Expected Chunk':<26} | {'Rank':<4} | {'Cit. OK':<7} | {'Total ms':<8} | Question")
    print("-" * 80)

    for item in BENCHMARK_QUERIES:
        q_id = item["id"]
        q_text = item["question"]
        expected_cid = item["expected_chunk_id"]
        lang = item["language"]

        # Run pipeline
        res = rag.answer_question(q_text)
        retrieved_cids = [c.chunk_id for c in res["chunks"]]
        citations = res["citations"]
        metrics = res["metrics"]

        # Calculate rank of expected chunk
        rank = -1
        if expected_cid in retrieved_cids:
            rank = retrieved_cids.index(expected_cid) + 1

        # Recall metrics
        if rank == 1:
            recall_at_1_count += 1
        if 1 <= rank <= 3:
            recall_at_3_count += 1
        if 1 <= rank <= 4:
            recall_at_4_count += 1

        # MRR
        rr = 1.0 / rank if rank > 0 else 0.0
        reciprocal_ranks.append(rr)

        # Citation validation
        citation_valid = any(cit in retrieved_cids for cit in citations)
        if citation_valid:
            valid_citation_count += 1

        # Latencies
        retrieval_times.append(metrics["retrieval_ms"])
        generation_times.append(metrics["generation_ms"])
        total_times.append(metrics["total_ms"])

        rank_display = str(rank) if rank > 0 else "MISS"
        cit_display = "YES" if citation_valid else "NO"
        snippet = (q_text[:30] + "...") if len(q_text) > 30 else q_text

        print(
            f"{q_id:<4} | {lang:<4} | {expected_cid:<26} | {rank_display:<4} | "
            f"{cit_display:<7} | {metrics['total_ms']:<8.1f} | {snippet}"
        )

    recall_at_1 = recall_at_1_count / total_queries
    recall_at_3 = recall_at_3_count / total_queries
    recall_at_4 = recall_at_4_count / total_queries
    mrr = sum(reciprocal_ranks) / total_queries
    citation_accuracy = valid_citation_count / total_queries

    avg_retrieval_ms = sum(retrieval_times) / total_queries
    avg_gen_ms = sum(generation_times) / total_queries
    avg_total_ms = sum(total_times) / total_queries

    print("-" * 80)
    print("📊 BASELINE METRICS SUMMARY")
    print("-" * 80)
    print(f" Total Evaluated Queries: {total_queries}")
    print(f" Retrieval Recall@1:     {recall_at_1:.2%}")
    print(f" Retrieval Recall@3:     {recall_at_3:.2%}")
    print(f" Retrieval Recall@4:     {recall_at_4:.2%}")
    print(f" Mean Reciprocal Rank:   {mrr:.4f}")
    print(f" Citation Accuracy:      {citation_accuracy:.2%}")
    print(f" Avg Retrieval Latency:  {avg_retrieval_ms:.2f} ms")
    print(f" Avg Generation Latency: {avg_gen_ms:.2f} ms")
    print(f" Avg Total E2E Latency:  {avg_total_ms:.2f} ms")
    print("=" * 80 + "\n")

    return {
        "recall_at_1": recall_at_1,
        "recall_at_3": recall_at_3,
        "recall_at_4": recall_at_4,
        "mrr": mrr,
        "citation_accuracy": citation_accuracy,
        "avg_retrieval_ms": avg_retrieval_ms,
        "avg_generation_ms": avg_gen_ms,
        "avg_total_ms": avg_total_ms,
    }


if __name__ == "__main__":
    run_baseline_evaluation()
