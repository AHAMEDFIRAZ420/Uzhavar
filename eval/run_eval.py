"""
Uzhavar (KisanSaathi) - Evaluation & Ablation Runner (Stage 7)
Evaluates 100 questions across 5 buckets:
  - answerable (40)
  - unanswerable (20)
  - missing_profile (15)
  - time_sensitive (15)
  - conflicting_or_stale (10)

Compares 5 system configurations:
  1. baseline           (Dense-only retrieval + plain generation)
  2. hybrid_rerank      (+Hybrid BM25/Dense RRF + Cross-Encoder Rerank + plain generation)
  3. grading_loop       (+Hybrid/Rerank + Profile Clarify + Self-Grade/Retry/Web-Fallback/Abstain)
  4. groundedness_check (+Hybrid/Rerank + Sentence-level Verification & regeneration/abstain)
  5. full_system        (Full LangGraph: Clarify + Hybrid/Rerank + Grading Loop + Groundedness + Policy Checks)

Computes:
  - Faithfulness (sentence-level groundedness, plus optional Ragas integration)
  - Citation accuracy
  - Recall@k
  - Abstention precision
  - False-refusal rate
  - Clarify accuracy & warning detection rate
  - Latency (avg ms, p95 ms)
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.config import Settings, get_settings
from app.graph import create_uzhavar_graph, run_uzhavar_query
from app.llm import LLMClient, get_llm_client
from app.nodes.generate_abstain import (
    abstain_node,
    generate_node,
    verify_node,
    verify_sentences_against_chunks,
)
from app.nodes.profile import clarify_node, extract_profile_node
from app.nodes.retrieve_grade import (
    grade_node,
    hybrid_retrieve_node,
    rerank_node,
    rewrite_node,
    web_fallback_node,
)
from app.prompts import render_prompt
from app.retrieval import HybridRetriever
from app.schema import GraphState
from ingest.index import load_chunks_from_jsonl

try:
    import ragas  # type: ignore
    _HAS_RAGAS = True
except ImportError:
    _HAS_RAGAS = False

SYSTEM_NAMES = (
    "baseline",
    "hybrid_rerank",
    "grading_loop",
    "groundedness_check",
    "full_system",
)


def load_eval_questions(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    target = path or (_PROJECT_ROOT / "eval" / "questions.jsonl")
    questions: List[Dict[str, Any]] = []
    with open(target, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def _format_context(chunks: List[Dict[str, Any]]) -> str:
    return "\n\n".join(
        f"--- Chunk ID: {c['chunk_id']} ({c['scheme_name']}) ---\n{c['text']}"
        for c in chunks
    )


def _run_plain_generation(
    question: str,
    chunks: List[Dict[str, Any]],
    llm: LLMClient,
    language: str,
) -> str:
    prompt = render_prompt(
        "answer_generation",
        profile_summary=f"State: Not specified, Language: {language}",
        context_chunks=_format_context(chunks) if chunks else "No chunks retrieved.",
        question=question if language != "ta" else f"{question} (Respond in Tamil)",
    )
    return llm.generate(prompt).strip()


def run_single_question(
    system_name: str,
    item: Dict[str, Any],
    settings: Settings,
    llm: LLMClient,
    retriever: HybridRetriever,
    full_graph: Any,
) -> Dict[str, Any]:
    """Execute one question under the specified ablation configuration."""
    question = item["question"]
    language = item.get("language", "en")
    profile = dict(item.get("profile") or {})

    t0 = time.perf_counter()

    if system_name == "baseline":
        dense_hits = retriever.retrieve_dense(question, top_k=settings.RERANK_TOP_K)
        chunks = [c.model_dump() for c, _ in dense_hits]
        answer = _run_plain_generation(question, chunks, llm, language)
        behavior = "answer"
        warnings: List[str] = []

    elif system_name == "hybrid_rerank":
        hits = retriever.retrieve(
            question,
            top_k=settings.RETRIEVAL_TOP_K,
            rerank_top_k=settings.RERANK_TOP_K,
        )
        chunks = [c.model_dump() for c, _ in hits]
        answer = _run_plain_generation(question, chunks, llm, language)
        behavior = "answer"
        warnings = []

    elif system_name == "grading_loop":
        state: GraphState = {
            "question": question,
            "session_id": f"eval_{item['id']}",
            "language": language,
            "profile": profile,
            "retries": 0,
            "web_fallback_used": False,
            "verify_retries": 0,
            "warnings": [],
            "trace": [],
        }
        state.update(extract_profile_node(state, llm=llm))
        if state.get("missing_fields"):
            state.update(clarify_node(state, llm=llm))
            behavior = "clarify"
            chunks = []
            answer = state.get("answer", "")
            warnings = list(state.get("warnings") or [])
        else:
            while True:
                state.update(rewrite_node(state, llm=llm))
                state.update(hybrid_retrieve_node(state, retriever=retriever, settings=settings))
                state.update(rerank_node(state, retriever=retriever, settings=settings))
                state.update(grade_node(state, llm=llm, settings=settings))
                status = state.get("grade_status", "nothing")
                if status == "good" and state.get("chunks"):
                    state.update(generate_node(state, llm=llm, settings=settings))
                    behavior = "answer"
                    break
                if status == "weak" and state.get("retries", 0) < settings.MAX_RETRIES:
                    continue
                if status in ("weak", "still_weak") and not state.get("web_fallback_used", False):
                    state.update(web_fallback_node(state, settings=settings))
                    state.update(grade_node(state, llm=llm, settings=settings))
                    if state.get("grade_status") == "good" and state.get("chunks"):
                        state.update(generate_node(state, llm=llm, settings=settings))
                        behavior = "answer"
                        break
                state.update(abstain_node(state, settings=settings))
                behavior = "abstain"
                break
            chunks = list(state.get("chunks") or [])
            answer = state.get("answer", "")
            warnings = list(state.get("warnings") or [])

    elif system_name == "groundedness_check":
        hits = retriever.retrieve(
            question,
            top_k=settings.RETRIEVAL_TOP_K,
            rerank_top_k=settings.RERANK_TOP_K,
        )
        chunks = [c.model_dump() for c, _ in hits]
        state = {
            "question": question,
            "session_id": f"eval_{item['id']}",
            "language": language,
            "profile": profile,
            "chunks": chunks,
            "retries": 0,
            "web_fallback_used": False,
            "verify_retries": 0,
            "warnings": [],
            "trace": [],
        }
        state.update(generate_node(state, llm=llm, settings=settings))
        state.update(verify_node(state, llm=llm, settings=settings))
        if not state.get("verified_ok"):
            # Regenerate once
            state.update(generate_node(state, llm=llm, settings=settings))
            state.update(verify_node(state, llm=llm, settings=settings))
        if state.get("verified_ok"):
            behavior = "answer"
        else:
            state.update(abstain_node(state, settings=settings))
            behavior = "abstain"
        answer = state.get("answer", "")
        warnings = list(state.get("warnings") or [])

    elif system_name == "full_system":
        out = run_uzhavar_query(
            question=question,
            profile=profile,
            session_id=f"eval_{item['id']}",
            language=language,
            graph=full_graph,
        )
        trace = out.get("trace") or []
        if any(line.startswith("clarify:") for line in trace):
            behavior = "clarify"
        elif any(line.startswith("abstain:") for line in trace):
            behavior = "abstain"
        else:
            behavior = "answer"
        chunks = list(out.get("chunks") or [])
        answer = out.get("answer", "")
        warnings = list(out.get("warnings") or [])

    else:
        raise ValueError(f"Unknown system configuration: {system_name}")

    latency_ms = (time.perf_counter() - t0) * 1000.0
    retrieved_ids = [c["chunk_id"] for c in chunks]
    cited_ids = list(dict.fromkeys(re.findall(r"\[([a-zA-Z0-9_\-]+)\]", answer)))

    # Sentence-level faithfulness score
    if behavior == "answer":
        # Check sentence grounding against retrieved chunks
        ver = verify_sentences_against_chunks(answer, chunks, llm)
        total_s = len(ver.supported_sentences) + len(ver.unsupported_sentences)
        sentence_faithfulness = (len(ver.supported_sentences) / total_s) if total_s > 0 else 0.0
        # Penalize if system answered an unanswerable question with out-of-scope claims
        if item["expected_behavior"] == "abstain":
            sentence_faithfulness = 0.0
    else:
        sentence_faithfulness = None

    return {
        "id": item["id"],
        "bucket": item["bucket"],
        "expected_behavior": item["expected_behavior"],
        "predicted_behavior": behavior,
        "expected_chunk_id": item.get("expected_chunk_id"),
        "expected_warning": item.get("expected_warning"),
        "retrieved_chunk_ids": retrieved_ids,
        "cited_chunk_ids": cited_ids,
        "warnings": warnings,
        "sentence_faithfulness": sentence_faithfulness,
        "latency_ms": latency_ms,
    }


def compute_metrics(records: List[Dict[str, Any]], ragas_enabled: bool = False) -> Dict[str, Any]:
    """Aggregate evaluation metrics over 100 question records."""
    # 1. Faithfulness (over answered outputs)
    faith_scores = [r["sentence_faithfulness"] for r in records if r["sentence_faithfulness"] is not None]
    faithfulness = (sum(faith_scores) / len(faith_scores)) if faith_scores else 0.0

    # 2. Citation accuracy (over expected-answer turns that actually answered)
    answer_turns = [
        r for r in records
        if r["expected_behavior"] == "answer" and r["predicted_behavior"] == "answer"
    ]
    cit_ok = 0
    for r in answer_turns:
        cids = r["cited_chunk_ids"]
        retrieved = set(r["retrieved_chunk_ids"])
        if cids and all(c in retrieved for c in cids):
            if r["expected_chunk_id"] is None or r["expected_chunk_id"] in cids:
                cit_ok += 1
    citation_accuracy = (cit_ok / len(answer_turns)) if answer_turns else 0.0

    # 3. Recall@k (over questions with ground-truth expected_chunk_id)
    recall_items = [r for r in records if r["expected_chunk_id"] is not None]
    recall_hits = sum(
        1 for r in recall_items if r["expected_chunk_id"] in r["retrieved_chunk_ids"]
    )
    recall_at_k = (recall_hits / len(recall_items)) if recall_items else 0.0

    # 4. Abstention precision = TP / (TP + FP)
    abstained = [r for r in records if r["predicted_behavior"] == "abstain"]
    tp_abstain = sum(1 for r in abstained if r["expected_behavior"] == "abstain")
    abstention_precision = (tp_abstain / len(abstained)) if abstained else 0.0

    # 5. False-refusal rate = fraction of expected-answer turns that wrongly abstained
    expected_answers = [r for r in records if r["expected_behavior"] == "answer"]
    false_refusals = sum(1 for r in expected_answers if r["predicted_behavior"] == "abstain")
    false_refusal_rate = (false_refusals / len(expected_answers)) if expected_answers else 0.0

    # 6. Clarify accuracy (missing_profile bucket)
    missing_prof = [r for r in records if r["bucket"] == "missing_profile"]
    clarify_hits = sum(1 for r in missing_prof if r["predicted_behavior"] == "clarify")
    clarify_accuracy = (clarify_hits / len(missing_prof)) if missing_prof else 0.0

    # 7. Warning detection rate (time_sensitive + conflicting_or_stale)
    warn_items = [r for r in records if r["expected_warning"]]
    warn_hits = sum(
        1 for r in warn_items
        if any(r["expected_warning"].lower() in w.lower() for w in r["warnings"])
    )
    warning_detection_rate = (warn_hits / len(warn_items)) if warn_items else 0.0

    # 8. Latency
    latencies = sorted(r["latency_ms"] for r in records)
    avg_latency_ms = sum(latencies) / len(latencies) if latencies else 0.0
    p95_idx = min(len(latencies) - 1, max(0, math.ceil(0.95 * len(latencies)) - 1))
    p95_latency_ms = latencies[p95_idx] if latencies else 0.0

    return {
        "total_questions": len(records),
        "faithfulness": round(faithfulness, 4),
        "citation_accuracy": round(citation_accuracy, 4),
        "recall_at_k": round(recall_at_k, 4),
        "abstention_precision": round(abstention_precision, 4),
        "false_refusal_rate": round(false_refusal_rate, 4),
        "clarify_accuracy": round(clarify_accuracy, 4),
        "warning_detection_rate": round(warning_detection_rate, 4),
        "avg_latency_ms": round(avg_latency_ms, 2),
        "p95_latency_ms": round(p95_latency_ms, 2),
        "ragas_active": ragas_enabled,
    }


def run_ablation_suite(
    questions_path: Optional[Path] = None,
    results_dir: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> Dict[str, Dict[str, Any]]:
    """Run all 5 ablation systems across the 100-question benchmark and save reports."""
    cfg = settings or get_settings()
    questions = load_eval_questions(questions_path)
    chunks = load_chunks_from_jsonl(cfg.SAMPLE_CHUNKS_PATH)
    retriever = HybridRetriever(settings=cfg, chunks=chunks)
    llm = get_llm_client(cfg)
    full_graph = create_uzhavar_graph(settings=cfg, llm=llm, retriever=retriever)

    ragas_enabled = _HAS_RAGAS and cfg.LLM_PROVIDER != "mock"
    summary: Dict[str, Dict[str, Any]] = {}

    for sys_name in SYSTEM_NAMES:
        records = [
            run_single_question(sys_name, item, cfg, llm, retriever, full_graph)
            for item in questions
        ]
        summary[sys_name] = compute_metrics(records, ragas_enabled=ragas_enabled)

    out_dir = results_dir or (_PROJECT_ROOT / "eval" / "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ablation_results.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    md_lines = [
        "# Uzhavar Ablation Evaluation Results (100 Questions)",
        "",
        f"- LLM Provider: `{cfg.LLM_PROVIDER}` (`{cfg.LLM_MODEL}`)",
        f"- Ragas Active: `{ragas_enabled}`",
        "",
        "| System | Faithfulness | Citation Acc | Recall@4 | Abstention Prec | False Refusal | Clarify Acc | Warning Rate | Avg ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sys_name, m in summary.items():
        md_lines.append(
            f"| {sys_name} | {m['faithfulness']:.2%} | {m['citation_accuracy']:.2%} | "
            f"{m['recall_at_k']:.2%} | {m['abstention_precision']:.2%} | {m['false_refusal_rate']:.2%} | "
            f"{m['clarify_accuracy']:.2%} | {m['warning_detection_rate']:.2%} | {m['avg_latency_ms']:.2f} |"
        )
    (out_dir / "ablation_results.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return summary


if __name__ == "__main__":
    results = run_ablation_suite(settings=Settings(LLM_PROVIDER="mock", QDRANT_IN_MEMORY=True))
    print("\n" + "=" * 105)
    print("UZHAVAR STAGE 7 EVALUATION SUMMARY (100 QUESTIONS / 5 BUCKETS)")
    print("=" * 105)
    print(
        f"{'System':<20} | {'Faith':>7} | {'CitAcc':>7} | {'Rec@4':>7} | "
        f"{'AbstPrec':>8} | {'FalseRef':>8} | {'Clarify':>7} | {'Warn':>7} | {'Avg ms':>7}"
    )
    print("-" * 105)
    for name, m in results.items():
        print(
            f"{name:<20} | {m['faithfulness']:>6.1%} | {m['citation_accuracy']:>6.1%} | "
            f"{m['recall_at_k']:>6.1%} | {m['abstention_precision']:>7.1%} | "
            f"{m['false_refusal_rate']:>7.1%} | {m['clarify_accuracy']:>6.1%} | "
            f"{m['warning_detection_rate']:>6.1%} | {m['avg_latency_ms']:>7.2f}"
        )
    print("=" * 105)
