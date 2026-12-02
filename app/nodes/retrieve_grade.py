"""
Query rewrite, hybrid retrieval, cross-encoder reranking, grading, and
trusted .gov.in / .nic.in web fallback nodes.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from app.config import Settings
from app.llm import LLMClient
from app.prompts import render_prompt
from app.retrieval import HybridRetriever
from app.schema import ChunkSchema, GradeResult, GraphState
from ingest.chunk import create_section_chunks
from ingest.fetch import fetch_document, is_trusted_gov_domain
from ingest.parse import parse_document

logger = logging.getLogger(__name__)

# Curated official .gov.in / .nic.in URLs for bounded web fallback
OFFICIAL_PORTAL_URLS: Dict[str, str] = {
    "pm-kisan": "https://pmkisan.gov.in/sample_pm_kisan_guidelines.html",
    "kcc": "https://agricoop.nic.in/sample_kcc_guidelines.html",
    "pmfby": "https://pmfby.gov.in",
    "soil health": "https://soilhealth.dac.gov.in",
    "tamil nadu": "https://tn.gov.in/agriculture",
}


def _summarize_profile_safe(profile: Dict[str, Any]) -> str:
    """Create a minimal non-PII query hint string from profile."""
    parts: List[str] = []
    if profile.get("state"):
        parts.append(f"state={profile['state']}")
    if profile.get("season"):
        parts.append(f"season={profile['season']}")
    if profile.get("crop_name"):
        parts.append(f"crop={profile['crop_name']}")
    return ", ".join(parts) if parts else "general farmer"


def rewrite_node(state: GraphState, llm: LLMClient) -> Dict[str, Any]:
    """
    Rewrite user question for hybrid BM25 + dense retrieval.
    Increments retry counter when re-entered after a weak grade.
    """
    question = state.get("question", "")
    profile = state.get("profile") or {}
    retries = state.get("retries", 0)
    is_retry = state.get("grade_status") == "weak"

    if is_retry:
        retries += 1

    prompt = render_prompt(
        "query_rewrite",
        profile_summary=_summarize_profile_safe(profile),
        question=question if not is_retry else f"{question} (retry #{retries}: broaden official scheme terms)",
    )

    try:
        rewritten = llm.generate(prompt).strip()
        if not rewritten:
            rewritten = question
    except Exception:
        rewritten = question

    trace = list(state.get("trace") or [])
    mode = f"retry #{retries}" if is_retry else "initial"
    trace.append(f"rewrite ({mode}): '{rewritten[:80]}'")

    return {
        "rewritten_query": rewritten,
        "retries": retries,
        "trace": trace,
    }


def hybrid_retrieve_node(
    state: GraphState,
    retriever: HybridRetriever,
    settings: Settings,
) -> Dict[str, Any]:
    """
    Execute hybrid dense (Qdrant) + sparse (BM25) search merged via RRF.
    """
    query = state.get("rewritten_query") or state.get("question", "")
    top_k = settings.RETRIEVAL_TOP_K

    dense_hits = retriever.retrieve_dense(query, top_k=top_k)
    sparse_hits = retriever.retrieve_sparse(query, top_k=top_k)

    from app.retrieval import reciprocal_rank_fusion
    fused = reciprocal_rank_fusion([dense_hits, sparse_hits], k=settings.RRF_K)
    candidate_dicts = [
        {**chunk.model_dump(), "_rrf_score": round(score, 5)}
        for chunk, score in fused[:top_k]
    ]

    trace = list(state.get("trace") or [])
    trace.append(
        f"hybrid_retrieve: dense={len(dense_hits)}, sparse={len(sparse_hits)}, "
        f"rrf_candidates={len(candidate_dicts)}"
    )

    return {
        "chunks": candidate_dicts,
        "trace": trace,
    }


def rerank_node(
    state: GraphState,
    retriever: HybridRetriever,
    settings: Settings,
) -> Dict[str, Any]:
    """
    Rerank candidate chunks using the cross-encoder reranker.
    """
    query = state.get("rewritten_query") or state.get("question", "")
    raw_chunks = state.get("chunks") or []
    candidate_models = [
        ChunkSchema.model_validate({k: v for k, v in c.items() if not k.startswith("_")})
        for c in raw_chunks
    ]

    reranked = retriever.reranker.rerank(query, candidate_models, top_k=settings.RERANK_TOP_K)
    reranked_dicts = [
        {**chunk.model_dump(), "_rerank_score": round(score, 4)}
        for chunk, score in reranked
    ]

    trace = list(state.get("trace") or [])
    top_ids = [c["chunk_id"] for c in reranked_dicts[:3]]
    trace.append(f"rerank: kept top {len(reranked_dicts)} chunks {top_ids}")

    return {
        "chunks": reranked_dicts,
        "trace": trace,
    }


def grade_node(
    state: GraphState,
    llm: LLMClient,
    settings: Settings,
) -> Dict[str, Any]:
    """
    Self-grade retrieved chunks against the farmer's question and determine routing status:
    'good', 'weak', 'still_weak', or 'nothing'.
    """
    question = state.get("question", "")
    chunks = state.get("chunks") or []
    retries = state.get("retries", 0)
    web_fallback_used = state.get("web_fallback_used", False)

    if not chunks:
        grade_status = "nothing" if web_fallback_used else (
            "weak" if retries < settings.MAX_RETRIES else "still_weak"
        )
        trace = list(state.get("trace") or [])
        trace.append(f"grade: no chunks retrieved -> status={grade_status}")
        return {
            "graded": False,
            "grade_status": grade_status,
            "grade_score": 0.0,
            "trace": trace,
        }

    formatted = "\n\n".join(
        f"Chunk ID: {c['chunk_id']} ({c['scheme_name']} - {c['section']})\n{c['text']}"
        for c in chunks
    )
    prompt = render_prompt(
        "grade_retrieval",
        question=question,
        retrieved_chunks=formatted,
    )

    try:
        result = llm.generate_structured(prompt, GradeResult)
    except Exception:
        result = GradeResult(is_relevant=False, relevant_chunk_ids=[], score=0.0, reason="Grader error")

    is_good = result.is_relevant and result.score >= settings.GRADE_THRESHOLD and len(result.relevant_chunk_ids) > 0

    if is_good:
        grade_status = "good"
        # Filter chunks down to relevant ones if specified, preserving order
        relevant_set = set(result.relevant_chunk_ids)
        filtered = [c for c in chunks if c["chunk_id"] in relevant_set]
        if filtered:
            chunks = filtered
    else:
        if result.score <= 0.1 and web_fallback_used:
            grade_status = "nothing"
        elif retries < settings.MAX_RETRIES:
            grade_status = "weak"
        elif not web_fallback_used:
            grade_status = "still_weak"
        else:
            grade_status = "nothing"

    trace = list(state.get("trace") or [])
    trace.append(
        f"grade: score={result.score:.2f}, relevant={result.is_relevant}, "
        f"status={grade_status} (retries={retries}/{settings.MAX_RETRIES}, web_used={web_fallback_used})"
    )

    return {
        "chunks": chunks,
        "graded": is_good,
        "grade_status": grade_status,
        "grade_score": float(result.score),
        "trace": trace,
    }


def select_trusted_fallback_urls(question: str) -> List[str]:
    """Select matching official .gov.in / .nic.in portal URLs."""
    q_lower = question.lower()
    urls: List[str] = []
    for key, url in OFFICIAL_PORTAL_URLS.items():
        if key in q_lower and is_trusted_gov_domain(url):
            urls.append(url)
    return urls


def web_fallback_node(state: GraphState, settings: Settings) -> Dict[str, Any]:
    """
    Bounded once-per-turn fallback restricted strictly to .gov.in and .nic.in domains.
    Safely parses cached or fetched official pages without crashing offline.
    """
    question = state.get("question", "")
    existing_chunks = list(state.get("chunks") or [])
    existing_ids = {c["chunk_id"] for c in existing_chunks}

    candidate_urls = select_trusted_fallback_urls(question)
    added_count = 0
    checked_urls: List[str] = []

    for url in candidate_urls:
        if not is_trusted_gov_domain(url):
            continue
        checked_urls.append(url)
        try:
            doc = fetch_document(url, settings=settings, save_raw=False)
            sections = parse_document(doc["content"], content_type=doc["content_type"])
            scheme_label = "PM-KISAN" if "pmkisan" in url else "Kisan Credit Card"
            new_chunks = create_section_chunks(
                scheme_name=scheme_label,
                raw_sections=sections,
                metadata={
                    "scheme_level": "central",
                    "state": "all",
                    "season": "any",
                    "source_url": doc["source_url"],
                    "source_type": "portal",
                    "fetched_on": doc["fetched_on"],
                    "language": "en",
                },
            )
            for c in new_chunks:
                if c.chunk_id not in existing_ids:
                    existing_chunks.append({**c.model_dump(), "_web_fallback": True})
                    existing_ids.add(c.chunk_id)
                    added_count += 1
        except Exception as exc:
            logger.debug(f"Web fallback fetch skipped/unavailable for {url}: {exc}")

    trace = list(state.get("trace") or [])
    trace.append(
        f"web_fallback: checked={len(checked_urls)} trusted (.gov.in/.nic.in) URLs, "
        f"added_chunks={added_count}"
    )

    return {
        "chunks": existing_chunks,
        "web_fallback_used": True,
        "trace": trace,
    }
