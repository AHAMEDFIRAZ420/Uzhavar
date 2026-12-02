"""
Answer generation, sentence-level verification, policy checks (eligibility,
deadlines, staleness, central-vs-state conflicts), and verified-contact abstention.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from app.config import Settings, get_settings
from app.llm import LLMClient
from app.nodes.contacts import find_relevant_contacts, format_contacts_text
from app.nodes.policy_checks import (
    check_deadlines,
    check_staleness,
    compute_confidence,
    detect_central_state_conflicts,
    evaluate_eligibility_checklist,
)
from app.nodes.profile import is_personal_eligibility_query
from app.prompts import render_prompt
from app.schema import GraphState, VerificationResult


def _build_sources(chunks: List[Dict[str, Any]], cited_ids: List[str]) -> List[Dict[str, str]]:
    """Build deduplicated SourceItem dicts prioritizing cited chunks."""
    seen: set[str] = set()
    sources: List[Dict[str, str]] = []
    ordered = [c for c in chunks if c["chunk_id"] in cited_ids] or chunks
    for c in ordered:
        cid = c["chunk_id"]
        if cid in seen:
            continue
        seen.add(cid)
        sources.append({
            "chunk_id": cid,
            "title": f"{c['scheme_name']} - {c['section'].replace('_', ' ').title()}",
            "url": c["source_url"],
            "updated": c["fetched_on"],
        })
    return sources


def split_sentences(text: str) -> List[str]:
    """Split text into sentences while preserving abbreviations like Rs., ரூ., Dr., No. and decimals."""
    parts = [
        s.strip()
        for s in re.split(r"(?<!Rs)(?<!ரூ)(?<!No)(?<!Dr)(?<!\d)\.(?=\s|$)", text)
        if s.strip()
    ]
    return [p if p.endswith(".") else f"{p}." for p in parts]


def generate_node(
    state: GraphState,
    llm: LLMClient,
    settings: Optional[Settings] = None,
) -> Dict[str, Any]:
    """
    Generate grounded answer with chunk-ID citations from retrieved chunks,
    compute eligibility checklist, deadline/staleness warnings, and conflict comparison.
    Treats retrieved chunks strictly as untrusted data.
    """
    cfg = settings or get_settings()
    question = state.get("question", "")
    chunks = state.get("chunks") or []
    profile = state.get("profile") or {}
    language = state.get("language", "en")

    context_str = "\n\n".join(
        f"--- Chunk ID: {c['chunk_id']} ({c['scheme_name']}) ---\n{c['text']}"
        for c in chunks
    )
    profile_summary = (
        f"State: {profile.get('state', 'Not specified')}, "
        f"Language: {language}"
    )

    prompt = render_prompt(
        "answer_generation",
        profile_summary=profile_summary,
        context_chunks=context_str,
        question=question if language != "ta" else f"{question} (Respond in Tamil)",
    )
    raw_answer = llm.generate(prompt).strip()

    # Policy checks (eligibility, deadlines, staleness, central vs state conflicts)
    eligibility_items = evaluate_eligibility_checklist(question, chunks, profile)
    deadline_warnings = check_deadlines(chunks)
    is_stale, stale_warnings = check_staleness(
        chunks, threshold_days=cfg.STALE_SOURCE_THRESHOLD_DAYS
    )
    conflict_warnings, conflict_comparisons = detect_central_state_conflicts(chunks)

    # Surface both rules explicitly when a central-vs-state overlap/conflict exists
    if conflict_comparisons:
        comp_lines = [
            f"- {c['section'].title()} -> Central: {c['central_rule']} | State: {c['state_rule']}"
            for c in conflict_comparisons
        ]
        conflict_block = "\n\nCentral vs State Rules Comparison:\n" + "\n".join(comp_lines)
        raw_answer = f"{raw_answer}{conflict_block}"

    cited_ids = list(dict.fromkeys(re.findall(r"\[([a-zA-Z0-9_\-]+)\]", raw_answer)))
    sources = _build_sources(chunks, cited_ids)

    warnings = list(state.get("warnings") or [])
    warnings.extend(deadline_warnings)
    warnings.extend(stale_warnings)
    warnings.extend(conflict_warnings)

    web_used = state.get("web_fallback_used", False)
    confidence = compute_confidence(
        chunks=chunks,
        all_supported=True,  # refined in verify_node
        is_stale=is_stale,
        web_fallback_used=web_used,
        eligibility_items=eligibility_items,
        is_personal_query=is_personal_eligibility_query(question),
    )

    if confidence.value == "low":
        note = "Note: Please verify these details with your local agriculture office or the official portal."
        if note not in raw_answer:
            raw_answer = f"{raw_answer}\n\n{note}"
        warnings.append(note)

    trace = list(state.get("trace") or [])
    trace.append(
        f"generate: produced answer with citations={cited_ids}, "
        f"eligibility_items={len(eligibility_items)}, warnings={len(warnings)}, confidence={confidence.value}"
    )

    return {
        "answer": raw_answer,
        "sources": sources,
        "eligibility": [item.model_dump() for item in eligibility_items],
        "warnings": list(dict.fromkeys(warnings)),
        "confidence": confidence.value,
        "trace": trace,
    }


def verify_sentences_against_chunks(
    answer: str,
    chunks: List[Dict[str, Any]],
    llm: LLMClient,
) -> VerificationResult:
    """
    Verify each sentence in `answer` against `chunks` and drop any unsupported sentences.
    """
    # Separate optional Central vs State appendix so factual prose is verified cleanly
    main_body = answer.split("\n\nCentral vs State Rules Comparison:")[0].split(
        "\n\nNote: Please verify"
    )[0].strip()

    context_str = "\n\n".join(
        f"--- Chunk ID: {c['chunk_id']} ---\n{c['text']}"
        for c in chunks
    )
    prompt = render_prompt(
        "verification",
        context_chunks=context_str,
        generated_answer=main_body,
    )

    available_ids = {c["chunk_id"] for c in chunks}
    try:
        result = llm.generate_structured(prompt, VerificationResult)
    except Exception:
        return VerificationResult(all_supported=False, unsupported_sentences=[main_body])

    # Enforce deterministic citation grounding on every kept sentence
    kept: List[str] = []
    dropped: List[str] = list(result.unsupported_sentences)
    candidates = result.supported_sentences or split_sentences(result.verified_answer or main_body)

    for sent in candidates:
        cids = set(re.findall(r"\[([a-zA-Z0-9_\-]+)\]", sent))
        if cids and cids.issubset(available_ids):
            kept.append(sent)
        else:
            dropped.append(sent)

    all_supported = bool(kept) and len(dropped) == 0 and result.all_supported
    return VerificationResult(
        all_supported=all_supported,
        supported_sentences=kept,
        unsupported_sentences=dropped,
        verified_answer=" ".join(kept).strip(),
    )


def verify_node(
    state: GraphState,
    llm: LLMClient,
    settings: Optional[Settings] = None,
) -> Dict[str, Any]:
    """
    Check each sentence against retrieved chunks; drop unsupported sentences;
    regenerate once on failure; if still failing, abstain.
    """
    cfg = settings or get_settings()
    answer = state.get("answer", "")
    chunks = state.get("chunks") or []
    verify_retries = state.get("verify_retries", 0)
    question = state.get("question", "")
    profile = state.get("profile") or {}

    verification = verify_sentences_against_chunks(answer, chunks, llm)

    # Preserve conflict comparison / low-confidence note if present
    suffix = ""
    if "\n\nCentral vs State Rules Comparison:" in answer:
        suffix = "\n\nCentral vs State Rules Comparison:" + answer.split(
            "\n\nCentral vs State Rules Comparison:", 1
        )[1]

    if verification.all_supported and verification.verified_answer:
        verified_ok = True
        final_answer = f"{verification.verified_answer}{suffix}".strip()
        next_verify_retries = verify_retries
    else:
        verified_ok = False
        final_answer = answer
        next_verify_retries = verify_retries + 1

    # Re-evaluate final confidence after verification & staleness check
    is_stale, _ = check_staleness(chunks, threshold_days=cfg.STALE_SOURCE_THRESHOLD_DAYS)
    eligibility_items = evaluate_eligibility_checklist(question, chunks, profile)
    confidence = compute_confidence(
        chunks=chunks,
        all_supported=verification.all_supported,
        is_stale=is_stale,
        web_fallback_used=state.get("web_fallback_used", False),
        eligibility_items=eligibility_items,
        is_personal_query=is_personal_eligibility_query(question),
    )

    warnings = list(state.get("warnings") or [])
    if verification.unsupported_sentences and verified_ok:
        warnings.append(
            f"Dropped {len(verification.unsupported_sentences)} unsupported sentence(s) during verification."
        )
    if confidence.value == "low":
        note = "Note: Please verify these details with your local agriculture office or the official portal."
        if note not in final_answer:
            final_answer = f"{final_answer}\n\n{note}"
        warnings.append(note)

    trace = list(state.get("trace") or [])
    trace.append(
        f"verify: ok={verified_ok}, supported={len(verification.supported_sentences)}, "
        f"dropped={len(verification.unsupported_sentences)}, verify_retries={next_verify_retries}, "
        f"confidence={confidence.value}"
    )

    return {
        "answer": final_answer,
        "verified_ok": verified_ok,
        "verify_retries": next_verify_retries,
        "confidence": confidence.value,
        "warnings": list(dict.fromkeys(warnings)),
        "trace": trace,
    }


def abstain_node(state: GraphState, settings: Settings) -> Dict[str, Any]:
    """
    Abstain safely when evidence is missing or verification fails.
    Loads verified helpline numbers and office pointers from verified_contacts.json.
    """
    question = state.get("question", "")
    profile = state.get("profile") or {}
    language = state.get("language", "en")

    contacts = find_relevant_contacts(
        question=question,
        state=profile.get("state"),
        settings=settings,
    )
    contact_details = format_contacts_text(contacts)

    _ = render_prompt(
        "abstain_response",
        question=question,
        reason="Insufficient verified evidence or failed verification.",
        contact_details=contact_details,
        language=language,
    )

    if language == "ta":
        message = (
            "மன்னிக்கவும், உங்கள் கேள்விக்குப் போதுமான சரிபார்க்கப்பட்ட அதிகாரப்பூர்வத் தகவல்கள் கிடைக்கவில்லை. "
            "துல்லியமான விவரங்களுக்கு கீழ்க்கண்ட அதிகாரப்பூர்வ அலுவலகம் அல்லது உதவி எண்ணைத் தொடர்பு கொள்ளவும்:\n"
            f"{contact_details}"
        )
    else:
        message = (
            "I could not find reliable, verified information in the scheme guidelines to answer this safely. "
            "Please verify with your nearest agriculture office or official helpline:\n"
            f"{contact_details}"
        )

    warnings = list(state.get("warnings") or [])
    warnings.append("Low confidence: verify with your local agriculture office or official portal.")

    trace = list(state.get("trace") or [])
    trace.append(f"abstain: returned verified contact pointers ({len(contacts)} contacts loaded)")

    return {
        "answer": message,
        "confidence": "low",
        "sources": [],
        "warnings": list(dict.fromkeys(warnings)),
        "trace": trace,
    }
