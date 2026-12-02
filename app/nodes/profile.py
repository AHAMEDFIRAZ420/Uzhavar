"""
Profile extraction and clarification nodes.
Privacy rule: farmer profiles are session-only, in-memory, and NEVER logged.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

from app.llm import LLMClient
from app.prompts import render_prompt
from app.schema import FarmerProfile, GraphState


_PERSONAL_ELIGIBILITY_PHRASES = (
    "am i eligible",
    "am i qualified",
    "do i qualify",
    "can i apply",
    "can i get",
    "my eligibility",
    "check my eligibility",
    "எனக்கு தகுதி",
    "நான் தகுதி",
    "தகுதி உள்ளதா",
    "தகுதியானவனா",
    "நான் விண்ணப்பிக்கலாமா",
    "விண்ணப்பிக்கலாமா",
)


def is_personal_eligibility_query(question: str) -> bool:
    """Return True if the question asks about the caller's personal eligibility."""
    q_lower = question.lower()
    return any(phrase in q_lower for phrase in _PERSONAL_ELIGIBILITY_PHRASES)


def detect_language(text: str, default: str = "en") -> str:
    """Detect Tamil script if present, otherwise return default language."""
    if re.search(r"[\u0B80-\u0BFF]", text):
        return "ta"
    return default


def identify_missing_fields(question: str, profile: Dict[str, Any]) -> List[str]:
    """
    Identify required profile fields missing for personal eligibility or
    context-dependent queries. General informational queries return [].
    """
    q_lower = question.lower()
    if not is_personal_eligibility_query(question):
        return []

    missing: List[str] = []

    # State-scheme or personal eligibility checks need state
    if any(kw in q_lower for kw in ("tamil nadu", "state scheme", "kalaignarin", "kaviadp", "kuruvai", "குறுவை", "தமிழ்நாடு")):
        if profile.get("state") is None:
            missing.append("state")
        if ("kuruvai" in q_lower or "குறுவை" in q_lower) and profile.get("district") is None:
            missing.append("district")

    # Land-based / personal scheme queries (PM-KISAN, KCC, state agriculture)
    if any(kw in q_lower for kw in ("pm-kisan", "pmkisan", "pm kisan", "கிசான்", "kisan credit card", "kcc", "eligible", "qualif", "apply", "can i get", "தகுதி", "விண்ணப்பிக்க")):
        if profile.get("owns_land") is None and profile.get("land_size_acres") is None:
            missing.append("owns_land")
        elif ("pm-kisan" in q_lower or "pmkisan" in q_lower or "pm kisan" in q_lower or "கிசான்" in q_lower) and profile.get("is_income_tax_payer") is None:
            missing.append("is_income_tax_payer")

    # Crop insurance personal deadline/eligibility needs season
    if any(kw in q_lower for kw in ("pmfby", "fasal bima", "crop insurance")) and profile.get("season") is None:
        missing.append("season")

    return list(dict.fromkeys(missing))


def extract_profile_node(state: GraphState, llm: LLMClient) -> Dict[str, Any]:
    """
    Extract explicitly stated farmer attributes from the incoming message
    into the in-memory session profile without logging any PII/profile values.
    """
    question = state.get("question", "")
    existing_profile = dict(state.get("profile") or {})
    language = detect_language(question, default=state.get("language", "en"))

    prompt = render_prompt(
        "profile_extraction",
        message=question,
        existing_profile=str({k: v for k, v in existing_profile.items() if v is not None}),
    )

    try:
        extracted = llm.generate_structured(prompt, FarmerProfile)
        for field_name, val in extracted.model_dump().items():
            if val is not None:
                existing_profile[field_name] = val
    except Exception:
        # Gracefully keep existing profile if structured extraction fails
        pass

    missing = identify_missing_fields(question, existing_profile)
    trace = list(state.get("trace") or [])
    trace.append(
        f"extract_profile: updated in-memory profile (lang={language}); "
        f"missing_required={len(missing)}"
    )

    return {
        "profile": existing_profile,
        "language": language,
        "missing_fields": missing,
        "retries": state.get("retries", 0),
        "web_fallback_used": state.get("web_fallback_used", False),
        "verify_retries": state.get("verify_retries", 0),
        "trace": trace,
    }


def clarify_node(state: GraphState, llm: LLMClient) -> Dict[str, Any]:
    """
    Ask ONE concise clarifying question for the highest-priority missing field
    and end the turn.
    """
    missing = state.get("missing_fields") or []
    top_missing = missing[0] if missing else "state"
    language = state.get("language", "en")

    prompt = render_prompt(
        "clarify_question",
        question=state.get("question", ""),
        missing_field=top_missing,
        language=language,
    )
    clarification = llm.generate(prompt).strip()

    trace = list(state.get("trace") or [])
    trace.append(f"clarify: requested missing field '{top_missing}' and ended turn")

    return {
        "answer": clarification,
        "confidence": "medium",
        "sources": [],
        "warnings": list(state.get("warnings") or []),
        "trace": trace,
    }
