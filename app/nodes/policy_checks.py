"""
Policy checks for Uzhavar (Stage 5):
1. Eligibility checklist per criterion (met | not_met | unknown).
2. Deadline checks against today's date vs chunk valid_to.
3. Stale-source warnings based on configurable threshold (STALE_SOURCE_THRESHOLD_DAYS).
4. Central vs State rule conflict / overlap detection showing both rules.
5. Confidence policy calculation (high | medium | low).
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from app.schema import ConfidenceLevel, EligibilityCheckItem, EligibilityStatus

_DELTA_DISTRICTS = {
    "thanjavur",
    "tiruvarur",
    "nagapattinam",
    "mayiladuthurai",
    "cuddalore",
    "tiruchirappalli",
    "trichy",
    "pudukkottai",
}


def check_deadlines(
    chunks: List[Dict[str, Any]],
    today: Optional[date] = None,
) -> List[str]:
    """Compare today's date against each chunk's valid_to and emit warnings if passed."""
    ref_date = today or date.today()
    warnings: List[str] = []
    seen: set[str] = set()

    for chunk in chunks:
        valid_to = chunk.get("valid_to")
        if not valid_to:
            continue
        try:
            expiry = date.fromisoformat(valid_to)
        except ValueError:
            continue

        if expiry < ref_date:
            cid = chunk.get("chunk_id", "unknown")
            scheme = chunk.get("scheme_name", "Scheme")
            section = chunk.get("section", "info")
            key = f"{scheme}:{valid_to}"
            if key in seen:
                continue
            seen.add(key)
            warnings.append(
                f"Deadline passed: {scheme} ({section}, {cid}) was valid until {valid_to} "
                f"(today is {ref_date.isoformat()}). Confirm current-season dates on the official portal."
            )

    return warnings


def check_staleness(
    chunks: List[Dict[str, Any]],
    threshold_days: int = 730,
    today: Optional[date] = None,
) -> Tuple[bool, List[str]]:
    """
    Flag sources whose fetched_on date is older than `threshold_days`.
    Returns (has_stale_source, warnings).
    """
    ref_date = today or date.today()
    warnings: List[str] = []
    has_stale = False
    seen: set[str] = set()

    for chunk in chunks:
        fetched_on = chunk.get("fetched_on")
        if not fetched_on:
            continue
        try:
            fetched_date = date.fromisoformat(fetched_on)
        except ValueError:
            continue

        age_days = (ref_date - fetched_date).days
        if age_days > threshold_days:
            has_stale = True
            cid = chunk.get("chunk_id", "unknown")
            scheme = chunk.get("scheme_name", "Scheme")
            if cid not in seen:
                seen.add(cid)
                warnings.append(
                    f"Stale source: {scheme} ({cid}) was last fetched on {fetched_on} "
                    f"({age_days} days ago, threshold {threshold_days} days). Verify latest circulars."
                )

    return has_stale, warnings


def _summarize_rule_line(chunk: Dict[str, Any]) -> str:
    """Extract a concise one-line rule summary from a chunk."""
    text = chunk.get("text", "").strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("[")]
    body = " ".join(lines) if lines else text
    snippet = body[:180].rstrip() + ("..." if len(body) > 180 else "")
    return f"{chunk.get('scheme_name')} [{chunk.get('chunk_id')}]: {snippet}"


def detect_central_state_conflicts(
    chunks: List[Dict[str, Any]],
) -> Tuple[List[str], List[Dict[str, str]]]:
    """
    Detect when both Central and State scheme rules appear in the retrieved evidence
    (especially for overlapping sections such as eligibility, benefits, or deadlines)
    and surface both rules side-by-side.
    """
    central_chunks = [c for c in chunks if c.get("scheme_level") == "central"]
    state_chunks = [c for c in chunks if c.get("scheme_level") == "state"]

    if not central_chunks or not state_chunks:
        return [], []

    central_sections = {c.get("section") for c in central_chunks}
    state_sections = {c.get("section") for c in state_chunks}
    overlapping_sections = sorted(central_sections.intersection(state_sections))

    warnings: List[str] = []
    comparisons: List[Dict[str, str]] = []

    target_sections = overlapping_sections or ["general"]
    for sec in target_sections:
        c_match = next(
            (c for c in central_chunks if sec == "general" or c.get("section") == sec),
            central_chunks[0],
        )
        s_match = next(
            (c for c in state_chunks if sec == "general" or c.get("section") == sec),
            state_chunks[0],
        )
        central_rule = _summarize_rule_line(c_match)
        state_rule = _summarize_rule_line(s_match)
        comparisons.append({
            "section": sec,
            "central_rule": central_rule,
            "state_rule": state_rule,
        })
        warnings.append(
            f"Central vs State rules detected ({sec}): "
            f"Central ({c_match.get('scheme_name')} [{c_match.get('chunk_id')}]) vs "
            f"State ({s_match.get('state', 'State')} - {s_match.get('scheme_name')} [{s_match.get('chunk_id')}]). "
            "Check state-specific eligibility or overlapping subsidy caps before applying."
        )

    return warnings, comparisons


def evaluate_eligibility_checklist(
    question: str,
    chunks: List[Dict[str, Any]],
    profile: Dict[str, Any],
) -> List[EligibilityCheckItem]:
    """
    Evaluate per-criterion eligibility status (met, not_met, unknown)
    using the farmer's session profile and retrieved scheme context.
    """
    if not chunks:
        return []

    schemes_present = {c.get("scheme_name", "").lower() for c in chunks}
    q_lower = question.lower()
    items: List[EligibilityCheckItem] = []

    # PM-KISAN eligibility & exclusions
    if "pm-kisan" in schemes_present or "pm-kisan" in q_lower or "pmkisan" in q_lower:
        owns_land = profile.get("owns_land")
        if owns_land is None and profile.get("land_size_acres") is not None:
            owns_land = profile["land_size_acres"] > 0

        if owns_land is True:
            items.append(EligibilityCheckItem(
                criterion="Cultivable landholding (PM-KISAN)",
                status=EligibilityStatus.MET,
                reason="Session profile indicates cultivable landholding.",
            ))
        elif owns_land is False:
            items.append(EligibilityCheckItem(
                criterion="Cultivable landholding (PM-KISAN)",
                status=EligibilityStatus.NOT_MET,
                reason="PM-KISAN requires cultivable land entered in state revenue records.",
            ))
        else:
            items.append(EligibilityCheckItem(
                criterion="Cultivable landholding (PM-KISAN)",
                status=EligibilityStatus.UNKNOWN,
                reason="Land ownership status not provided in session profile.",
            ))

        tax_payer = profile.get("is_income_tax_payer")
        if tax_payer is False:
            items.append(EligibilityCheckItem(
                criterion="Non-income tax payer (PM-KISAN exclusion)",
                status=EligibilityStatus.MET,
                reason="Profile indicates no income tax paid in last assessment year.",
            ))
        elif tax_payer is True:
            items.append(EligibilityCheckItem(
                criterion="Non-income tax payer (PM-KISAN exclusion)",
                status=EligibilityStatus.NOT_MET,
                reason="Income tax payers in the last assessment year are excluded.",
            ))
        else:
            items.append(EligibilityCheckItem(
                criterion="Non-income tax payer (PM-KISAN exclusion)",
                status=EligibilityStatus.UNKNOWN,
                reason="Income tax status not specified.",
            ))

        govt_emp = profile.get("is_government_employee")
        if govt_emp is False:
            items.append(EligibilityCheckItem(
                criterion="Not a Govt/PSU officer (PM-KISAN exclusion)",
                status=EligibilityStatus.MET,
                reason="Not a serving/retired Govt/PSU officer.",
            ))
        elif govt_emp is True:
            items.append(EligibilityCheckItem(
                criterion="Not a Govt/PSU officer (PM-KISAN exclusion)",
                status=EligibilityStatus.NOT_MET,
                reason="Serving/retired Govt/PSU officers (except Class IV/MTS) are excluded.",
            ))
        else:
            items.append(EligibilityCheckItem(
                criterion="Not a Govt/PSU officer (PM-KISAN exclusion)",
                status=EligibilityStatus.UNKNOWN,
                reason="Government employment status not specified.",
            ))

        has_aadhaar = profile.get("has_aadhaar")
        if has_aadhaar is True:
            items.append(EligibilityCheckItem(
                criterion="Aadhaar & e-KYC readiness",
                status=EligibilityStatus.MET,
                reason="Aadhaar availability confirmed.",
            ))
        elif has_aadhaar is False:
            items.append(EligibilityCheckItem(
                criterion="Aadhaar & e-KYC readiness",
                status=EligibilityStatus.NOT_MET,
                reason="Aadhaar is mandatory for PM-KISAN DBT.",
            ))
        else:
            items.append(EligibilityCheckItem(
                criterion="Aadhaar & e-KYC readiness",
                status=EligibilityStatus.UNKNOWN,
                reason="Aadhaar availability not specified.",
            ))

    # Tamil Nadu state schemes
    if any("kalaignarin" in s or "kuruvai" in s for s in schemes_present):
        state = profile.get("state")
        if state and state.strip().lower() == "tamil nadu":
            items.append(EligibilityCheckItem(
                criterion="Resident / farm in Tamil Nadu",
                status=EligibilityStatus.MET,
                reason="Farmer state is Tamil Nadu.",
            ))
        elif state:
            items.append(EligibilityCheckItem(
                criterion="Resident / farm in Tamil Nadu",
                status=EligibilityStatus.NOT_MET,
                reason=f"State scheme applies to Tamil Nadu (profile state: {state}).",
            ))
        else:
            items.append(EligibilityCheckItem(
                criterion="Resident / farm in Tamil Nadu",
                status=EligibilityStatus.UNKNOWN,
                reason="State not specified in session profile.",
            ))

        if any("kuruvai" in s for s in schemes_present):
            district = profile.get("district")
            if district and district.strip().lower() in _DELTA_DISTRICTS:
                items.append(EligibilityCheckItem(
                    criterion="Cauvery Delta District (Kuruvai Package)",
                    status=EligibilityStatus.MET,
                    reason=f"{district} is covered under the Kuruvai delta package.",
                ))
            elif district:
                items.append(EligibilityCheckItem(
                    criterion="Cauvery Delta District (Kuruvai Package)",
                    status=EligibilityStatus.NOT_MET,
                    reason=f"{district} is not listed among covered Cauvery delta districts.",
                ))
            else:
                items.append(EligibilityCheckItem(
                    criterion="Cauvery Delta District (Kuruvai Package)",
                    status=EligibilityStatus.UNKNOWN,
                    reason="District not specified in session profile.",
                ))

    # PMFBY / KCC / Soil Health Card generic checks
    if "pmfby" in schemes_present:
        season = profile.get("season")
        if season:
            items.append(EligibilityCheckItem(
                criterion="Cropping season specified (PMFBY)",
                status=EligibilityStatus.MET,
                reason=f"Season specified as {season}.",
            ))
        else:
            items.append(EligibilityCheckItem(
                criterion="Cropping season specified (PMFBY)",
                status=EligibilityStatus.UNKNOWN,
                reason="Season (Kharif/Rabi) not provided.",
            ))

    return items


def compute_confidence(
    chunks: List[Dict[str, Any]],
    all_supported: bool,
    is_stale: bool,
    web_fallback_used: bool,
    eligibility_items: List[EligibilityCheckItem],
    is_personal_query: bool = False,
) -> ConfidenceLevel:
    """
    Confidence policy:
    - high: 2+ relevant chunks, all sentences supported, not stale, no web fallback,
            and (if personal query) no unknown profile eligibility criteria.
    - medium: one chunk, stale source, or partial profile.
    - low: web fallback, zero chunks, or unsupported claims.
    """
    if web_fallback_used or not chunks or not all_supported:
        return ConfidenceLevel.LOW

    has_partial_profile = is_personal_query and any(
        item.status == EligibilityStatus.UNKNOWN for item in eligibility_items
    )

    if len(chunks) == 1 or is_stale or has_partial_profile:
        return ConfidenceLevel.MEDIUM

    if len(chunks) >= 2 and all_supported and not is_stale:
        return ConfidenceLevel.HIGH

    return ConfidenceLevel.MEDIUM
