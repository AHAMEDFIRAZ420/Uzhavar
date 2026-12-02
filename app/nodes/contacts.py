"""
Verified contact loader for Uzhavar.
Loads helpline numbers, office names, addresses, and official portals strictly
from data/verified_contacts.json (never hardcoded).
"""

from __future__ import annotations

import json
import logging
from typing import List, Optional

from app.config import Settings, get_settings
from app.schema import VerifiedContact

logger = logging.getLogger(__name__)


def load_verified_contacts(settings: Optional[Settings] = None) -> List[VerifiedContact]:
    """Load and validate all verified contacts from the configured JSON file."""
    cfg = settings or get_settings()
    path = cfg.VERIFIED_CONTACTS_PATH
    if not path.exists():
        logger.warning(f"Verified contacts file not found at {path}")
        return []

    raw = json.loads(path.read_text(encoding="utf-8"))
    return [VerifiedContact.model_validate(item) for item in raw]


def find_relevant_contacts(
    question: str,
    state: Optional[str] = None,
    settings: Optional[Settings] = None,
) -> List[VerifiedContact]:
    """
    Match verified contacts by scheme mention in question or farmer's state.
    Falls back to central agriculture contacts from the verified file if no specific match.
    """
    contacts = load_verified_contacts(settings)
    if not contacts:
        return []

    q_lower = question.lower()
    matched: List[VerifiedContact] = []

    scheme_aliases = {
        "pm-kisan": ["pm-kisan", "pmkisan", "pm kisan", "கிசான்"],
        "pmfby": ["pmfby", "fasal bima", "crop insurance", "பயிர் காப்பீடு"],
        "kisan credit card": ["kisan credit card", "kcc", "credit card", "கடன் அட்டை"],
        "soil health card": ["soil health", "shc", "மண் வள"],
        "kalaignarin all village integrated agriculture development programme": ["kalaignarin", "kaviadp", "கலைஞரின்"],
        "kuruvai cultivation package scheme": ["kuruvai", "குறுவை"],
    }

    for contact in contacts:
        cname = contact.scheme_name.lower()
        aliases = scheme_aliases.get(cname, [cname])
        if any(alias in q_lower for alias in aliases):
            matched.append(contact)

    if not matched and state:
        state_lower = state.strip().lower()
        matched = [c for c in contacts if c.state.lower() == state_lower]

    if not matched:
        # Return general central agriculture contacts from verified file
        matched = [c for c in contacts if c.state.lower() == "all"][:2]

    return matched


def format_contacts_text(contacts: List[VerifiedContact]) -> str:
    """Format verified contact records into readable text."""
    if not contacts:
        return "No verified office details available in the configured contact directory."

    lines: List[str] = []
    for c in contacts:
        helplines = ", ".join(c.helpline_numbers) if c.helpline_numbers else "N/A"
        lines.append(
            f"- {c.scheme_name} ({c.office_name}): Helpline {helplines} | "
            f"Address: {c.address} | Portal: {c.official_portal}"
        )
    return "\n".join(lines)
