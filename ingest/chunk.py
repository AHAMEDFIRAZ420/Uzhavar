"""
Uzhavar (KisanSaathi) - Section-Based Chunker
Strictly enforces:
1. Chunk by SECTION, never by fixed token size.
2. Never split an eligibility or exclusion rule.
3. Prefix each chunk with '[Scheme Name - SECTION TITLE]'.
4. Strictly conforms to ChunkSchema.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional
from app.schema import (
    ChunkSchema,
    SchemeLevel,
    SectionType,
    SeasonType,
    SourceType,
    LanguageType,
)

logger = logging.getLogger(__name__)

# Keyword classifiers for standard schema sections
SECTION_CLASSIFIERS: Dict[SectionType, List[str]] = {
    SectionType.ELIGIBILITY: [
        "eligibility", "eligible", "beneficiary", "beneficiaries", "criteria",
        "who can apply", "target group", "covered farmers"
    ],
    SectionType.EXCLUSIONS: [
        "exclusion", "exclusions", "ineligible", "not eligible", "non-coverage",
        "excluded categories", "exceptions", "who cannot apply"
    ],
    SectionType.BENEFITS: [
        "benefit", "benefits", "financial assistance", "subsidy", "amount",
        "scale of finance", "assistance", "support provided", "coverage", "insurance amount"
    ],
    SectionType.DOCUMENTS: [
        "document", "documents", "required documents", "documents needed",
        "patta", "chitta", "records", "aadhaar", "bank account", "land record"
    ],
    SectionType.HOW_TO_APPLY: [
        "how to apply", "procedure", "process", "application", "enrollment",
        "registration", "where to apply", "steps to apply", "portal registration"
    ],
    SectionType.DEADLINES: [
        "deadline", "deadlines", "cut-off", "cut off", "last date", "due date",
        "season cut-off", "time period", "validity"
    ],
}


def classify_section_type(title: str, text: str) -> SectionType:
    """
    Determine the matching standard schema section for a given section title and text.
    Prioritizes exclusions and eligibility checks first.
    """
    title_lower = title.lower()
    text_lower = text[:500].lower()
    combined = f"{title_lower} {text_lower}"

    # Check exclusions first to avoid overlapping with eligibility
    for kw in SECTION_CLASSIFIERS[SectionType.EXCLUSIONS]:
        if kw in title_lower or (f"not eligible" in text_lower or "excluded" in text_lower):
            return SectionType.EXCLUSIONS

    # Check eligibility
    for kw in SECTION_CLASSIFIERS[SectionType.ELIGIBILITY]:
        if kw in title_lower:
            return SectionType.ELIGIBILITY

    # Check deadlines
    for kw in SECTION_CLASSIFIERS[SectionType.DEADLINES]:
        if kw in title_lower:
            return SectionType.DEADLINES

    # Check documents
    for kw in SECTION_CLASSIFIERS[SectionType.DOCUMENTS]:
        if kw in title_lower:
            return SectionType.DOCUMENTS

    # Check how to apply
    for kw in SECTION_CLASSIFIERS[SectionType.HOW_TO_APPLY]:
        if kw in title_lower:
            return SectionType.HOW_TO_APPLY

    # Check benefits
    for kw in SECTION_CLASSIFIERS[SectionType.BENEFITS]:
        if kw in combined:
            return SectionType.BENEFITS

    # Fallback to benefits if contains money/assistance or eligibility
    if "eligible" in combined:
        return SectionType.ELIGIBILITY
    return SectionType.BENEFITS


def generate_chunk_id(scheme_name: str, section: SectionType, index: int) -> str:
    """Generate a clean, reproducible chunk identifier."""
    clean_scheme = re.sub(r"[^a-zA-Z0-9]", "_", scheme_name.lower()).strip("_")
    return f"{clean_scheme}_{section.value}_{index:03d}"


def create_section_chunks(
    scheme_name: str,
    raw_sections: List[Dict[str, str]],
    metadata: Dict[str, Any]
) -> List[ChunkSchema]:
    """
    Convert raw parsed sections into valid ChunkSchema records.
    Never splits eligibility or exclusion rules across chunks.
    Prefixes text with '[Scheme Name - SECTION TITLE]'.
    """
    chunks: List[ChunkSchema] = []
    section_counters: Dict[str, int] = {}

    scheme_level = SchemeLevel(metadata.get("scheme_level", "central"))
    state = metadata.get("state", "all")
    season = SeasonType(metadata.get("season", "any"))
    source_url = metadata["source_url"]
    source_type = SourceType(metadata.get("source_type", "portal"))
    fetched_on = metadata.get("fetched_on")
    language = LanguageType(metadata.get("language", "en"))
    valid_from = metadata.get("valid_from")
    valid_to = metadata.get("valid_to")

    for sec in raw_sections:
        title = sec.get("title", "").strip()
        raw_text = sec.get("text", "").strip()
        if not raw_text:
            continue

        section_type = classify_section_type(title, raw_text)
        counter = section_counters.get(section_type.value, 1)
        section_counters[section_type.value] = counter + 1

        chunk_id = generate_chunk_id(scheme_name, section_type, counter)

        # Mandatory prefix format: '[Scheme Name - SECTION TITLE]\nText...'
        prefixed_text = f"[{scheme_name.upper()} - {section_type.value.upper()}]\n{raw_text}"

        chunk = ChunkSchema(
            chunk_id=chunk_id,
            scheme_name=scheme_name,
            scheme_level=scheme_level,
            state=state,
            section=section_type,
            season=season,
            valid_from=valid_from,
            valid_to=valid_to,
            source_url=source_url,
            source_type=source_type,
            fetched_on=fetched_on,
            language=language,
            text=prefixed_text
        )
        chunks.append(chunk)

    logger.info(f"Generated {len(chunks)} section-based chunks for '{scheme_name}'")
    return chunks
