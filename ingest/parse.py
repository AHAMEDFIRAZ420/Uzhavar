"""
Uzhavar (KisanSaathi) - Parser Module
Parses HTML and PDF guidelines into structured sections with titles and content text.
"""

from __future__ import annotations

import io
import logging
import re
from typing import Any, Dict, List, Optional
from bs4 import BeautifulSoup
import pypdf

logger = logging.getLogger(__name__)


def parse_html(html_content: str | bytes) -> List[Dict[str, str]]:
    """
    Parse HTML content and segment it into sections by headings (h1, h2, h3, h4, section, article).
    Removes scripts, styles, navigation bars, and footers.
    """
    if isinstance(html_content, bytes):
        html_content = html_content.decode("utf-8", errors="replace")

    soup = BeautifulSoup(html_content, "html.parser")

    # Remove unwanted tags
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    sections: List[Dict[str, str]] = []
    current_title = "General Information"
    current_lines: List[str] = []

    # Iterate through body elements
    body = soup.body if soup.body else soup
    for element in body.descendants:
        if element.name in ["h1", "h2", "h3", "h4", "h5"]:
            heading_text = element.get_text(strip=True)
            if heading_text:
                if current_lines:
                    text = "\n".join(current_lines).strip()
                    if text:
                        sections.append({"title": current_title, "text": text})
                    current_lines = []
                current_title = heading_text
        elif element.name in ["p", "li", "td"]:
            line = element.get_text(strip=True)
            if line and line not in current_lines:
                current_lines.append(line)

    if current_lines:
        text = "\n".join(current_lines).strip()
        if text:
            sections.append({"title": current_title, "text": text})

    logger.info(f"Parsed HTML into {len(sections)} structural sections.")
    return sections


def parse_pdf(pdf_bytes: bytes) -> List[Dict[str, str]]:
    """
    Parse PDF bytes and detect structural sections using heading patterns.
    """
    reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
    full_text_pages: List[str] = []

    for page_idx, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text:
            full_text_pages.append(page_text)

    all_text = "\n".join(full_text_pages)
    lines = [line.strip() for line in all_text.splitlines() if line.strip()]

    sections: List[Dict[str, str]] = []
    current_title = "General Overview"
    current_lines: List[str] = []

    heading_regex = re.compile(
        r"^(SECTION|CHAPTER|ITEM|\d+\.|\([A-Z]\)|ELIGIBILITY|BENEFITS|EXCLUSIONS|HOW TO APPLY|DOCUMENTS|DEADLINES)\b",
        re.IGNORECASE
    )

    for line in lines:
        if heading_regex.match(line) or (len(line) < 60 and line.isupper()):
            if current_lines:
                text = "\n".join(current_lines).strip()
                if text:
                    sections.append({"title": current_title, "text": text})
                current_lines = []
            current_title = line
        else:
            current_lines.append(line)

    if current_lines:
        text = "\n".join(current_lines).strip()
        if text:
            sections.append({"title": current_title, "text": text})

    logger.info(f"Parsed PDF into {len(sections)} structural sections.")
    return sections


def parse_document(content: bytes | str, content_type: str = "text/html") -> List[Dict[str, str]]:
    """
    Unified parser entrypoint dispatching to HTML or PDF parser.
    """
    if "pdf" in content_type.lower() or (isinstance(content, bytes) and content.startswith(b"%PDF")):
        if isinstance(content, str):
            content = content.encode("utf-8")
        return parse_pdf(content)
    else:
        return parse_html(content)
