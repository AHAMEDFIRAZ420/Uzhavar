"""
Uzhavar (KisanSaathi) - Fetcher Module
Fetches official agricultural documents with strict policy:
1. Only official government domains (.gov.in and .nic.in).
2. Respects robots.txt before fetching.
3. Logs source_url, fetched_on, content-type, and bytes fetched.
4. Saves raw copies in data/raw/ for offline reproducibility and auditing.
"""

from __future__ import annotations

import logging
import re
import urllib.parse
import urllib.request
import urllib.robotparser
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

# Trusted domain suffix whitelist
TRUSTED_DOMAINS = (".gov.in", ".nic.in", ".tn.gov.in", ".dac.gov.in")


def is_trusted_gov_domain(url: str) -> bool:
    """
    Ensure URL belongs to an official Indian government portal (.gov.in or .nic.in).
    """
    try:
        parsed = urllib.parse.urlparse(url)
        netloc = parsed.netloc.lower().split(":")[0]  # remove port if any
        return any(netloc.endswith(domain) or netloc == domain.lstrip(".") for domain in TRUSTED_DOMAINS)
    except Exception as e:
        logger.warning(f"Error validating domain for URL '{url}': {e}")
        return False


def check_robots_allowed(url: str, user_agent: str = "UzhavarResearchBot/1.0", timeout: float = 5.0) -> bool:
    """
    Check if robots.txt allows fetching the given URL.
    Defaults to True if robots.txt is unreachable or not found.
    """
    try:
        parsed = urllib.parse.urlparse(url)
        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
        rp = urllib.robotparser.RobotFileParser()
        rp.set_url(robots_url)
        rp.read()
        return rp.can_fetch(user_agent, url)
    except Exception as e:
        logger.debug(f"robots.txt could not be retrieved from {url}: {e}. Proceeding conservatively.")
        return True


def sanitize_filename(url: str) -> str:
    """Create a safe local filename based on URL."""
    clean = re.sub(r"[^a-zA-Z0-9_\-\.]", "_", url.replace("https://", "").replace("http://", ""))
    return clean[:120]


def find_cached_file(url: str, raw_dir: Path) -> Optional[Path]:
    """Check for cached copies under sanitized name or original filename."""
    candidate1 = raw_dir / sanitize_filename(url)
    if candidate1.exists():
        return candidate1
    basename = Path(urllib.parse.urlparse(url).path).name
    if basename:
        candidate2 = raw_dir / basename
        if candidate2.exists():
            return candidate2
    return None


def fetch_document(
    url: str,
    user_agent: str = "UzhavarResearchBot/1.0",
    settings: Optional[Settings] = None,
    save_raw: bool = True
) -> Dict[str, Any]:
    """
    Fetch document from official government portal, logging source_url and fetched_on.
    Supports offline fallback if raw file is already cached.
    """
    if settings is None:
        settings = get_settings()

    fetched_on = datetime.now().date().isoformat()
    raw_dir = settings.RAW_DATA_DIR
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Check trusted domain
    if not is_trusted_gov_domain(url):
        raise ValueError(
            f"Blocked untrusted domain: '{url}'. Only .gov.in and .nic.in sources are permitted."
        )

    # Check if already cached locally
    cached_path = find_cached_file(url, raw_dir)
    if cached_path is not None and cached_path.exists():
        raw_bytes = cached_path.read_bytes()
        content_type = "application/pdf" if url.endswith(".pdf") else "text/html"
        logger.info(f"Loaded cached document from {cached_path} (source: {url})")
        return {
            "source_url": url,
            "fetched_on": fetched_on,
            "content": raw_bytes,
            "content_type": content_type,
            "local_path": str(cached_path),
            "cached": True,
        }

    # Check robots.txt before network fetch
    allowed = check_robots_allowed(url, user_agent=user_agent)
    if not allowed:
        raise PermissionError(f"Robots.txt disallows crawling {url} for user agent '{user_agent}'")

    # Fetch via network
    logger.info(f"Fetching document from {url} on {fetched_on}")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": user_agent, "Accept": "text/html,application/pdf,*/*"}
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        content_type = resp.headers.get_content_type()
        raw_bytes = resp.read()

    save_path = raw_dir / sanitize_filename(url)
    if save_raw:
        save_path.write_bytes(raw_bytes)

    return {
        "source_url": url,
        "fetched_on": fetched_on,
        "content": raw_bytes,
        "content_type": content_type,
        "local_path": str(save_path) if save_raw else None,
        "cached": False,
    }
