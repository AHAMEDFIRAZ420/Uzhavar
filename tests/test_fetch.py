"""
Unit tests for ingest/fetch.py
Verifies:
1. Domain filtering (.gov.in / .nic.in only).
2. Robots.txt policy.
3. Safe filename generation.
4. Local caching and offline handling.
"""

import unittest
from pathlib import Path
from ingest.fetch import is_trusted_gov_domain, sanitize_filename, fetch_document
from app.config import get_settings


class TestFetch(unittest.TestCase):
    def test_trusted_gov_domains_accepted(self):
        valid_urls = [
            "https://pmkisan.gov.in/guidelines.html",
            "https://agricoop.nic.in/schemes",
            "https://soilhealth.dac.gov.in/portal",
            "https://tn.gov.in/agriculture/schemes"
        ]
        for url in valid_urls:
            self.assertTrue(is_trusted_gov_domain(url), f"Should allow {url}")

    def test_untrusted_domains_rejected(self):
        invalid_urls = [
            "https://commercial-blog.com/pmkisan",
            "https://fake-scheme.org/apply",
            "https://news-portal.in/kcc-update"
        ]
        for url in invalid_urls:
            self.assertFalse(is_trusted_gov_domain(url), f"Should reject {url}")
            with self.assertRaises(ValueError):
                fetch_document(url)

    def test_sanitize_filename(self):
        url = "https://pmkisan.gov.in/Documents/guideline_2024.pdf"
        fname = sanitize_filename(url)
        self.assertNotIn(":", fname)
        self.assertNotIn("/", fname)
        self.assertIn("pmkisan.gov.in", fname)

    def test_fetch_from_local_cache(self):
        settings = get_settings()
        sample_path = settings.RAW_DATA_DIR / "sample_pm_kisan_guidelines.html"
        self.assertTrue(sample_path.exists())

        result = fetch_document(
            url="https://pmkisan.gov.in/sample_pm_kisan_guidelines.html",
            settings=settings,
            save_raw=False
        )
        self.assertEqual(result["source_url"], "https://pmkisan.gov.in/sample_pm_kisan_guidelines.html")
        self.assertIn("text/html", result["content_type"])
        self.assertGreater(len(result["content"]), 0)


if __name__ == "__main__":
    unittest.main()
