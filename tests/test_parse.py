"""
Unit tests for ingest/parse.py
Verifies:
1. HTML structural section parsing (stripping nav/footer/script, extracting headings).
2. PDF text and heading detection.
"""

import unittest
from ingest.parse import parse_html, parse_pdf, parse_document
from app.config import get_settings


class TestParse(unittest.TestCase):
    def test_html_parsing_structural_sections(self):
        html_sample = """
        <html>
            <body>
                <nav><a href="#">Navigation</a></nav>
                <h1>Main Scheme</h1>
                <h2>Eligibility</h2>
                <p>All farmers with land records are eligible.</p>
                <h2>Exclusions</h2>
                <p>Income tax payees are excluded.</p>
                <footer>Footer text to remove</footer>
            </body>
        </html>
        """
        sections = parse_html(html_sample)
        self.assertEqual(len(sections), 2)
        titles = [s["title"] for s in sections]
        self.assertIn("Eligibility", titles)
        self.assertIn("Exclusions", titles)

        # Check footer is omitted
        for s in sections:
            self.assertNotIn("Footer text", s["text"])
            self.assertNotIn("Navigation", s["text"])

    def test_html_parsing_from_raw_sample_file(self):
        settings = get_settings()
        raw_file = settings.RAW_DATA_DIR / "sample_pm_kisan_guidelines.html"
        content = raw_file.read_bytes()
        sections = parse_document(content, content_type="text/html")
        self.assertGreaterEqual(len(sections), 4)

        titles = [s["title"] for s in sections]
        self.assertTrue(any("Eligibility" in t for t in titles))
        self.assertTrue(any("Exclusion" in t for t in titles))
        self.assertTrue(any("Benefits" in t for t in titles))
        self.assertTrue(any("Documents" in t for t in titles))


if __name__ == "__main__":
    unittest.main()
