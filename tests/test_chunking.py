"""
Unit tests for ingest/chunk.py
Verifies:
1. Section-based chunking (never by fixed token size).
2. Eligibility and exclusion rules are never split.
3. Every chunk is prefixed with '[Scheme Name - SECTION TITLE]'.
4. Section classification accuracy.
"""

import unittest
from ingest.chunk import classify_section_type, create_section_chunks
from app.schema import SectionType, ChunkSchema


class TestChunking(unittest.TestCase):
    def test_section_type_classification(self):
        self.assertEqual(
            classify_section_type("Eligibility Criteria", "All landholding farmers are eligible"),
            SectionType.ELIGIBILITY
        )
        self.assertEqual(
            classify_section_type("Excluded Persons", "Those paying income tax are not eligible"),
            SectionType.EXCLUSIONS
        )
        self.assertEqual(
            classify_section_type("Financial Assistance", "Rs. 6000 subsidy deposited via DBT"),
            SectionType.BENEFITS
        )
        self.assertEqual(
            classify_section_type("Cut-off Dates", "Last date for Kharif enrollment is 31st July"),
            SectionType.DEADLINES
        )
        self.assertEqual(
            classify_section_type("Application Procedure", "Apply online through the portal"),
            SectionType.HOW_TO_APPLY
        )
        self.assertEqual(
            classify_section_type("Documents Required", "Aadhaar and Patta copy needed"),
            SectionType.DOCUMENTS
        )

    def test_create_section_chunks_never_splits_rules(self):
        raw_sections = [
            {
                "title": "Eligibility Criteria",
                "text": "Rule 1: Cultivable land required. Rule 2: Land records must be verified in state database."
            },
            {
                "title": "Exclusion Categories",
                "text": "1. Institutional landholders. 2. Constitutional post holders. 3. Income tax payees."
            }
        ]
        metadata = {
            "scheme_level": "central",
            "state": "all",
            "season": "any",
            "source_url": "https://pmkisan.gov.in",
            "source_type": "portal",
            "fetched_on": "2026-11-20",
            "language": "en"
        }

        chunks = create_section_chunks("PM-KISAN", raw_sections, metadata)
        self.assertEqual(len(chunks), 2)

        # Verify eligibility chunk kept all rules intact
        elig_chunk = [c for c in chunks if c.section == SectionType.ELIGIBILITY][0]
        self.assertIn("Rule 1", elig_chunk.text)
        self.assertIn("Rule 2", elig_chunk.text)
        self.assertTrue(elig_chunk.text.startswith("[PM-KISAN - ELIGIBILITY]"))

        # Verify exclusion chunk kept all categories intact
        excl_chunk = [c for c in chunks if c.section == SectionType.EXCLUSIONS][0]
        self.assertIn("Institutional landholders", excl_chunk.text)
        self.assertIn("Income tax payees", excl_chunk.text)
        self.assertTrue(excl_chunk.text.startswith("[PM-KISAN - EXCLUSIONS]"))


if __name__ == "__main__":
    unittest.main()
