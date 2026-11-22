"""
Unit tests for ChunkSchema, FarmerProfile, and validation rules.
"""

import unittest
from pydantic import ValidationError
from app.schema import (
    ChunkSchema,
    SchemeLevel,
    SectionType,
    SeasonType,
    SourceType,
    LanguageType,
    FarmerProfile,
    VerifiedContact,
)


class TestSchema(unittest.TestCase):
    def test_valid_chunk_creation(self):
        chunk = ChunkSchema(
            chunk_id="test_chunk_001",
            scheme_name="PM-KISAN",
            scheme_level=SchemeLevel.CENTRAL,
            state="all",
            section=SectionType.ELIGIBILITY,
            season=SeasonType.ANY,
            valid_from="2019-02-01",
            valid_to=None,
            source_url="https://pmkisan.gov.in",
            source_type=SourceType.PORTAL,
            fetched_on="2026-11-20",
            language=LanguageType.EN,
            text="[PM-KISAN - ELIGIBILITY]\nAll landholding farmers are eligible."
        )
        self.assertEqual(chunk.chunk_id, "test_chunk_001")
        self.assertEqual(chunk.scheme_name, "PM-KISAN")
        self.assertIsNone(chunk.valid_to)

    def test_missing_section_prefix_raises_validation_error(self):
        with self.assertRaises(ValidationError):
            ChunkSchema(
                chunk_id="bad_chunk",
                scheme_name="PM-KISAN",
                scheme_level=SchemeLevel.CENTRAL,
                state="all",
                section=SectionType.BENEFITS,
                season=SeasonType.ANY,
                valid_from="2019-02-01",
                valid_to=None,
                source_url="https://pmkisan.gov.in",
                source_type=SourceType.PORTAL,
                fetched_on="2026-11-20",
                language=LanguageType.EN,
                text="Missing prefix brackets here."  # Must start with [Scheme - SECTION]
            )

    def test_invalid_date_format_raises_error(self):
        with self.assertRaises(ValidationError):
            ChunkSchema(
                chunk_id="bad_date_chunk",
                scheme_name="PM-KISAN",
                scheme_level=SchemeLevel.CENTRAL,
                state="all",
                section=SectionType.ELIGIBILITY,
                season=SeasonType.ANY,
                valid_from="01-02-2019",  # Non-ISO
                valid_to=None,
                source_url="https://pmkisan.gov.in",
                source_type=SourceType.PORTAL,
                fetched_on="2026-11-20",
                language=LanguageType.EN,
                text="[PM-KISAN - ELIGIBILITY]\nText with invalid date format."
            )

    def test_farmer_profile_defaults(self):
        profile = FarmerProfile(state="Tamil Nadu", owns_land=True)
        self.assertEqual(profile.state, "Tamil Nadu")
        self.assertTrue(profile.owns_land)
        self.assertIsNone(profile.land_size_acres)

    def test_verified_contact_validation(self):
        contact = VerifiedContact(
            scheme_name="PM-KISAN",
            scheme_level=SchemeLevel.CENTRAL,
            state="all",
            helpline_numbers=["155261"],
            office_name="Department of Agriculture",
            address="Krishi Bhawan, New Delhi",
            official_portal="https://pmkisan.gov.in"
        )
        self.assertEqual(contact.helpline_numbers[0], "155261")


if __name__ == "__main__":
    unittest.main()
