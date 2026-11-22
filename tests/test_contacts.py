"""
Unit tests for loading verified contact data from data/verified_contacts.json.
Enforces the rule: Never hardcode helpline numbers or office addresses; load from verified data file.
"""

import json
import unittest
from app.config import get_settings
from app.schema import VerifiedContact


class TestVerifiedContacts(unittest.TestCase):
    def setUp(self):
        self.settings = get_settings()
        self.contacts_path = self.settings.VERIFIED_CONTACTS_PATH

    def test_verified_contacts_file_exists(self):
        self.assertTrue(self.contacts_path.exists(), f"Missing verified contacts file at {self.contacts_path}")

    def test_load_all_contacts(self):
        with open(self.contacts_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertIsInstance(data, list)
        self.assertGreaterEqual(len(data), 5)

        contacts = [VerifiedContact.model_validate(item) for item in data]
        scheme_names = {c.scheme_name for c in contacts}
        self.assertIn("PM-KISAN", scheme_names)
        self.assertIn("PMFBY", scheme_names)
        self.assertIn("Kisan Credit Card", scheme_names)
        self.assertIn("Soil Health Card", scheme_names)

        # Ensure all contacts have valid helpline numbers and official portal
        for c in contacts:
            self.assertGreater(len(c.helpline_numbers), 0, f"No helplines for {c.scheme_name}")
            self.assertTrue(c.official_portal.startswith("https://") or c.official_portal.startswith("http://"),
                            f"Invalid portal URL for {c.scheme_name}")
            self.assertTrue(len(c.address) > 10, f"Missing or incomplete address for {c.scheme_name}")


if __name__ == "__main__":
    unittest.main()
