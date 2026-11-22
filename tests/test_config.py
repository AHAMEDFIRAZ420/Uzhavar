"""
Unit tests for configuration loading and environment overrides.
"""

import os
import unittest
from pathlib import Path
from app.config import Settings, get_settings


class TestConfig(unittest.TestCase):
    def test_default_settings(self):
        settings = Settings()
        self.assertEqual(settings.LLM_PROVIDER, "mock")
        self.assertEqual(settings.LLM_MODEL, "gemini-1.5-flash")
        self.assertEqual(settings.EMBEDDING_MODEL, "BAAI/bge-m3")
        self.assertEqual(settings.RERANKER_MODEL, "BAAI/bge-reranker-large")
        self.assertEqual(settings.QDRANT_HOST, "localhost")
        self.assertEqual(settings.QDRANT_PORT, 6333)
        self.assertEqual(settings.MAX_RETRIES, 2)
        self.assertEqual(settings.GRADE_THRESHOLD, 0.7)

    def test_paths_exist_or_valid(self):
        settings = Settings()
        self.assertIsInstance(settings.BASE_DIR, Path)
        self.assertIsInstance(settings.VERIFIED_CONTACTS_PATH, Path)
        self.assertTrue(settings.VERIFIED_CONTACTS_PATH.exists())
        self.assertTrue(settings.SAMPLE_CHUNKS_PATH.exists())

    def test_custom_env_override(self):
        os.environ["LLM_PROVIDER"] = "mock"
        os.environ["LLM_MODEL"] = "custom-test-model"
        settings = Settings()
        self.assertEqual(settings.LLM_MODEL, "custom-test-model")
        del os.environ["LLM_MODEL"]


if __name__ == "__main__":
    unittest.main()
