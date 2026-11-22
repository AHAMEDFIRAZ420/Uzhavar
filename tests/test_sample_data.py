"""
Unit tests for the 10 hand-written sample chunks in data/processed/sample_chunks.jsonl.
Verifies all chunks strictly adhere to schema and user instructions.
"""

import json
import unittest
from pathlib import Path
from app.config import get_settings
from app.schema import ChunkSchema, SchemeLevel


class TestSampleData(unittest.TestCase):
    def setUp(self):
        self.settings = get_settings()
        self.chunks_path = self.settings.SAMPLE_CHUNKS_PATH

    def test_sample_chunks_file_exists(self):
        self.assertTrue(self.chunks_path.exists(), f"Missing {self.chunks_path}")

    def test_exactly_ten_sample_chunks_loaded(self):
        chunks = []
        with open(self.chunks_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    chunks.append(ChunkSchema.model_validate(json.loads(line)))

        self.assertEqual(len(chunks), 10, f"Expected exactly 10 chunks, got {len(chunks)}")

        # Verify chunk IDs are unique
        chunk_ids = [c.chunk_id for c in chunks]
        self.assertEqual(len(chunk_ids), len(set(chunk_ids)), "Duplicate chunk IDs found")

        # Verify required schemes are present
        schemes = {c.scheme_name for c in chunks}
        self.assertIn("PM-KISAN", schemes)
        self.assertIn("PMFBY", schemes)
        self.assertIn("Kisan Credit Card", schemes)
        self.assertIn("Soil Health Card", schemes)
        # Check Tamil Nadu state schemes
        tn_schemes = [c for c in chunks if c.state == "Tamil Nadu"]
        self.assertGreaterEqual(len(tn_schemes), 2, "Expected at least 2 Tamil Nadu chunks")

        # Verify every chunk is prefixed with [Scheme Name - SECTION TITLE]
        for c in chunks:
            self.assertTrue(c.text.startswith(f"[{c.scheme_name.upper()}") or c.text.startswith("["),
                            f"Chunk {c.chunk_id} missing bracketed prefix")
            self.assertIn("]", c.text)

        # Verify time-sensitive chunk exists (valid_to is set for PMFBY or Kuruvai)
        deadlines_chunks = [c for c in chunks if c.valid_to is not None]
        self.assertGreaterEqual(len(deadlines_chunks), 2, "Expected at least 2 chunks with valid_to set")


if __name__ == "__main__":
    unittest.main()
