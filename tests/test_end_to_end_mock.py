"""
End-to-end mock test verifying that configuration, data loading, verified contacts,
prompt rendering, and LLM response generation work cohesively without scraping.
"""

import unittest
from app.config import get_settings
from app.schema import ChunkSchema, VerifiedContact, FarmerProfile
from app.llm import get_llm_client
from app.prompts import render_prompt
from ingest.index import load_chunks_from_jsonl


class TestEndToEndMock(unittest.TestCase):
    def test_pipeline_flow(self):
        settings = get_settings()
        # 1. Load sample dataset
        chunks = load_chunks_from_jsonl(settings.SAMPLE_CHUNKS_PATH)
        self.assertEqual(len(chunks), 10)

        # 2. Select PM-KISAN chunk
        pmkisan_chunks = [c for c in chunks if c.scheme_name == "PM-KISAN" and c.section == "benefits"]
        self.assertTrue(len(pmkisan_chunks) > 0)
        target_chunk = pmkisan_chunks[0]

        # 3. Simulate Farmer Profile
        profile = FarmerProfile(state="Tamil Nadu", owns_land=True, land_size_acres=2.5)

        # 4. Render Prompt with Untrusted retrieved data safeguards
        prompt = render_prompt(
            "answer_generation",
            profile_summary=f"State: {profile.state}, Land: {profile.land_size_acres} acres",
            context_chunks=f"Chunk ID: {target_chunk.chunk_id}\n{target_chunk.text}",
            question="How much financial benefit does PM-KISAN provide?"
        )

        # 5. Generate Answer via unified LLM interface
        client = get_llm_client(settings)
        answer = client.generate(prompt)

        # 6. Verify chunk citation presence in generated answer
        self.assertIn(f"[{target_chunk.chunk_id}]", answer)
        self.assertIn("6,000", answer)


if __name__ == "__main__":
    unittest.main()
