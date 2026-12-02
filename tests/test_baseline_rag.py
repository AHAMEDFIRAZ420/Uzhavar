"""
Unit tests for BaselineRAG pipeline.
Verifies plain generation, citation extraction, farmer profile injection,
and multilingual performance.
"""

import unittest
from app.config import get_settings
from app.retrieval import BaselineRAG, HybridRetriever
from app.schema import FarmerProfile
from ingest.index import load_chunks_from_jsonl


class TestBaselineRAG(unittest.TestCase):
    def setUp(self):
        self.settings = get_settings()
        self.chunks = load_chunks_from_jsonl(self.settings.SAMPLE_CHUNKS_PATH)
        self.retriever = HybridRetriever(self.settings, self.chunks)
        self.rag = BaselineRAG(retriever=self.retriever, settings=self.settings)

    def test_baseline_answer_pmkisan(self):
        result = self.rag.answer_question("What is the annual benefit amount under PM-KISAN?")
        self.assertIn("answer", result)
        self.assertIn("chunks", result)
        self.assertIn("citations", result)
        self.assertIn("metrics", result)

        # Verify citation matches retrieved chunks
        citations = result["citations"]
        retrieved_ids = [c.chunk_id for c in result["chunks"]]
        self.assertTrue(len(citations) > 0)
        self.assertTrue(any(cit in retrieved_ids for cit in citations))
        self.assertIn("pmkisan_benefits_001", retrieved_ids)

    def test_baseline_answer_with_profile(self):
        profile = FarmerProfile(state="Tamil Nadu", owns_land=True, land_size_acres=2.0)
        result = self.rag.answer_question(
            question="What documents do I need to apply for PM-KISAN?",
            profile=profile
        )
        retrieved_ids = [c.chunk_id for c in result["chunks"]]
        self.assertIn("pmkisan_documents_001", retrieved_ids)
        self.assertIn("pmkisan_documents_001", result["citations"])

    def test_baseline_latency_metrics_captured(self):
        result = self.rag.answer_question("Tell me about Kisan Credit Card interest rates")
        metrics = result["metrics"]
        self.assertIn("retrieval_ms", metrics)
        self.assertIn("generation_ms", metrics)
        self.assertIn("total_ms", metrics)
        self.assertGreater(metrics["total_ms"], 0)
        self.assertGreater(metrics["num_chunks_retrieved"], 0)

    def test_baseline_tamil_query(self):
        result = self.rag.answer_question("பிஎம் கிசான் திட்டத்தின் பலன்கள் என்ன?")
        self.assertGreater(len(result["chunks"]), 0)
        # Should retrieve PM-KISAN benefits
        chunk_ids = [c.chunk_id for c in result["chunks"]]
        self.assertIn("pmkisan_benefits_001", chunk_ids)


if __name__ == "__main__":
    unittest.main()
