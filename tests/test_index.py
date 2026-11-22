"""
Unit tests for ingest/index.py
Verifies:
1. BM25 index creation and tokenized query scoring.
2. Qdrant payload storage with payload metadata.
3. In-memory fallback and resilience.
"""

import unittest
from ingest.index import (
    BM25Index,
    tokenize_text,
    get_qdrant_client,
    index_chunks_into_qdrant,
    load_chunks_from_jsonl,
)
from app.config import get_settings


class TestIndex(unittest.TestCase):
    def setUp(self):
        self.settings = get_settings()
        self.chunks = load_chunks_from_jsonl(self.settings.SAMPLE_CHUNKS_PATH)

    def test_tokenize_text(self):
        tokens = tokenize_text("PM-KISAN installment: Rs. 2,000 for farmers in தமிழ்!")
        self.assertIn("pm", tokens)
        self.assertIn("kisan", tokens)
        self.assertIn("installment", tokens)
        self.assertIn("2", tokens)
        self.assertIn("000", tokens)
        self.assertIn("தமிழ்", tokens)

    def test_bm25_search_retrieves_relevant_chunks(self):
        bm25_idx = BM25Index(self.chunks)
        results = bm25_idx.search("PM-KISAN financial benefit installments DBT", top_k=3)
        self.assertGreater(len(results), 0)
        top_chunk, score = results[0]
        self.assertEqual(top_chunk.scheme_name, "PM-KISAN")
        self.assertIn(top_chunk.section.value, ["benefits", "eligibility"])
        self.assertGreater(score, 0.0)

    def test_qdrant_in_memory_indexing_and_payload_filters(self):
        # Create embedded in-memory client
        client = get_qdrant_client(self.settings)
        collection = "test_uzhavar_collection"

        indexed_count = index_chunks_into_qdrant(
            client=client,
            chunks=self.chunks,
            collection_name=collection,
            vector_size=64,
            dummy_vectors=True
        )
        self.assertEqual(indexed_count, 10)

        # Verify collection exists
        info = client.get_collection(collection_name=collection)
        self.assertEqual(info.points_count, 10)

        # Verify payload search with filter
        from qdrant_client.http import models as qmodels
        tn_records, _ = client.scroll(
            collection_name=collection,
            scroll_filter=qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="state",
                        match=qmodels.MatchValue(value="Tamil Nadu")
                    )
                ]
            )
        )
        self.assertGreaterEqual(len(tn_records), 2)
        for rec in tn_records:
            self.assertEqual(rec.payload["state"], "Tamil Nadu")


if __name__ == "__main__":
    unittest.main()
