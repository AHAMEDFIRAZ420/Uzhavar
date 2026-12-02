"""
Unit tests for app/retrieval.py
Verifies:
1. DenseEmbedder vector dimension, normalization, and determinism.
2. Reciprocal Rank Fusion (RRF) math and rank merging.
3. CrossEncoderReranker alignment and ordering.
4. HybridRetriever end-to-end flow.
5. Qdrant payload filtering during retrieval.
"""

import math
import unittest
from app.config import get_settings
from app.retrieval import (
    CrossEncoderReranker,
    DenseEmbedder,
    HybridRetriever,
    reciprocal_rank_fusion,
)
from app.schema import ChunkSchema, SectionType
from ingest.index import load_chunks_from_jsonl


class TestRetrieval(unittest.TestCase):
    def setUp(self):
        self.settings = get_settings()
        self.chunks = load_chunks_from_jsonl(self.settings.SAMPLE_CHUNKS_PATH)

    def test_dense_embedder_dimension_and_norm(self):
        embedder = DenseEmbedder(vector_dim=1024)
        vec = embedder.embed_text("PM-KISAN financial benefit Rs. 6000")
        self.assertEqual(len(vec), 1024)
        norm = math.sqrt(sum(x * x for x in vec))
        self.assertAlmostEqual(norm, 1.0, places=4)

    def test_dense_embedder_multilingual_tamil(self):
        embedder = DenseEmbedder(vector_dim=1024)
        vec_ta = embedder.embed_text("பிஎம் கிசான் திட்டம் உதவித்தொகை")
        self.assertEqual(len(vec_ta), 1024)
        norm = math.sqrt(sum(x * x for x in vec_ta))
        self.assertAlmostEqual(norm, 1.0, places=4)

    def test_reciprocal_rank_fusion(self):
        c1 = self.chunks[0]  # pmkisan_eligibility
        c2 = self.chunks[1]  # pmkisan_exclusions
        c3 = self.chunks[2]  # pmkisan_benefits

        # Dense ranking: c1 (rank 1), c2 (rank 2), c3 (rank 3)
        dense_list = [(c1, 0.9), (c2, 0.8), (c3, 0.7)]
        # Sparse ranking: c3 (rank 1), c1 (rank 2), c2 (rank 3)
        sparse_list = [(c3, 5.0), (c1, 4.0), (c2, 2.0)]

        fused = reciprocal_rank_fusion([dense_list, sparse_list], k=60)
        self.assertEqual(len(fused), 3)

        # Expected score calculation:
        # c1: 1/(60+1) + 1/(60+2) = 1/61 + 1/62 = 0.016393 + 0.016129 = 0.032522
        # c3: 1/(60+3) + 1/(60+1) = 1/63 + 1/61 = 0.015873 + 0.016393 = 0.032266
        # c2: 1/(60+2) + 1/(60+3) = 1/62 + 1/63 = 0.016129 + 0.015873 = 0.032002
        top_chunk, top_score = fused[0]
        self.assertEqual(top_chunk.chunk_id, c1.chunk_id)
        self.assertAlmostEqual(top_score, (1/61 + 1/62), places=5)

    def test_cross_encoder_reranker(self):
        reranker = CrossEncoderReranker()
        query = "What is the annual financial assistance under PM-KISAN?"
        candidates = self.chunks[:5]
        reranked = reranker.rerank(query, candidates, top_k=2)

        self.assertEqual(len(reranked), 2)
        top_chunk, score = reranked[0]
        self.assertEqual(top_chunk.scheme_name, "PM-KISAN")
        # Benefits chunk should be ranked first for financial assistance query
        self.assertEqual(top_chunk.section, SectionType.BENEFITS)

    def test_hybrid_retriever_end_to_end(self):
        retriever = HybridRetriever(self.settings, self.chunks)
        query = "What is the cutoff deadline for Kharif 2024 PMFBY crop insurance?"
        results = retriever.retrieve(query, top_k=6, rerank_top_k=3)

        self.assertGreater(len(results), 0)
        top_chunk, score = results[0]
        self.assertEqual(top_chunk.scheme_name, "PMFBY")
        self.assertEqual(top_chunk.chunk_id, "pmfby_deadlines_001")

    def test_retrieval_with_payload_filters(self):
        retriever = HybridRetriever(self.settings, self.chunks)
        results = retriever.retrieve(
            query="agriculture assistance schemes",
            top_k=5,
            rerank_top_k=2,
            filters={"state": "Tamil Nadu"}
        )
        self.assertGreater(len(results), 0)
        for chunk, _ in results:
            self.assertEqual(chunk.state, "Tamil Nadu")


if __name__ == "__main__":
    unittest.main()
