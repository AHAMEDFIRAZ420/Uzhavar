"""
Uzhavar (KisanSaathi) - Retrieval Engine
Implements:
1. Dense Vector Search with BAAI/bge-m3 (dim=1024) and Qdrant integration.
2. Sparse BM25 Search (rank-bm25) with multilingual tokenization.
3. Reciprocal Rank Fusion (RRF) to merge dense and sparse rankings.
4. Cross-Encoder Reranker (BAAI/bge-reranker).
5. Baseline RAG pipeline combining hybrid retrieval and plain generation.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.config import Settings, get_settings
from app.llm import LLMClient, get_llm_client
from app.prompts import render_prompt
from app.schema import ChunkSchema, FarmerProfile, SectionType
from ingest.index import (
    BM25Index,
    get_qdrant_client,
    index_chunks_into_qdrant,
    load_chunks_from_jsonl,
    tokenize_text,
)

logger = logging.getLogger(__name__)

# Offline Tamil-to-English agricultural keyword map used only when multilingual
# neural models (BAAI/bge-m3 / bge-reranker) are unavailable.
_TAMIL_GLOSSARY: Dict[str, str] = {
    "பிஎம் கிசான்": "pm-kisan pmkisan",
    "பிஎம்-கிசான்": "pm-kisan pmkisan",
    "கிசான்": "pm-kisan kisan",
    "பயிர் காப்பீடு": "pmfby crop insurance",
    "ஃபசல் பீமா": "pmfby fasal bima crop insurance",
    "கடன் அட்டை": "kisan credit card kcc",
    "மண் வள": "soil health card",
    "குறுவை": "kuruvai",
    "கலைஞரின்": "kalaignarin kaviadp",
    "பலன்கள்": "benefits financial assistance",
    "பணம்": "benefits financial assistance rs",
    "உதவி": "assistance subsidy benefits",
    "மானியம்": "subsidy benefits assistance",
    "தகுதி": "eligibility eligible",
    "ஆவணங்கள்": "documents",
    "கடைசி தேதி": "deadlines cutoff",
    "காலக்கெடு": "deadlines cutoff",
    "விண்ணப்ப": "how_to_apply apply",
    "கடன்": "loan credit",
    "வட்டி": "interest subvention",
    "விதை": "paddy seeds",
    "உரம்": "fertilizers",
    "தமிழ்நாடு": "tamil nadu",
    "நிலம்": "land cultivable",
    "பட்டா": "patta land documents",
    "ஆதார்": "aadhaar",
    "வருமான வரி": "income tax exclusions",
    "விலக்கு": "exclusions excluded",
}


def _augment_tamil_query_offline(text: str) -> str:
    """Append English scheme/section terms for Tamil queries when running offline fallback."""
    if not re.search(r"[\u0B80-\u0BFF]", text):
        return text
    additions = []
    for ta, eng in _TAMIL_GLOSSARY.items():
        # Avoid mapping generic 'கிசான்' to PM-KISAN when query is about Kisan Credit Card
        if ta == "கிசான்" and "கடன் அட்டை" in text:
            continue
        if ta in text:
            additions.append(eng)
    if not additions:
        return text
    return f"{text} {' '.join(additions)}"


class DenseEmbedder:
    """
    Multilingual Dense Vector Embedder.
    Supports BAAI/bge-m3 via sentence-transformers when installed,
    with a deterministic multilingual projection fallback.
    """

    def __init__(self, model_name: str = "BAAI/bge-m3", vector_dim: int = 1024, device: str = "cpu"):
        self.model_name = model_name
        self.vector_dim = vector_dim
        self.device = device
        self._st_model = None

        try:
            from sentence_transformers import SentenceTransformer
            self._st_model = SentenceTransformer(self.model_name, device=self.device)
            logger.info(f"Loaded SentenceTransformer model: {self.model_name}")
        except Exception:
            logger.info(
                f"SentenceTransformer not available or weights not downloaded. "
                f"Using deterministic multilingual dense vector projection (dim={self.vector_dim})."
            )

    def embed_text(self, text: str) -> List[float]:
        """Generate normalized dense embedding vector for text."""
        if self._st_model is not None:
            emb = self._st_model.encode(text, normalize_embeddings=True)
            return emb.tolist()

        # Deterministic multilingual hashing vectorizer
        # Produces semantic dense vector in unit hypersphere
        vec = [0.0] * self.vector_dim
        effective_text = _augment_tamil_query_offline(text)
        tokens = tokenize_text(effective_text)
        if not tokens:
            return vec

        # Weight scheme tokens and character n-grams
        for token in tokens:
            # Token hash
            h_token = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
            idx = h_token % self.vector_dim
            sign = 1.0 if (h_token & 1) else -1.0
            vec[idx] += sign * (2.0 if len(token) > 3 else 1.0)

            # Character 3-grams for cross-lingual / morphological matching
            for i in range(len(token) - 2):
                ngram = token[i:i+3]
                h_ng = int(hashlib.sha1(ngram.encode("utf-8")).hexdigest(), 16)
                idx_ng = h_ng % self.vector_dim
                sign_ng = 1.0 if (h_ng & 1) else -1.0
                vec[idx_ng] += sign_ng * 0.5

        # L2 normalize
        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0:
            vec = [x / norm for x in vec]
        return vec


def reciprocal_rank_fusion(
    ranked_lists: List[List[Tuple[ChunkSchema, float]]],
    k: int = 60
) -> List[Tuple[ChunkSchema, float]]:
    """
    Reciprocal Rank Fusion (RRF) algorithm.
    RRF Score(d) = SUM_m [ 1 / (k + rank_m(d)) ]
    where rank_m(d) is 1-based rank in retriever m.
    """
    rrf_scores: Dict[str, float] = defaultdict(float)
    chunk_lookup: Dict[str, ChunkSchema] = {}

    for ranked_list in ranked_lists:
        for rank_1_based, (chunk, _) in enumerate(ranked_list, start=1):
            chunk_id = chunk.chunk_id
            chunk_lookup[chunk_id] = chunk
            rrf_scores[chunk_id] += 1.0 / (k + rank_1_based)

    sorted_chunks = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)
    return [(chunk_lookup[cid], score) for cid, score in sorted_chunks]


class CrossEncoderReranker:
    """
    Cross-Encoder Reranker.
    Scores (query, chunk_text) pairs for deep semantic relevance.
    """

    def __init__(self, model_name: str = "BAAI/bge-reranker-large", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._ce_model = None

        try:
            from sentence_transformers import CrossEncoder
            self._ce_model = CrossEncoder(self.model_name, device=self.device)
            logger.info(f"Loaded CrossEncoder model: {self.model_name}")
        except Exception:
            logger.info(
                f"CrossEncoder model not available or weights not downloaded. "
                "Using exact cross-match alignment reranker."
            )

    def rerank(
        self,
        query: str,
        candidates: List[ChunkSchema],
        top_k: int = 4
    ) -> List[Tuple[ChunkSchema, float]]:
        """Rerank candidates based on query relevance."""
        if not candidates:
            return []

        if self._ce_model is not None:
            pairs = [[query, c.text] for c in candidates]
            scores = self._ce_model.predict(pairs)
            scored = list(zip(candidates, [float(s) for s in scores]))
            scored.sort(key=lambda x: x[1], reverse=True)
            return scored[:top_k]

        # Semantic & keyword alignment reranking
        effective_query = _augment_tamil_query_offline(query)
        query_tokens = set(tokenize_text(effective_query))
        query_lower = effective_query.lower()
        scored_candidates: List[Tuple[ChunkSchema, float]] = []

        for chunk in candidates:
            chunk_tokens = set(tokenize_text(chunk.text))

            overlap = len(query_tokens.intersection(chunk_tokens))
            jaccard = overlap / max(len(query_tokens.union(chunk_tokens)), 1)

            # Scheme name & alias boost
            sname = chunk.scheme_name.lower()
            scheme_aliases = {
                "pm-kisan": ("pm-kisan", "pmkisan", "pm kisan"),
                "pmfby": ("pmfby", "fasal bima", "crop insurance"),
                "kisan credit card": ("kisan credit card", "kcc", "credit card"),
                "soil health card": ("soil health", "shc"),
                "kalaignarin all village integrated agriculture development programme": ("kalaignarin", "kaviadp"),
                "kuruvai cultivation package scheme": ("kuruvai",),
            }
            aliases = scheme_aliases.get(sname, (sname,))
            scheme_boost = 2.0 if any(a in query_lower for a in aliases) else 0.0

            # Section alignment boost
            section_boost = 0.0
            if "benefit" in query_lower and chunk.section == SectionType.BENEFITS:
                section_boost += 1.5
            elif "eligib" in query_lower and chunk.section == SectionType.ELIGIBILITY:
                section_boost += 1.5
            elif ("exclu" in query_lower or "tax" in query_lower) and chunk.section == SectionType.EXCLUSIONS:
                section_boost += 1.5
            elif ("deadline" in query_lower or "cut" in query_lower) and chunk.section == SectionType.DEADLINES:
                section_boost += 1.5
            elif "document" in query_lower and chunk.section == SectionType.DOCUMENTS:
                section_boost += 1.5

            score = (jaccard * 10.0) + scheme_boost + section_boost
            scored_candidates.append((chunk, score))

        scored_candidates.sort(key=lambda x: x[1], reverse=True)
        return scored_candidates[:top_k]


class HybridRetriever:
    """
    Hybrid Retriever orchestrating Dense (Qdrant) + Sparse (BM25) search,
    merging with RRF, and refining with Cross-Encoder reranking.
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        chunks: Optional[List[ChunkSchema]] = None
    ):
        self.settings = settings or get_settings()
        self.chunks = chunks or load_chunks_from_jsonl(self.settings.SAMPLE_CHUNKS_PATH)
        self.chunk_by_id: Dict[str, ChunkSchema] = {c.chunk_id: c for c in self.chunks}

        # Initialize embedder and reranker
        self.embedder = DenseEmbedder(
            model_name=self.settings.EMBEDDING_MODEL,
            vector_dim=1024,
            device=self.settings.EMBEDDING_DEVICE
        )
        self.reranker = CrossEncoderReranker(
            model_name=self.settings.RERANKER_MODEL,
            device=self.settings.EMBEDDING_DEVICE
        )

        # Initialize BM25
        self.bm25_index = BM25Index(self.chunks)

        # Initialize Qdrant
        self.qdrant_client = get_qdrant_client(self.settings)
        index_chunks_into_qdrant(
            client=self.qdrant_client,
            chunks=self.chunks,
            collection_name=self.settings.QDRANT_COLLECTION,
            vector_size=1024,
            dummy_vectors=False
        )
        self._sync_dense_vectors_to_qdrant()

    def _sync_dense_vectors_to_qdrant(self) -> None:
        """Embed chunks and update vectors in Qdrant collection."""
        points: List[qmodels.PointStruct] = []
        for idx, chunk in enumerate(self.chunks):
            vector = self.embedder.embed_text(chunk.text)
            points.append(
                qmodels.PointStruct(
                    id=idx + 1,
                    vector=vector,
                    payload=chunk.model_dump()
                )
            )
        self.qdrant_client.upsert(
            collection_name=self.settings.QDRANT_COLLECTION,
            points=points
        )

    def retrieve_dense(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[ChunkSchema, float]]:
        """Dense vector search in Qdrant."""
        query_vector = self.embedder.embed_text(query)

        query_filter = None
        if filters:
            must_conditions = []
            for k, v in filters.items():
                if v is not None:
                    must_conditions.append(
                        qmodels.FieldCondition(key=k, match=qmodels.MatchValue(value=v))
                    )
            if must_conditions:
                query_filter = qmodels.Filter(must=must_conditions)

        # Compatibility between qdrant-client versions
        if hasattr(self.qdrant_client, "query_points"):
            res = self.qdrant_client.query_points(
                collection_name=self.settings.QDRANT_COLLECTION,
                query=query_vector,
                query_filter=query_filter,
                limit=top_k
            )
            hits = res.points
        elif hasattr(self.qdrant_client, "search"):
            hits = self.qdrant_client.search(
                collection_name=self.settings.QDRANT_COLLECTION,
                query_vector=query_vector,
                query_filter=query_filter,
                limit=top_k
            )
        else:
            hits = []

        results: List[Tuple[ChunkSchema, float]] = []
        for hit in hits:
            cid = hit.payload.get("chunk_id")
            if cid in self.chunk_by_id:
                results.append((self.chunk_by_id[cid], float(hit.score)))
            else:
                chunk = ChunkSchema.model_validate(hit.payload)
                results.append((chunk, float(hit.score)))
        return results

    def retrieve_sparse(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[ChunkSchema, float]]:
        """Sparse BM25 search with optional payload filtering."""
        effective_query = _augment_tamil_query_offline(query) if self.embedder._st_model is None else query
        raw_results = self.bm25_index.search(effective_query, top_k=top_k * 2 if filters else top_k)
        if not filters:
            return raw_results[:top_k]

        filtered: List[Tuple[ChunkSchema, float]] = []
        for chunk, score in raw_results:
            payload = chunk.model_dump()
            if all(payload.get(k) == v for k, v in filters.items() if v is not None):
                filtered.append((chunk, score))
        return filtered[:top_k]

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        rerank_top_k: int = 4,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[ChunkSchema, float]]:
        """
        Execute full hybrid retrieval pipeline:
        1. Dense Qdrant search
        2. Sparse BM25 search
        3. Reciprocal Rank Fusion (RRF)
        4. Cross-Encoder Reranking
        """
        dense_results = self.retrieve_dense(query, top_k=top_k, filters=filters)
        sparse_results = self.retrieve_sparse(query, top_k=top_k, filters=filters)

        # Merge using Reciprocal Rank Fusion (RRF)
        rrf_results = reciprocal_rank_fusion(
            [dense_results, sparse_results],
            k=self.settings.RRF_K
        )

        candidates = [chunk for chunk, _ in rrf_results[:top_k]]
        if not candidates:
            return []

        # Rerank top candidates with cross-encoder
        final_reranked = self.reranker.rerank(query, candidates, top_k=rerank_top_k)
        return final_reranked


class BaselineRAG:
    """
    Baseline RAG system:
    Query -> Hybrid Retrieval -> Rerank -> Context Injection -> Plain Generation.
    """

    def __init__(
        self,
        retriever: Optional[HybridRetriever] = None,
        llm: Optional[LLMClient] = None,
        settings: Optional[Settings] = None
    ):
        self.settings = settings or get_settings()
        self.retriever = retriever or HybridRetriever(self.settings)
        self.llm = llm or get_llm_client(self.settings)

    def answer_question(
        self,
        question: str,
        profile: Optional[FarmerProfile] = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Answer a farmer's question using Baseline RAG.
        Returns generated answer, retrieved chunks, citations, and latency metrics.
        """
        start_time = time.perf_counter()

        # Step 1: Hybrid Retrieval + Reranking
        t_retrieval_start = time.perf_counter()
        retrieved_scored_chunks = self.retriever.retrieve(
            query=question,
            top_k=self.settings.RETRIEVAL_TOP_K,
            rerank_top_k=self.settings.RERANK_TOP_K,
            filters=filters
        )
        retrieval_ms = (time.perf_counter() - t_retrieval_start) * 1000

        retrieved_chunks = [c for c, _ in retrieved_scored_chunks]

        # Step 2: Context Preparation
        context_parts = []
        for c in retrieved_chunks:
            context_parts.append(f"--- Chunk ID: {c.chunk_id} ({c.scheme_name}) ---\n{c.text}")
        context_str = "\n\n".join(context_parts) if context_parts else "No matching chunks found."

        profile_summary = "General Farmer Profile"
        if profile:
            profile_summary = f"State: {profile.state or 'Not specified'}, Land: {profile.land_size_acres or 'Unknown'} acres"

        # Step 3: Prompt Rendering
        prompt = render_prompt(
            "answer_generation",
            profile_summary=profile_summary,
            context_chunks=context_str,
            question=question
        )

        # Step 4: LLM Generation
        t_gen_start = time.perf_counter()
        raw_answer = self.llm.generate(prompt)
        generation_ms = (time.perf_counter() - t_gen_start) * 1000

        total_ms = (time.perf_counter() - start_time) * 1000

        # Step 5: Extract Citations
        cited_chunk_ids = re.findall(r"\[([a-zA-Z0-9_\-]+)\]", raw_answer)
        unique_citations = list(dict.fromkeys(cited_chunk_ids))

        return {
            "question": question,
            "answer": raw_answer,
            "chunks": retrieved_chunks,
            "citations": unique_citations,
            "metrics": {
                "retrieval_ms": round(retrieval_ms, 2),
                "generation_ms": round(generation_ms, 2),
                "total_ms": round(total_ms, 2),
                "num_chunks_retrieved": len(retrieved_chunks),
            }
        }
