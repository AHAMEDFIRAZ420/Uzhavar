"""
Uzhavar (KisanSaathi) - Indexing Module
Manages:
1. JSONL chunk persistence and validation.
2. Qdrant vector database collection setup & payload indexing with filters.
3. Sparse BM25 (rank-bm25) index construction and tokenization.
Supports both remote Docker Qdrant (localhost:6333) and local/in-memory Qdrant.
"""

from __future__ import annotations

import json
import logging
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rank_bm25 import BM25Okapi
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.config import Settings, get_settings
from app.schema import ChunkSchema

logger = logging.getLogger(__name__)


def tokenize_text(text: str) -> List[str]:
    """Simple multilingual-friendly whitespace & punctuation tokenization."""
    import re
    tokens = re.findall(r"[\w\u0B80-\u0BFF]+", text.lower())
    return tokens


def load_chunks_from_jsonl(file_path: Path) -> List[ChunkSchema]:
    """Load and strictly validate chunks from a JSONL file."""
    if not file_path.exists():
        raise FileNotFoundError(f"Chunks file not found at {file_path}")

    chunks: List[ChunkSchema] = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                chunk = ChunkSchema.model_validate(data)
                chunks.append(chunk)
            except Exception as e:
                logger.error(f"Failed to validate chunk at line {line_num}: {e}")
                raise ValueError(f"Line {line_num} in {file_path} failed validation: {e}")

    logger.info(f"Loaded {len(chunks)} valid chunks from {file_path}")
    return chunks


def save_chunks_to_jsonl(chunks: List[ChunkSchema], file_path: Path) -> None:
    """Save chunks to JSONL file."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk.model_dump(), ensure_ascii=False) + "\n")
    logger.info(f"Saved {len(chunks)} chunks to {file_path}")


class BM25Index:
    """Manages BM25 sparse index over scheme chunks."""

    def __init__(self, chunks: Optional[List[ChunkSchema]] = None):
        self.chunks: List[ChunkSchema] = chunks or []
        self.corpus: List[List[str]] = [tokenize_text(c.text) for c in self.chunks]
        self.bm25: Optional[BM25Okapi] = BM25Okapi(self.corpus) if self.corpus else None

    def search(self, query: str, top_k: int = 10) -> List[Tuple[ChunkSchema, float]]:
        """Search BM25 index returning chunks with scores."""
        if not self.bm25 or not self.chunks:
            return []
        tokenized_query = tokenize_text(query)
        scores = self.bm25.get_scores(tokenized_query)
        scored_pairs = list(zip(self.chunks, scores))
        scored_pairs.sort(key=lambda x: x[1], reverse=True)
        return [(chunk, float(score)) for chunk, score in scored_pairs[:top_k] if score > 0]

    def save(self, path: Path) -> None:
        """Persist BM25 index to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"chunks": [c.model_dump() for c in self.chunks]}, f)

    @classmethod
    def load(cls, path: Path) -> BM25Index:
        """Load BM25 index from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        chunks = [ChunkSchema.model_validate(c) for c in data["chunks"]]
        return cls(chunks)


def get_qdrant_client(settings: Optional[Settings] = None) -> QdrantClient:
    """
    Instantiate QdrantClient based on settings.
    Falls back gracefully to in-memory if host connection fails.
    """
    if settings is None:
        settings = get_settings()

    if settings.QDRANT_IN_MEMORY:
        logger.info("Initializing in-memory embedded Qdrant client")
        return QdrantClient(":memory:")

    try:
        client = QdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT, timeout=2.0)
        # Quick health probe
        client.get_collections()
        return client
    except Exception as e:
        logger.warning(
            f"Could not connect to Qdrant at {settings.QDRANT_HOST}:{settings.QDRANT_PORT}: {e}. "
            "Falling back to embedded in-memory Qdrant instance."
        )
        return QdrantClient(":memory:")


def index_chunks_into_qdrant(
    client: QdrantClient,
    chunks: List[ChunkSchema],
    collection_name: str = "uzhavar_chunks",
    vector_size: int = 1024,
    dummy_vectors: bool = True
) -> int:
    """
    Create collection if not present and index chunk payloads with vector embeddings.
    """
    collections = [c.name for c in client.get_collections().collections]
    if collection_name not in collections:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=qmodels.VectorParams(
                size=vector_size,
                distance=qmodels.Distance.COSINE
            )
        )
        logger.info(f"Created Qdrant collection '{collection_name}' with vector size {vector_size}")

    points: List[qmodels.PointStruct] = []
    import hashlib
    for idx, chunk in enumerate(chunks):
        # Deterministic dummy vector based on text hash when running without embedding model
        if dummy_vectors:
            h = hashlib.sha256(chunk.text.encode("utf-8")).digest()
            vector = [(b / 255.0) - 0.5 for b in h]
            # Pad or truncate to vector_size
            while len(vector) < vector_size:
                vector.extend(vector[:vector_size - len(vector)])
            vector = vector[:vector_size]
        else:
            vector = [0.0] * vector_size

        payload = chunk.model_dump()
        points.append(
            qmodels.PointStruct(
                id=idx + 1,
                vector=vector,
                payload=payload
            )
        )

    client.upsert(collection_name=collection_name, points=points)
    logger.info(f"Upserted {len(points)} chunk payloads into Qdrant collection '{collection_name}'")
    return len(points)


if __name__ == "__main__":
    settings = get_settings()
    chunks = load_chunks_from_jsonl(settings.SAMPLE_CHUNKS_PATH)
    print(f"Loaded {len(chunks)} chunks.")

    # Test BM25
    bm25_idx = BM25Index(chunks)
    res = bm25_idx.search("PM-KISAN benefits installment amount", top_k=3)
    print(f"BM25 Search found {len(res)} matching chunks:")
    for c, score in res:
        print(f"  [{score:.3f}] {c.chunk_id} - {c.scheme_name} ({c.section.value})")

    # Test Qdrant
    q_client = get_qdrant_client(settings)
    indexed = index_chunks_into_qdrant(q_client, chunks, collection_name=settings.QDRANT_COLLECTION)
    print(f"Qdrant indexed {indexed} points successfully.")
