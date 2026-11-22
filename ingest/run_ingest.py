"""
Uzhavar (KisanSaathi) - End-to-End Ingestion Pipeline Runner
Executes:
1. Fetching document from official gov portal or local cache.
2. Parsing HTML / PDF into structural sections.
3. Section-based chunking adhering to all integrity rules.
4. Validation against ChunkSchema.
5. Indexing into BM25 index and Qdrant vector database with payload filters.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.config import get_settings
from app.schema import ChunkSchema
from ingest.fetch import fetch_document
from ingest.parse import parse_document
from ingest.chunk import create_section_chunks
from ingest.index import (
    load_chunks_from_jsonl,
    save_chunks_to_jsonl,
    BM25Index,
    get_qdrant_client,
    index_chunks_into_qdrant,
)


def run_ingest() -> int:
    settings = get_settings()
    print("🌾 Starting Uzhavar Ingestion Pipeline...")

    # 1. Fetch raw PM-KISAN guideline
    pm_kisan_url = "https://pmkisan.gov.in/sample_pm_kisan_guidelines.html"
    pm_doc = fetch_document(pm_kisan_url, settings=settings)
    print(f" [1/4] Fetched: {pm_doc['source_url']} (cached: {pm_doc['cached']})")

    # 2. Parse HTML structural sections
    sections = parse_document(pm_doc["content"], content_type=pm_doc["content_type"])
    print(f" [2/4] Parsed {len(sections)} structural sections from HTML")

    # 3. Section-based chunking
    metadata = {
        "scheme_level": "central",
        "state": "all",
        "season": "any",
        "source_url": pm_doc["source_url"],
        "source_type": "portal",
        "fetched_on": pm_doc["fetched_on"],
        "language": "en",
        "valid_from": "2019-02-01",
        "valid_to": None,
    }
    new_chunks = create_section_chunks("PM-KISAN", sections, metadata)
    print(f" [3/4] Generated {len(new_chunks)} section chunks:")
    for c in new_chunks:
        print(f"       - Chunk ID: {c.chunk_id:<26} Section: {c.section.value:<14} Text snippet: {c.text[:45]}...")

    # 4. Load baseline sample chunks & build BM25 + Qdrant index
    all_chunks = load_chunks_from_jsonl(settings.SAMPLE_CHUNKS_PATH)
    bm25 = BM25Index(all_chunks)
    bm25_hits = bm25.search("PM-KISAN Rs 6000 installment eligibility", top_k=2)
    print(f" [4/4] BM25 Index built over {len(all_chunks)} chunks.")
    print(f"       Top BM25 hit: {bm25_hits[0][0].chunk_id} (Score: {bm25_hits[0][1]:.3f})")

    # Qdrant indexing
    client = get_qdrant_client(settings)
    qdrant_count = index_chunks_into_qdrant(
        client=client,
        chunks=all_chunks,
        collection_name=settings.QDRANT_COLLECTION
    )
    print(f"       Qdrant collection '{settings.QDRANT_COLLECTION}' indexed with {qdrant_count} chunk payloads.")

    print("\n✅ Ingestion pipeline completed successfully!")
    return len(all_chunks)


if __name__ == "__main__":
    run_ingest()
