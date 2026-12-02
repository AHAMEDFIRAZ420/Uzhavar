"""
Uzhavar (KisanSaathi) - FastAPI Service
Endpoints:
- POST /chat
- GET/DELETE /session/{session_id}/profile
- GET /health
- POST /ingest (admin)

Privacy guarantee: session profiles are kept strictly in-memory and never logged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Header, HTTPException

from app.config import Settings, get_settings
from app.graph import create_uzhavar_graph, run_uzhavar_query
from app.llm import LLMClient, get_llm_client
from app.retrieval import HybridRetriever
from app.schema import (
    ChatRequest,
    ChatResponse,
    ConfidenceLevel,
    EligibilityCheckItem,
    IngestRequest,
    IngestResponse,
    SessionProfileResponse,
    SourceItem,
)
from ingest.chunk import create_section_chunks
from ingest.fetch import fetch_document, is_trusted_gov_domain
from ingest.index import load_chunks_from_jsonl
from ingest.parse import parse_document

app = FastAPI(
    title="Uzhavar (KisanSaathi) API",
    version="0.1.0",
    description="Self-aware RAG assistant for Indian farmer schemes (demo/portfolio project).",
)


class _RuntimeContainer:
    """Holds in-memory sessions, retriever, and compiled LangGraph."""

    def __init__(self) -> None:
        self.settings: Optional[Settings] = None
        self.llm: Optional[LLMClient] = None
        self.retriever: Optional[HybridRetriever] = None
        self.graph: Any = None
        self.sessions: Dict[str, Dict[str, Any]] = {}

    def ensure_initialized(self, settings: Optional[Settings] = None) -> None:
        if self.graph is not None and settings is None:
            return
        self.settings = settings or self.settings or get_settings()
        self.llm = get_llm_client(self.settings)
        chunks = load_chunks_from_jsonl(self.settings.SAMPLE_CHUNKS_PATH)
        self.retriever = HybridRetriever(settings=self.settings, chunks=chunks)
        self.graph = create_uzhavar_graph(
            settings=self.settings,
            llm=self.llm,
            retriever=self.retriever,
        )

    def rebuild_with_chunks(self, chunks: List[Any]) -> int:
        self.settings = self.settings or get_settings()
        self.llm = self.llm or get_llm_client(self.settings)
        self.retriever = HybridRetriever(settings=self.settings, chunks=chunks)
        self.graph = create_uzhavar_graph(
            settings=self.settings,
            llm=self.llm,
            retriever=self.retriever,
        )
        return len(chunks)


_runtime = _RuntimeContainer()


def get_runtime() -> _RuntimeContainer:
    _runtime.ensure_initialized()
    return _runtime


def reset_runtime(settings: Optional[Settings] = None) -> _RuntimeContainer:
    """Reset in-memory sessions and rebuild graph (useful in tests)."""
    _runtime.sessions.clear()
    _runtime.graph = None
    _runtime.ensure_initialized(settings=settings)
    return _runtime


@app.get("/health")
def health_check() -> Dict[str, Any]:
    rt = get_runtime()
    chunk_count = len(rt.retriever.chunks) if rt.retriever else 0
    return {
        "status": "ok",
        "service": "Uzhavar",
        "version": "0.1.0",
        "llm_provider": rt.settings.LLM_PROVIDER if rt.settings else "mock",
        "chunks_indexed": chunk_count,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    rt = get_runtime()
    # Session profile is stored strictly in-memory and never logged
    current_profile = dict(rt.sessions.get(request.session_id) or {})

    result = run_uzhavar_query(
        question=request.message,
        profile=current_profile,
        session_id=request.session_id,
        language=request.language,
        graph=rt.graph,
    )

    updated_profile = result.get("profile")
    if isinstance(updated_profile, dict):
        rt.sessions[request.session_id] = {
            k: v for k, v in updated_profile.items() if v is not None
        }

    eligibility_items = [
        EligibilityCheckItem.model_validate(item)
        for item in (result.get("eligibility") or [])
    ]
    sources = [
        SourceItem(
            chunk_id=src.get("chunk_id"),
            title=src["title"],
            url=src["url"],
            updated=src["updated"],
        )
        for src in (result.get("sources") or [])
    ]
    raw_conf = result.get("confidence", "low")
    try:
        confidence = ConfidenceLevel(raw_conf)
    except ValueError:
        confidence = ConfidenceLevel.LOW

    return ChatResponse(
        answer=result.get("answer", ""),
        confidence=confidence,
        eligibility=eligibility_items,
        sources=sources,
        warnings=list(result.get("warnings") or []),
        trace=list(result.get("trace") or []),
    )


@app.get("/session/{session_id}/profile", response_model=SessionProfileResponse)
def get_session_profile(session_id: str) -> SessionProfileResponse:
    rt = get_runtime()
    profile = dict(rt.sessions.get(session_id) or {})
    return SessionProfileResponse(session_id=session_id, profile=profile)


@app.delete("/session/{session_id}/profile")
def delete_session_profile(session_id: str) -> Dict[str, str]:
    rt = get_runtime()
    rt.sessions.pop(session_id, None)
    return {"status": "deleted", "session_id": session_id}


@app.post("/ingest", response_model=IngestResponse)
def admin_ingest(
    request: IngestRequest,
    x_admin_token: Optional[str] = Header(default=None),
) -> IngestResponse:
    rt = get_runtime()
    assert rt.settings is not None

    if rt.settings.ADMIN_API_TOKEN and x_admin_token != rt.settings.ADMIN_API_TOKEN:
        raise HTTPException(status_code=403, detail="Invalid or missing admin token.")

    chunks = list(rt.retriever.chunks) if rt.retriever else []
    existing_ids = {c.chunk_id for c in chunks}

    if request.jsonl_path:
        loaded = load_chunks_from_jsonl(Path(request.jsonl_path))
        for c in loaded:
            if c.chunk_id not in existing_ids:
                chunks.append(c)
                existing_ids.add(c.chunk_id)

    for url in request.urls:
        if not is_trusted_gov_domain(url):
            raise HTTPException(
                status_code=400,
                detail=f"Untrusted URL '{url}'. Only .gov.in and .nic.in domains are allowed.",
            )
        doc = fetch_document(url, settings=rt.settings, save_raw=False)
        sections = parse_document(doc["content"], content_type=doc["content_type"])
        new_chunks = create_section_chunks(
            scheme_name=request.scheme_name or "Government Scheme",
            raw_sections=sections,
            metadata={
                "scheme_level": request.scheme_level.value,
                "state": request.state,
                "season": "any",
                "source_url": doc["source_url"],
                "source_type": "portal",
                "fetched_on": doc["fetched_on"],
                "language": "en",
            },
        )
        for c in new_chunks:
            if c.chunk_id not in existing_ids:
                chunks.append(c)
                existing_ids.add(c.chunk_id)

    if not request.jsonl_path and not request.urls:
        chunks = load_chunks_from_jsonl(rt.settings.SAMPLE_CHUNKS_PATH)

    count = rt.rebuild_with_chunks(chunks)
    return IngestResponse(
        status="ok",
        chunks_indexed=count,
        collection=rt.settings.QDRANT_COLLECTION,
    )
