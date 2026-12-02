"""
Integration tests for the compiled LangGraph self-aware RAG state machine.
Covers happy path, clarification, retries + web fallback + abstention,
verify regeneration loop guard, verified contacts loading, and Tamil queries.
"""

from typing import Any, Optional, Type, TypeVar
from pydantic import BaseModel

from app.config import Settings
from app.graph import create_uzhavar_graph, run_uzhavar_query
from app.llm import LLMClient, get_llm_client
from app.nodes.contacts import load_verified_contacts
from app.nodes.retrieve_grade import select_trusted_fallback_urls
from app.retrieval import HybridRetriever
from ingest.fetch import is_trusted_gov_domain
from ingest.index import load_chunks_from_jsonl

T = TypeVar("T", bound=BaseModel)


class UngroundedLLM(LLMClient):
    """Test double that generates answers without citations to exercise verify loop guard."""

    def __init__(self, settings: Settings):
        super().__init__(settings)
        self.delegate = get_llm_client(settings)

    def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs: Any) -> str:
        if "FARMER QUESTION:" in prompt and "VERIFIED CONTEXT CHUNKS:" in prompt:
            return "This is an unsupported answer with no chunk citations."
        return self.delegate.generate(prompt, system_prompt=system_prompt, **kwargs)

    def generate_structured(
        self, prompt: str, schema: Type[T], system_prompt: Optional[str] = None, **kwargs: Any
    ) -> T:
        return self.delegate.generate_structured(prompt, schema, system_prompt=system_prompt, **kwargs)


def _build_test_graph(llm: Optional[LLMClient] = None):
    settings = Settings(LLM_PROVIDER="mock", QDRANT_IN_MEMORY=True)
    chunks = load_chunks_from_jsonl(settings.SAMPLE_CHUNKS_PATH)
    retriever = HybridRetriever(settings=settings, chunks=chunks)
    llm_client = llm or get_llm_client(settings)
    return settings, create_uzhavar_graph(settings=settings, llm=llm_client, retriever=retriever)


def test_graph_happy_path_with_trace():
    _, graph = _build_test_graph()
    result = run_uzhavar_query(
        "What is the annual financial benefit under PM-KISAN?",
        graph=graph,
    )
    assert "[pmkisan_benefits_001]" in result["answer"]
    assert result["verified_ok"] is True
    assert result["retries"] == 0
    assert len(result["sources"]) >= 1
    trace_joined = "\n".join(result["trace"])
    for step in ("extract_profile:", "rewrite", "hybrid_retrieve:", "rerank:", "grade:", "generate:", "verify:"):
        assert step in trace_joined


def test_graph_clarifies_missing_profile_in_one_question():
    _, graph = _build_test_graph()
    result = run_uzhavar_query("Am I eligible for PM-KISAN?", graph=graph)
    assert result["missing_fields"] == ["owns_land"]
    assert result["answer"].endswith("?")
    assert result["answer"].count("?") == 1
    assert any(line.startswith("clarify:") for line in result["trace"])
    assert not any(line.startswith("hybrid_retrieve:") for line in result["trace"])


def test_graph_proceeds_when_profile_complete():
    _, graph = _build_test_graph()
    result = run_uzhavar_query(
        "Am I eligible for PM-KISAN?",
        profile={"owns_land": True, "is_income_tax_payer": False},
        graph=graph,
    )
    assert result["missing_fields"] == []
    assert any(line.startswith("generate:") for line in result["trace"])
    assert result["verified_ok"] is True


def test_graph_out_of_scope_retries_web_fallback_and_abstains():
    settings, graph = _build_test_graph()
    result = run_uzhavar_query(
        "How do I get a subsidy to buy a private jet for farming?",
        graph=graph,
    )
    assert result["retries"] == settings.MAX_RETRIES
    assert result["web_fallback_used"] is True
    assert result["confidence"] == "low"
    assert any(line.startswith("abstain:") for line in result["trace"])

    # Verified contact info comes strictly from verified_contacts.json
    contacts = load_verified_contacts(settings)
    assert any(num in result["answer"] for c in contacts for num in c.helpline_numbers)


def test_graph_verify_failure_regenerates_once_then_abstains():
    settings = Settings(LLM_PROVIDER="mock", QDRANT_IN_MEMORY=True)
    _, graph = _build_test_graph(llm=UngroundedLLM(settings))
    result = run_uzhavar_query(
        "What is the annual financial benefit under PM-KISAN?",
        graph=graph,
    )
    generate_steps = [line for line in result["trace"] if line.startswith("generate:")]
    verify_steps = [line for line in result["trace"] if line.startswith("verify:")]
    assert len(generate_steps) == 2  # initial + 1 regeneration
    assert len(verify_steps) == 2
    assert any(line.startswith("abstain:") for line in result["trace"])
    assert result["confidence"] == "low"


def test_trusted_fallback_urls_only_gov_or_nic():
    urls = select_trusted_fallback_urls("pm-kisan kcc pmfby tamil nadu")
    assert len(urls) > 0
    for url in urls:
        assert is_trusted_gov_domain(url)


def test_graph_tamil_query_end_to_end():
    _, graph = _build_test_graph()
    result = run_uzhavar_query("பிஎம் கிசான் திட்டத்தின் பலன்கள் என்ன?", graph=graph)
    assert result["language"] == "ta"
    assert "[pmkisan_benefits_001]" in result["answer"]
    assert "பிஎம்-கிசான்" in result["answer"]
    assert result["verified_ok"] is True
