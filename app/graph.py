"""
Uzhavar (KisanSaathi) - LangGraph Self-Aware RAG State Machine
Flow:
extract_profile -> clarify (if missing required fields, END)
                -> rewrite -> hybrid_retrieve -> rerank -> grade -> router:
                     good       -> generate -> verify -> (END | generate once | abstain)
                     weak       -> rewrite (max 2 retries)
                     still_weak -> web_fallback (.gov.in / .nic.in, once) -> grade
                     nothing    -> abstain (verified contacts)
"""

from __future__ import annotations

from functools import partial
from typing import Any, Dict, Optional

from langgraph.graph import END, StateGraph

from app.config import Settings, get_settings
from app.llm import LLMClient, get_llm_client
from app.nodes.generate_abstain import abstain_node, generate_node, verify_node
from app.nodes.profile import clarify_node, extract_profile_node
from app.nodes.retrieve_grade import (
    grade_node,
    hybrid_retrieve_node,
    rerank_node,
    rewrite_node,
    web_fallback_node,
)
from app.retrieval import HybridRetriever
from app.schema import GraphState


def route_after_profile(state: GraphState) -> str:
    """Route to clarify if required fields are missing; otherwise proceed to rewrite."""
    missing = state.get("missing_fields") or []
    return "clarify" if len(missing) > 0 else "rewrite"


def route_after_grade(state: GraphState, settings: Optional[Settings] = None) -> str:
    """
    Self-aware router with strict loop guards:
    - good -> generate
    - weak & retries < MAX_RETRIES -> rewrite
    - still_weak (or retries exhausted) & not web_fallback_used -> web_fallback
    - otherwise -> abstain
    """
    cfg = settings or get_settings()
    status = state.get("grade_status", "nothing")
    retries = state.get("retries", 0)
    web_used = state.get("web_fallback_used", False)
    chunks = state.get("chunks") or []

    if status == "good" and chunks:
        return "generate"
    if status == "weak" and retries < cfg.MAX_RETRIES:
        return "rewrite"
    if status in ("weak", "still_weak") and not web_used:
        return "web_fallback"
    return "abstain"


def route_after_verify(state: GraphState) -> str:
    """
    Verify loop guard:
    - verified_ok -> END
    - verify_retries <= 1 (first failure) -> regenerate once
    - otherwise -> abstain
    """
    if state.get("verified_ok"):
        return "end"
    verify_retries = state.get("verify_retries", 0)
    if verify_retries <= 1:
        return "generate"
    return "abstain"


def create_uzhavar_graph(
    settings: Optional[Settings] = None,
    llm: Optional[LLMClient] = None,
    retriever: Optional[HybridRetriever] = None,
):
    """Build and compile the LangGraph self-aware RAG state machine."""
    cfg = settings or get_settings()
    llm_client = llm or get_llm_client(cfg)
    hybrid_retriever = retriever or HybridRetriever(cfg)

    builder = StateGraph(GraphState)

    # Register nodes
    builder.add_node("extract_profile", partial(extract_profile_node, llm=llm_client))
    builder.add_node("clarify", partial(clarify_node, llm=llm_client))
    builder.add_node("rewrite", partial(rewrite_node, llm=llm_client))
    builder.add_node(
        "hybrid_retrieve",
        partial(hybrid_retrieve_node, retriever=hybrid_retriever, settings=cfg),
    )
    builder.add_node(
        "rerank",
        partial(rerank_node, retriever=hybrid_retriever, settings=cfg),
    )
    builder.add_node("grade", partial(grade_node, llm=llm_client, settings=cfg))
    builder.add_node("web_fallback", partial(web_fallback_node, settings=cfg))
    builder.add_node("generate", partial(generate_node, llm=llm_client, settings=cfg))
    builder.add_node("verify", partial(verify_node, llm=llm_client, settings=cfg))
    builder.add_node("abstain", partial(abstain_node, settings=cfg))

    # Entry & edges
    builder.set_entry_point("extract_profile")

    builder.add_conditional_edges(
        "extract_profile",
        route_after_profile,
        {
            "clarify": "clarify",
            "rewrite": "rewrite",
        },
    )
    builder.add_edge("clarify", END)

    builder.add_edge("rewrite", "hybrid_retrieve")
    builder.add_edge("hybrid_retrieve", "rerank")
    builder.add_edge("rerank", "grade")

    builder.add_conditional_edges(
        "grade",
        partial(route_after_grade, settings=cfg),
        {
            "generate": "generate",
            "rewrite": "rewrite",
            "web_fallback": "web_fallback",
            "abstain": "abstain",
        },
    )

    builder.add_edge("web_fallback", "grade")
    builder.add_edge("generate", "verify")

    builder.add_conditional_edges(
        "verify",
        route_after_verify,
        {
            "end": END,
            "generate": "generate",
            "abstain": "abstain",
        },
    )
    builder.add_edge("abstain", END)

    return builder.compile()


def run_uzhavar_query(
    question: str,
    profile: Optional[Dict[str, Any]] = None,
    session_id: str = "default",
    language: Optional[str] = None,
    graph: Any = None,
) -> GraphState:
    """Convenience helper to invoke the compiled Uzhavar graph for one turn."""
    compiled = graph or create_uzhavar_graph()
    initial_state: GraphState = {
        "question": question,
        "session_id": session_id,
        "profile": dict(profile or {}),
        "retries": 0,
        "web_fallback_used": False,
        "verify_retries": 0,
        "warnings": [],
        "trace": [],
    }
    if language in ("en", "ta"):
        initial_state["language"] = language
    return compiled.invoke(initial_state)


if __name__ == "__main__":
    demo_graph = create_uzhavar_graph()
    demos = [
        ("Answerable", "What is the annual financial benefit under PM-KISAN?", None),
        ("Missing Profile", "Am I eligible for PM-KISAN?", None),
        ("Unanswerable", "How do I get a subsidy to buy a private jet for farming?", None),
        ("Tamil Query", "பிஎம் கிசான் திட்டத்தின் பலன்கள் என்ன?", None),
    ]
    for label, q, prof in demos:
        print(f"\n=== [{label}] {q} ===")
        out = run_uzhavar_query(q, profile=prof, graph=demo_graph)
        print(f"Confidence: {out.get('confidence')}")
        print(f"Answer:     {out.get('answer')}")
        print("Trace:")
        for line in out.get("trace", []):
            print(f"  -> {line}")

