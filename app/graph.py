"""
LangGraph state machine orchestration stub for Stage 4.
Flow:
extract_profile -> clarify -> rewrite -> hybrid_retrieve -> rerank -> grade
-> router -> generate -> verify -> finalize
"""

from typing import Dict, Any
from app.schema import GraphState


def create_uzhavar_graph():
    """Build and compile LangGraph state graph."""
    return None
