"""
Pytest unit tests for LangGraph routing logic and loop guards.
"""

from app.config import Settings
from app.graph import route_after_grade, route_after_profile, route_after_verify


def test_route_after_profile_clarifies_when_missing():
    assert route_after_profile({"missing_fields": ["owns_land"]}) == "clarify"
    assert route_after_profile({"missing_fields": []}) == "rewrite"
    assert route_after_profile({}) == "rewrite"


def test_route_after_grade_good_with_chunks():
    cfg = Settings(MAX_RETRIES=2)
    state = {
        "grade_status": "good",
        "chunks": [{"chunk_id": "pmkisan_benefits_001"}],
        "retries": 0,
        "web_fallback_used": False,
    }
    assert route_after_grade(state, cfg) == "generate"


def test_route_after_grade_good_without_chunks_abstains():
    cfg = Settings(MAX_RETRIES=2)
    state = {
        "grade_status": "good",
        "chunks": [],
        "retries": 0,
        "web_fallback_used": False,
    }
    assert route_after_grade(state, cfg) == "abstain"


def test_route_after_grade_retry_loop_guard():
    cfg = Settings(MAX_RETRIES=2)
    # Retries 0 and 1 should rewrite
    assert route_after_grade({"grade_status": "weak", "retries": 0, "web_fallback_used": False}, cfg) == "rewrite"
    assert route_after_grade({"grade_status": "weak", "retries": 1, "web_fallback_used": False}, cfg) == "rewrite"
    # At MAX_RETRIES (2), loop guard prevents rewrite and routes to web_fallback once
    assert route_after_grade({"grade_status": "weak", "retries": 2, "web_fallback_used": False}, cfg) == "web_fallback"
    assert route_after_grade({"grade_status": "still_weak", "retries": 2, "web_fallback_used": False}, cfg) == "web_fallback"
    # Once web_fallback_used is True, loop guard routes to abstain
    assert route_after_grade({"grade_status": "weak", "retries": 2, "web_fallback_used": True}, cfg) == "abstain"
    assert route_after_grade({"grade_status": "still_weak", "retries": 2, "web_fallback_used": True}, cfg) == "abstain"


def test_route_after_grade_nothing_abstains():
    cfg = Settings(MAX_RETRIES=2)
    assert route_after_grade({"grade_status": "nothing", "retries": 0, "web_fallback_used": False}, cfg) == "abstain"


def test_route_after_verify_loop_guard():
    assert route_after_verify({"verified_ok": True, "verify_retries": 0}) == "end"
    # First failure triggers single regeneration
    assert route_after_verify({"verified_ok": False, "verify_retries": 1}) == "generate"
    # Second failure triggers abstention (never regenerates more than once)
    assert route_after_verify({"verified_ok": False, "verify_retries": 2}) == "abstain"
