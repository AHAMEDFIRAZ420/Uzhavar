"""
Pytest suite for Stage 6: FastAPI endpoints and Streamlit UI helpers.
Tests FastAPI route registration, Pydantic request/response contracts,
endpoint handlers, session profile privacy/cleanup, admin ingest guards,
and Streamlit UI helper logic.
"""

import pytest
from fastapi import HTTPException

from app.api import (
    admin_ingest,
    app,
    chat,
    delete_session_profile,
    get_runtime,
    get_session_profile,
    health_check,
    reset_runtime,
)
from app.config import Settings
from app.schema import ChatRequest, IngestRequest
from ui.app import PERMANENT_BANNER, build_chat_payload, format_confidence_badge


@pytest.fixture(scope="module")
def api_runtime():
    settings = Settings(LLM_PROVIDER="mock", QDRANT_IN_MEMORY=True)
    return reset_runtime(settings=settings)


@pytest.fixture(autouse=True)
def clean_session_state(api_runtime):
    api_runtime.sessions.clear()
    if api_runtime.settings is not None:
        api_runtime.settings.ADMIN_API_TOKEN = None


def test_fastapi_routes_registered():
    route_methods: dict[str, set[str]] = {}
    for route in app.routes:
        route_methods.setdefault(route.path, set()).update(getattr(route, "methods", set()) or set())
    assert "GET" in route_methods["/health"]
    assert "POST" in route_methods["/chat"]
    assert "GET" in route_methods["/session/{session_id}/profile"]
    assert "DELETE" in route_methods["/session/{session_id}/profile"]
    assert "POST" in route_methods["/ingest"]


def test_health_endpoint():
    body = health_check()
    assert body["status"] == "ok"
    assert body["service"] == "Uzhavar"
    assert body["chunks_indexed"] == 10


def test_chat_endpoint_happy_path_and_sources():
    resp = chat(
        ChatRequest(
            session_id="s_happy",
            message="What is the annual financial benefit under PM-KISAN?",
        )
    )
    data = resp.model_dump()
    assert data["confidence"] == "high"
    assert "[pmkisan_benefits_001]" in data["answer"]
    assert len(data["sources"]) >= 1
    assert {"title", "url", "updated"}.issubset(data["sources"][0].keys())
    assert len(data["trace"]) >= 5


def test_chat_rejects_empty_message():
    with pytest.raises(HTTPException) as exc:
        chat(ChatRequest(session_id="s_empty", message="   "))
    assert exc.value.status_code == 400


def test_chat_multi_turn_session_profile_and_delete():
    # Turn 1: Missing profile -> clarifies owns_land
    r1 = chat(ChatRequest(session_id="s_multi", message="Am I eligible for PM-KISAN?"))
    assert r1.answer.endswith("?")

    # Turn 2: Farmer supplies details in session -> profile updated in memory
    r2 = chat(
        ChatRequest(
            session_id="s_multi",
            message="I own 2 acres of land in Tamil Nadu and do not pay income tax. Am I eligible for PM-KISAN?",
        )
    )
    assert len(r2.eligibility) >= 3
    assert any(item.status.value == "met" for item in r2.eligibility)

    # GET /session/{id}/profile returns in-memory profile
    prof = get_session_profile("s_multi").profile
    assert prof["state"] == "Tamil Nadu"
    assert prof["owns_land"] is True
    assert prof["is_income_tax_payer"] is False

    # DELETE /session/{id}/profile clears it
    del_resp = delete_session_profile("s_multi")
    assert del_resp["status"] == "deleted"
    assert get_session_profile("s_multi").profile == {}


def test_chat_tamil_toggle_and_abstention():
    ta_resp = chat(
        ChatRequest(
            session_id="s_ta",
            message="How much benefit does PM-KISAN give?",
            language="ta",
        )
    )
    assert "பிஎம்-கிசான்" in ta_resp.answer

    abstain_resp = chat(
        ChatRequest(
            session_id="s_abs",
            message="How do I get a subsidy to buy a private jet for farming?",
        )
    )
    assert abstain_resp.confidence.value == "low"
    assert len(abstain_resp.warnings) >= 1


def test_admin_ingest_endpoint_and_domain_guard():
    rt = get_runtime()
    assert rt.settings is not None
    rt.settings.ADMIN_API_TOKEN = "secret-admin-token"

    # Unauthorized without token
    with pytest.raises(HTTPException) as exc_unauth:
        admin_ingest(IngestRequest(), x_admin_token=None)
    assert exc_unauth.value.status_code == 403

    # Rejects untrusted domain
    with pytest.raises(HTTPException) as exc_bad:
        admin_ingest(
            IngestRequest(urls=["https://untrusted-blog.com/scheme.html"]),
            x_admin_token="secret-admin-token",
        )
    assert exc_bad.value.status_code == 400

    # Authorized reload of sample chunks
    ok_resp = admin_ingest(IngestRequest(), x_admin_token="secret-admin-token")
    assert ok_resp.status == "ok"
    assert ok_resp.chunks_indexed == 10


def test_ui_helpers_and_permanent_banner():
    assert PERMANENT_BANNER == (
        "Information may change. Verify with your local agriculture office or the official portal."
    )
    payload = build_chat_payload("sess1", "Hello", "ta")
    assert payload == {"session_id": "sess1", "message": "Hello", "language": "ta"}
    assert "HIGH" in format_confidence_badge("high")
    assert "MEDIUM" in format_confidence_badge("medium")
    assert "LOW" in format_confidence_badge("low")
