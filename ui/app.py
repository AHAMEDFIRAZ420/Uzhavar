"""
Streamlit UI for Uzhavar (KisanSaathi)
Features:
- Permanent disclaimer banner
- Chat panel with Tamil / English toggle
- Warnings strip (deadlines, staleness, central-vs-state conflicts, verify notes)
- Eligibility card (met / not_met / unknown)
- Sources panel (title, URL, updated date)
- Live decision-trace panel
- In-memory session profile viewer and clear control
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

PERMANENT_BANNER = (
    "Information may change. Verify with your local agriculture office or the official portal."
)


def build_chat_payload(session_id: str, message: str, language: str) -> Dict[str, Any]:
    """Build POST /chat payload."""
    return {
        "session_id": session_id,
        "message": message,
        "language": language,
    }


def format_confidence_badge(confidence: str) -> str:
    """Return human-readable badge text for confidence policy levels."""
    conf = (confidence or "low").lower()
    if conf == "high":
        return "🟢 HIGH CONFIDENCE"
    if conf == "medium":
        return "🟡 MEDIUM CONFIDENCE"
    return "🔴 LOW CONFIDENCE (Verify with agriculture office)"


def _call_backend_chat(
    api_url: str,
    use_api: bool,
    session_id: str,
    message: str,
    language: str,
) -> Dict[str, Any]:
    """Call FastAPI POST /chat or fall back to in-process LangGraph execution."""
    if use_api:
        try:
            resp = httpx.post(
                f"{api_url.rstrip('/')}/chat",
                json=build_chat_payload(session_id, message, language),
                timeout=30.0,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            st.warning(f"API unreachable ({exc}); running local in-process graph.")

    from app.graph import create_uzhavar_graph, run_uzhavar_query

    if "local_graph" not in st.session_state:
        st.session_state.local_graph = create_uzhavar_graph()
    if "local_profile" not in st.session_state:
        st.session_state.local_profile = {}

    out = run_uzhavar_query(
        question=message,
        profile=st.session_state.local_profile,
        session_id=session_id,
        language=language,
        graph=st.session_state.local_graph,
    )
    if isinstance(out.get("profile"), dict):
        st.session_state.local_profile = {
            k: v for k, v in out["profile"].items() if v is not None
        }
    return {
        "answer": out.get("answer", ""),
        "confidence": out.get("confidence", "low"),
        "eligibility": out.get("eligibility", []),
        "sources": out.get("sources", []),
        "warnings": out.get("warnings", []),
        "trace": out.get("trace", []),
    }


def _fetch_session_profile(api_url: str, use_api: bool, session_id: str) -> Dict[str, Any]:
    if use_api:
        try:
            resp = httpx.get(f"{api_url.rstrip('/')}/session/{session_id}/profile", timeout=5.0)
            if resp.status_code == 200:
                return resp.json().get("profile", {})
        except Exception:
            pass
    return dict(st.session_state.get("local_profile") or {})


def _clear_session_profile(api_url: str, use_api: bool, session_id: str) -> None:
    if use_api:
        try:
            httpx.delete(f"{api_url.rstrip('/')}/session/{session_id}/profile", timeout=5.0)
        except Exception:
            pass
    st.session_state.local_profile = {}


def render_app() -> None:
    st.set_page_config(
        page_title="Uzhavar (உழவர்) - Farmer Scheme Assistant",
        page_icon="🌾",
        layout="wide",
    )

    # Permanent non-dismissible disclaimer banner
    st.warning(f"⚠️ {PERMANENT_BANNER}")

    if "session_id" not in st.session_state:
        st.session_state.session_id = f"farmer_{uuid.uuid4().hex[:8]}"
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_response" not in st.session_state:
        st.session_state.last_response = None

    with st.sidebar:
        st.header("⚙️ Controls / அமைப்புகள்")
        lang_choice = st.radio(
            "Language / மொழி",
            options=["English (en)", "தமிழ் (ta)"],
            index=0,
        )
        language = "ta" if "ta" in lang_choice else "en"

        api_url = st.text_input(
            "FastAPI Backend URL",
            value=os.environ.get("UZHAVAR_API_URL", "http://localhost:8000"),
        )
        use_api = st.checkbox("Use FastAPI Backend", value=True)

        st.divider()
        st.subheader("👤 Session Profile (In-Memory Only)")
        st.caption(f"Session ID: `{st.session_state.session_id}`")
        profile_data = _fetch_session_profile(api_url, use_api, st.session_state.session_id)
        if profile_data:
            st.json(profile_data)
        else:
            st.caption("No profile attributes stored yet.")

        if st.button("🗑️ Clear Session Profile", use_container_width=True):
            _clear_session_profile(api_url, use_api, st.session_state.session_id)
            st.success("Session profile cleared from memory.")

        st.divider()
        st.subheader("💡 Sample Questions")
        samples = [
            "What is the annual financial benefit under PM-KISAN?",
            "Am I eligible for PM-KISAN?",
            "What was the deadline for Kharif 2024 PMFBY crop insurance?",
            "பிஎம் கிசான் திட்டத்தின் பலன்கள் என்ன?",
            "How do I get a subsidy to buy a private jet?",
        ]
        for idx, sample in enumerate(samples):
            if st.button(sample, key=f"sample_{idx}", use_container_width=True):
                st.session_state.pending_prompt = sample

    st.title("🌾 Uzhavar (உழவர்) — Self-Aware Farmer Scheme Assistant")

    last_resp: Optional[Dict[str, Any]] = st.session_state.last_response

    # Warnings strip
    if last_resp and last_resp.get("warnings"):
        with st.container():
            for warn in last_resp["warnings"]:
                st.error(f"🚩 {warn}")

    chat_col, side_col = st.columns([3, 2], gap="large")

    with chat_col:
        st.subheader("💬 Chat / உரையாடல்")
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("confidence"):
                    st.caption(format_confidence_badge(msg["confidence"]))

        user_prompt = st.chat_input(
            "Ask about PM-KISAN, PMFBY, KCC, Soil Health Card, or Tamil Nadu schemes..."
            if language == "en"
            else "திட்டங்கள் குறித்து தமிழில் அல்லது ஆங்கிலத்தில் கேளுங்கள்..."
        )
        if not user_prompt and st.session_state.get("pending_prompt"):
            user_prompt = st.session_state.pop("pending_prompt")

        if user_prompt:
            st.session_state.messages.append({"role": "user", "content": user_prompt})
            with st.chat_message("user"):
                st.markdown(user_prompt)

            with st.spinner("Evaluating retrieval, verification & policy checks..."):
                resp = _call_backend_chat(
                    api_url=api_url,
                    use_api=use_api,
                    session_id=st.session_state.session_id,
                    message=user_prompt,
                    language=language,
                )

            st.session_state.last_response = resp
            st.session_state.messages.append({
                "role": "assistant",
                "content": resp["answer"],
                "confidence": resp["confidence"],
            })
            st.rerun()

    with side_col:
        # Eligibility Card
        st.subheader("✅ Eligibility Checklist")
        elig_items: List[Dict[str, Any]] = (last_resp or {}).get("eligibility") or []
        if elig_items:
            for item in elig_items:
                status = item.get("status", "unknown")
                icon = "✅" if status == "met" else ("❌" if status == "not_met" else "❓")
                st.markdown(f"**{icon} {item.get('criterion')}** (`{status}`)\n\n{item.get('reason')}")
        else:
            st.caption("Ask an eligibility question or share farm details to view criterion status.")

        st.divider()

        # Sources Panel
        st.subheader("📚 Verified Sources")
        sources: List[Dict[str, Any]] = (last_resp or {}).get("sources") or []
        if sources:
            for src in sources:
                st.markdown(
                    f"- **[{src.get('title')}]({src.get('url')})**  \n"
                    f"  Updated: `{src.get('updated')}`"
                )
        else:
            st.caption("No source chunks cited for the current turn.")

        st.divider()

        # Live Decision-Trace Panel
        st.subheader("🔍 Live Decision Trace")
        trace: List[str] = (last_resp or {}).get("trace") or []
        if trace:
            for step_idx, line in enumerate(trace, start=1):
                st.code(f"{step_idx}. {line}", language="text")
        else:
            st.caption("Decision trace will appear here after your first question.")


if __name__ == "__main__":
    render_app()
