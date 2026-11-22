"""
Streamlit UI for Uzhavar (KisanSaathi)
Features:
- Chat panel with Tamil/English toggle
- Sources panel
- Eligibility card
- Warnings strip
- Live decision-trace panel
- Permanent disclaimer banner
"""

import streamlit as st

st.set_page_config(page_title="Uzhavar - Farmer Assistant", page_icon="🌾", layout="wide")

st.info("⚠️ Information may change. Verify with your local agriculture office or the official portal.")

st.title("🌾 Uzhavar (உழவர்) - Farmer Scheme Assistant")
st.write("Scaffolded UI - Full integration coming in Stage 6.")
