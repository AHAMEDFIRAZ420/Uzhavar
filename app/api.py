"""
FastAPI application stub for Stage 6.
Endpoints:
- POST /chat
- GET/DELETE /session/{id}/profile
- GET /health
- POST /ingest
"""

from fastapi import FastAPI
from app.schema import ChatRequest, ChatResponse

app = FastAPI(title="Uzhavar API", version="0.1.0")


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "Uzhavar", "version": "0.1.0"}
