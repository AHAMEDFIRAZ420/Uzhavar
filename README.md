# 🌾 Uzhavar (உழவர் / KisanSaathi)

**Self-Aware RAG Assistant for Indian Farmer Schemes**

> **Disclaimer**: This is a demo and portfolio project, not an official government service.
> *Information may change. Always verify with your local agriculture office or the official portal.*

---

## 📌 Project Overview
Uzhavar is a self-aware Question-Answering RAG system designed to assist Indian farmers with central and state agricultural schemes (PM-KISAN, PMFBY, Kisan Credit Card, Soil Health Card, and Tamil Nadu State Agriculture Schemes) in both **English and Tamil**.

It implements:
- **Self-Grading Retrieval**: Assesses retrieved evidence quality before answering.
- **Adaptive Fallbacks & Loops**: Retries reformulated queries, falls back strictly to `.gov.in` / `.nic.in` sources, or abstains with verified local contact information.
- **Factual Verification**: Sentence-by-sentence verification against retrieved sources to eliminate hallucinations.
- **Untrusted Context Guardrails**: Treats retrieved text as untrusted data to protect against prompt injection inside documents.
- **Privacy First**: Farmer session profiles are stored in-memory only and never logged or persisted.

---

## 🏗️ Repository Layout
```
Uzhavar/
├── app/
│   ├── api.py                   # FastAPI service endpoints
│   ├── config.py                # Pydantic Settings & environment loader
│   ├── graph.py                 # LangGraph state machine workflow
│   ├── llm.py                   # Pluggable LLM interface (Mock, Gemini, OpenAI, Ollama)
│   ├── retrieval.py             # Hybrid BM25 + Qdrant dense retrieval & cross-encoder reranker
│   ├── schema.py                # Strict Pydantic models for chunks, profiles, and API
│   ├── nodes/                   # LangGraph individual nodes (extract, clarify, rewrite, grade, etc.)
│   └── prompts/                 # Standalone prompt templates (no inline strings)
│       ├── answer_generation.txt
│       ├── query_rewrite.txt
│       ├── grade_retrieval.txt
│       ├── profile_extraction.txt
│       └── verification.txt
├── data/
│   ├── raw/                     # Original documents & guidelines
│   ├── processed/
│   │   └── sample_chunks.jsonl  # 10 hand-written chunks strictly following section rules
│   └── verified_contacts.json   # Verified helpline numbers and offices (no hardcoding)
├── ingest/
│   ├── fetch.py                 # Crawler respecting robots.txt (.gov.in/.nic.in)
│   ├── parse.py                 # HTML/PDF structured parser
│   ├── chunk.py                 # Section-based chunker (never fixed tokens)
│   └── index.py                 # Indexing pipeline into Qdrant & BM25
├── ui/
│   └── app.py                   # Streamlit UI with live decision-trace panel
├── eval/
│   ├── questions.jsonl          # 100 test questions across 5 difficulty buckets
│   ├── run_eval.py              # Ragas & custom evaluation script
│   └── results/                 # Evaluation reports & metrics
├── tests/
│   ├── test_config.py           # Configuration tests
│   ├── test_schema.py           # Chunk schema and prefix validation tests
│   ├── test_sample_data.py      # Validation of the 10 sample chunks
│   ├── test_contacts.py         # Verified contacts verification tests
│   ├── test_llm.py              # LLM interface & prompt rendering tests
│   └── test_end_to_end_mock.py  # End-to-end integration test
├── docker-compose.yml           # Qdrant vector database container setup
├── requirements.txt             # Pinned project dependencies
├── .env.example                 # Template for environment configuration
└── README.md
```

---

## 🚀 Quickstart: Running Stage 1

### 1. Prerequisites
- Python 3.11+
- Docker & Docker Compose (optional for Qdrant service)

### 2. Environment Setup
```powershell
# Copy environment file
cp .env.example .env

# Run unit tests directly (runs without any external services or API keys)
python -m unittest discover tests
```

### 3. Vector Database (Qdrant via Docker)
```powershell
docker compose up -d
# Check Qdrant web dashboard at http://localhost:6333/dashboard
```
