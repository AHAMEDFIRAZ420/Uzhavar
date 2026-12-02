# 🌾 Uzhavar (உழவர் / KisanSaathi)

**A Self-Aware RAG Assistant for Indian Farmer Schemes (English & Tamil)**

> **Disclaimer (Not Official Advice):**  
> Uzhavar is a **demo and portfolio project**, not an official government service. Scheme rules, subsidies, and deadlines change frequently. **Information may change. Verify with your local agriculture office or the official portal** (`pmkisan.gov.in`, `pmfby.gov.in`, `agricoop.nic.in`, `soilhealth.dac.gov.in`, `tn.gov.in/agriculture`).

---

## Overview

Uzhavar answers farmer questions about Central schemes (**PM-KISAN**, **PMFBY**, **Kisan Credit Card**, **Soil Health Card**) and Tamil Nadu state schemes (**KAVIADP**, **Kuruvai Cultivation Package Scheme**) in **English and Tamil**.

Instead of a single-pass retrieve-and-generate pipeline, Uzhavar runs a self-aware **LangGraph** state machine that:
- **Clarifies missing profile context** with a single targeted question before retrieval.
- **Retrieves & reranks** using **Qdrant** dense search (`BAAI/bge-m3`), **BM25** (`rank-bm25`), **Reciprocal Rank Fusion (RRF)**, and a **Cross-Encoder reranker** (`bge-reranker`).
- **Grades its own retrieval**, retrying query rewrites (max 2) and falling back **once** to trusted `.gov.in` / `.nic.in` portals when evidence is weak.
- **Verifies every sentence** against retrieved chunks (`[chunk_id]` citations), regenerating once on grounding failure and **abstaining with verified local office/helpline contacts** (`data/verified_contacts.json`) when evidence remains insufficient.
- **Runs policy checks**: per-criterion eligibility (`met` / `not_met` / `unknown`), deadline expiry warnings (`valid_to` vs today), stale-source warnings (`STALE_SOURCE_THRESHOLD_DAYS`), central-vs-state rule comparison, and confidence grading (`high` / `medium` / `low`).
- **Protects privacy & prompt integrity**: session profiles live strictly in memory (never logged or persisted), and retrieved chunks are treated as untrusted data.

---

## Architecture Diagram

```mermaid
flowchart TD
    U([Farmer Query: EN / TA]) --> EP[extract_profile<br/>In-memory session profile]
    EP --> RP{Required fields<br/>missing?}
    RP -- Yes --> CL[clarify<br/>Ask ONE question] --> END1([End Turn])
    RP -- No --> RW[rewrite<br/>Query reformulation]

    RW --> HR[hybrid_retrieve<br/>Qdrant Dense + BM25 + RRF]
    HR --> RR[rerank<br/>Cross-Encoder Top-K]
    RR --> GR[grade<br/>Self-grade relevance & score]

    GR --> RT{Router &<br/>Loop Guards}
    RT -- good --> GEN[generate<br/>Cited answer + Policy checks]
    RT -- "weak (retries < 2)" --> RW
    RT -- "still weak (once)" --> WF[web_fallback<br/>.gov.in / .nic.in only]
    WF --> GR
    RT -- nothing --> ABS[abstain<br/>Verified contacts from JSON]

    GEN --> VER[verify<br/>Sentence-by-sentence grounding]
    VER --> VRT{All sentences<br/>supported?}
    VRT -- Yes --> END2([Return Answer + Trace])
    VRT -- "No (retries == 0)" --> GEN
    VRT -- "No (still failing)" --> ABS
    ABS --> END3([Abstain Safely])
```

---

## Repository Layout

```text
Uzhavar/
├── app/
│   ├── api.py                        # FastAPI service (/chat, /session/{id}/profile, /health, /ingest)
│   ├── config.py                     # Typed Pydantic Settings & .env loader
│   ├── graph.py                      # LangGraph state machine & loop guards
│   ├── llm.py                        # Swappable LLM client (mock, gemini, openai, ollama)
│   ├── retrieval.py                  # DenseEmbedder, BM25, RRF, CrossEncoderReranker, BaselineRAG
│   ├── schema.py                     # ChunkSchema, FarmerProfile, GraphState & API schemas
│   ├── nodes/
│   │   ├── contacts.py               # Verified contact loader (no hardcoded helplines)
│   │   ├── generate_abstain.py       # Generation, sentence verification, abstention
│   │   ├── policy_checks.py          # Eligibility, deadlines, staleness, conflicts, confidence
│   │   ├── profile.py                # In-memory profile extraction & single-question clarify
│   │   └── retrieve_grade.py         # Rewrite, hybrid retrieve, rerank, grade, .gov.in fallback
│   └── prompts/                      # Standalone prompt templates (no inline strings)
│       ├── abstain_response.txt
│       ├── answer_generation.txt
│       ├── clarify_question.txt
│       ├── grade_retrieval.txt
│       ├── profile_extraction.txt
│       ├── query_rewrite.txt
│       └── verification.txt
├── data/
│   ├── raw/                          # Sample raw HTML guidelines
│   ├── processed/
│   │   └── sample_chunks.jsonl       # 10 section-chunked sample records
│   └── verified_contacts.json        # Official helplines, offices, and portals
├── ingest/
│   ├── fetch.py                      # .gov.in / .nic.in fetcher respecting robots.txt
│   ├── parse.py                      # HTML & PDF structural section parser
│   ├── chunk.py                      # Section-only chunker (never splits rules)
│   ├── index.py                      # Qdrant payload indexing & BM25 index builder
│   └── run_ingest.py                 # End-to-end ingestion runner
├── ui/
│   └── app.py                        # Streamlit UI (EN/TA toggle, cards, warnings, live trace)
├── eval/
│   ├── baseline_metrics.py           # Stage 3 baseline retrieval & citation metrics
│   ├── generate_questions.py         # 100-question 5-bucket generator
│   ├── questions.jsonl               # 100 evaluation questions (EN & TA)
│   ├── run_eval.py                   # 5-system ablation runner (+ Ragas hook)
│   └── results/
│       ├── ablation_results.json     # Machine-readable evaluation metrics
│       └── ablation_results.md       # Markdown comparison table
├── tests/                            # 72 pytest unit & integration tests
├── docker-compose.yml                # Qdrant Docker service
├── requirements.txt                  # Python dependencies
├── .env.example                      # Environment variable template
└── README.md
```

---

## Setup & Running Locally

### 1. Prerequisites
- Python 3.11+ (tested on Python 3.13)
- Docker & Docker Compose (optional; falls back to embedded in-memory Qdrant when unavailable)

### 2. Install Dependencies & Configure Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` to choose your LLM provider (`mock`, `gemini`, `openai`, or `ollama`):
```env
LLM_PROVIDER=mock
LLM_MODEL=gemini-1.5-flash
LLM_API_KEY=
QDRANT_IN_MEMORY=true
```

### 3. Start Qdrant (Optional Docker Vector Store)
```powershell
docker compose up -d
# Dashboard: http://localhost:6333/dashboard
```

### 4. Run Ingestion & Indexing
```powershell
python ingest/run_ingest.py
```

### 5. Run the Self-Aware Graph CLI Demo
```powershell
python -m app.graph
```

### 6. Start the FastAPI Backend & Streamlit UI
In terminal 1:
```powershell
uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload
```
In terminal 2:
```powershell
streamlit run ui/app.py
```

### 7. Run Tests & Evaluation
```powershell
# Run all 72 pytest unit & integration tests
python -m pytest -v

# Run Stage 3 baseline retrieval report
python eval/baseline_metrics.py

# Run Stage 7 100-question 5-system ablation suite
python eval/run_eval.py
```

---

## Evaluation Results (100 Questions / 5 Buckets)

Benchmark composition ([eval/questions.jsonl](file:///c:/Users/Ahame/Uzhavar/eval/questions.jsonl)):
- **Answerable (40)** — expected behavior: `answer`
- **Unanswerable (20)** — expected behavior: `abstain`
- **Missing Profile (15)** — expected behavior: `clarify`
- **Time-Sensitive (15)** — expected behavior: `answer` + `Deadline passed` warning
- **Conflicting or Stale (10)** — expected behavior: `answer` + `Central vs State` rule comparison warning

Observed ablation results from [eval/results/ablation_results.json](file:///c:/Users/Ahame/Uzhavar/eval/results/ablation_results.json) (executed with `LLM_PROVIDER=mock`, in-memory Qdrant fallback, and offline deterministic embedding/reranker fallbacks; `ragas_active: false`):

| System | Faithfulness | Citation Acc | Recall@4 | Abstention Prec | False Refusal | Clarify Acc | Warning Rate | Avg ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 77.0% | 98.5% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 3.55 | 4.64 |
| `hybrid_rerank` | 79.0% | 100.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 4.95 | 6.28 |
| `grading_loop` | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 100.0% | 100.0% | 15.06 | 35.60 |
| `groundedness_check` | 80.6% | 100.0% | 100.0% | 50.0% | 0.0% | 0.0% | 100.0% | 7.71 | 9.77 |
| `full_system` | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0.0%** | **100.0%** | **100.0%** | 25.21 | 55.42 |

> *Note:* To score live LLM responses with Ragas, install `ragas` and configure `LLM_PROVIDER` (`gemini`, `openai`, or `ollama`) with a valid `LLM_API_KEY`.

---

## Disclaimer

This application is an educational and portfolio demonstration project. It **does not constitute official legal, financial, or government advice**. Always confirm eligibility criteria, benefit amounts, required documents, and seasonal cut-off dates with your local Assistant Director of Agriculture (ADA) office or the official government portal.
