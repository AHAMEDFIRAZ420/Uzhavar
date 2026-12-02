"""
Pytest suite for Stage 5 behaviors:
- Sentence-by-sentence verification & dropping unsupported claims
- Eligibility checklist (met / not_met / unknown)
- Deadline checks (today vs valid_to)
- Stale-source warnings (configurable threshold)
- Central vs State conflict detection showing both rules
- Confidence policy (high / medium / low + verify-with-office note)
- Tamil query handling across schemes
- Untrusted retrieved context guardrails
"""

from datetime import date

from app.config import Settings
from app.graph import create_uzhavar_graph, run_uzhavar_query
from app.llm import get_llm_client
from app.nodes.generate_abstain import verify_sentences_against_chunks
from app.nodes.policy_checks import (
    check_deadlines,
    check_staleness,
    compute_confidence,
    detect_central_state_conflicts,
    evaluate_eligibility_checklist,
)
from app.retrieval import HybridRetriever
from app.schema import ConfidenceLevel, EligibilityStatus
from ingest.index import load_chunks_from_jsonl


def test_verify_drops_unsupported_sentences():
    settings = Settings(LLM_PROVIDER="mock", QDRANT_IN_MEMORY=True)
    llm = get_llm_client(settings)
    chunks = [c.model_dump() for c in load_chunks_from_jsonl(settings.SAMPLE_CHUNKS_PATH)[:4]]

    mixed_answer = (
        "Eligible farmer families receive a financial benefit of Rs. 6,000 per annum per family [pmkisan_benefits_001]. "
        "Farmers also receive a free tractor worth Rs. 5,00,000 [pmkisan_benefits_001]. "
        "Applications require no documents at all."
    )
    res = verify_sentences_against_chunks(mixed_answer, chunks, llm)
    assert res.all_supported is False
    assert len(res.supported_sentences) == 1
    assert "[pmkisan_benefits_001]" in res.verified_answer
    assert "tractor" not in res.verified_answer
    assert len(res.unsupported_sentences) == 2


def test_eligibility_checklist_met_not_met_unknown():
    chunks = [{"scheme_name": "PM-KISAN", "section": "eligibility", "chunk_id": "pmkisan_eligibility_001"}]
    profile = {"owns_land": True, "is_income_tax_payer": True}
    items = evaluate_eligibility_checklist("Am I eligible for PM-KISAN?", chunks, profile)
    by_name = {i.criterion: i.status for i in items}
    assert by_name["Cultivable landholding (PM-KISAN)"] == EligibilityStatus.MET
    assert by_name["Non-income tax payer (PM-KISAN exclusion)"] == EligibilityStatus.NOT_MET
    assert by_name["Aadhaar & e-KYC readiness"] == EligibilityStatus.UNKNOWN


def test_eligibility_checklist_kuruvai_delta_district():
    chunks = [{"scheme_name": "Kuruvai Cultivation Package Scheme", "section": "benefits", "chunk_id": "tn_kuruvai_benefits_001"}]
    met_items = evaluate_eligibility_checklist("Kuruvai benefits", chunks, {"state": "Tamil Nadu", "district": "Thanjavur"})
    assert all(i.status == EligibilityStatus.MET for i in met_items)

    not_met_items = evaluate_eligibility_checklist("Kuruvai benefits", chunks, {"state": "Tamil Nadu", "district": "Chennai"})
    district_item = [i for i in not_met_items if "Delta" in i.criterion][0]
    assert district_item.status == EligibilityStatus.NOT_MET


def test_deadline_check_warns_when_passed():
    chunks = [
        {"chunk_id": "pmfby_deadlines_001", "scheme_name": "PMFBY", "section": "deadlines", "valid_to": "2024-07-31"}
    ]
    warnings_after = check_deadlines(chunks, today=date(2026, 12, 1))
    assert len(warnings_after) == 1
    assert "2024-07-31" in warnings_after[0]

    warnings_before = check_deadlines(chunks, today=date(2024, 5, 1))
    assert warnings_before == []


def test_staleness_warning_and_threshold():
    stale_chunks = [
        {"chunk_id": "old_001", "scheme_name": "PM-KISAN", "fetched_on": "2023-01-01"}
    ]
    is_stale, warnings = check_staleness(stale_chunks, threshold_days=730, today=date(2026, 12, 1))
    assert is_stale is True
    assert len(warnings) == 1
    assert "Stale source" in warnings[0]

    fresh_chunks = [
        {"chunk_id": "new_001", "scheme_name": "PM-KISAN", "fetched_on": "2026-11-20"}
    ]
    is_fresh_stale, fresh_warnings = check_staleness(fresh_chunks, threshold_days=730, today=date(2026, 12, 1))
    assert is_fresh_stale is False
    assert fresh_warnings == []


def test_central_vs_state_conflict_detection_shows_both_rules():
    chunks = [
        {
            "chunk_id": "pmkisan_eligibility_001",
            "scheme_name": "PM-KISAN",
            "scheme_level": "central",
            "state": "all",
            "section": "eligibility",
            "text": "[PM-KISAN - ELIGIBILITY]\nAll landholding farmer families are eligible.",
        },
        {
            "chunk_id": "tn_kaviadp_eligibility_001",
            "scheme_name": "Kalaignarin All Village Integrated Agriculture Development Programme",
            "scheme_level": "state",
            "state": "Tamil Nadu",
            "section": "eligibility",
            "text": "[KALAIGNARIN - ELIGIBILITY]\nPriority to small and marginal farmers in selected village panchayats.",
        },
    ]
    warnings, comparisons = detect_central_state_conflicts(chunks)
    assert len(warnings) == 1
    assert len(comparisons) == 1
    assert "PM-KISAN" in comparisons[0]["central_rule"]
    assert "Kalaignarin" in comparisons[0]["state_rule"]


def test_confidence_policy_levels():
    two_chunks = [{"chunk_id": "c1"}, {"chunk_id": "c2"}]
    one_chunk = [{"chunk_id": "c1"}]
    assert compute_confidence(two_chunks, True, False, False, []) == ConfidenceLevel.HIGH
    assert compute_confidence(one_chunk, True, False, False, []) == ConfidenceLevel.MEDIUM
    assert compute_confidence(two_chunks, True, True, False, []) == ConfidenceLevel.MEDIUM
    assert compute_confidence(two_chunks, True, False, True, []) == ConfidenceLevel.LOW


def test_end_to_end_deadline_warning_and_eligibility_in_graph():
    settings = Settings(LLM_PROVIDER="mock", QDRANT_IN_MEMORY=True)
    chunks = load_chunks_from_jsonl(settings.SAMPLE_CHUNKS_PATH)
    retriever = HybridRetriever(settings=settings, chunks=chunks)
    graph = create_uzhavar_graph(settings=settings, llm=get_llm_client(settings), retriever=retriever)

    # Expired PMFBY deadline should trigger warning
    pmfby_out = run_uzhavar_query("What was the deadline for Kharif 2024 PMFBY crop insurance?", graph=graph)
    assert any("Deadline passed" in w for w in pmfby_out["warnings"])

    # Tamil query for Kisan Credit Card
    ta_kcc = run_uzhavar_query("கிசான் கடன் அட்டை வட்டி மானியம் எவ்வளவு?", graph=graph)
    assert ta_kcc["language"] == "ta"
    assert "[kcc_benefits_001]" in ta_kcc["answer"]

    # Personal eligibility query with partial profile -> medium confidence & checklist
    elig_out = run_uzhavar_query(
        "Am I eligible for PM-KISAN?",
        profile={"owns_land": True, "is_income_tax_payer": False},
        graph=graph,
    )
    assert elig_out["confidence"] == "medium"
    assert len(elig_out["eligibility"]) >= 3
    statuses = {item["status"] for item in elig_out["eligibility"]}
    assert "met" in statuses and "unknown" in statuses
