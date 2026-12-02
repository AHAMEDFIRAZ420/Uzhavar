"""
Generates the 100-question evaluation benchmark template in eval/questions.jsonl
across five required buckets:
1. answerable: 40 (expected_behavior: answer)
2. unanswerable: 20 (expected_behavior: abstain)
3. missing_profile: 15 (expected_behavior: clarify)
4. time_sensitive: 15 (expected_behavior: answer, expects deadline warning)
5. conflicting_or_stale: 10 (expected_behavior: answer, expects conflict/stale warning)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def build_100_questions() -> List[Dict[str, Any]]:
    questions: List[Dict[str, Any]] = []
    qid = 1

    def add(
        bucket: str,
        language: str,
        question: str,
        expected_behavior: str,
        expected_scheme: str | None = None,
        expected_chunk_id: str | None = None,
        profile: Dict[str, Any] | None = None,
        expected_warning: str | None = None,
    ) -> None:
        nonlocal qid
        questions.append({
            "id": qid,
            "bucket": bucket,
            "language": language,
            "question": question,
            "expected_behavior": expected_behavior,
            "expected_scheme": expected_scheme,
            "expected_chunk_id": expected_chunk_id,
            "profile": profile or {},
            "expected_warning": expected_warning,
        })
        qid += 1

    # ------------------------------------------------------------------
    # 1. ANSWERABLE (40 questions: 32 EN + 8 TA)
    # ------------------------------------------------------------------
    answerable_items = [
        ("en", "What is the annual financial benefit under PM-KISAN?", "PM-KISAN", "pmkisan_benefits_001"),
        ("en", "How many installments are paid each year in PM-KISAN and how much is each?", "PM-KISAN", "pmkisan_benefits_001"),
        ("en", "Who is eligible for PM-KISAN benefits?", "PM-KISAN", "pmkisan_eligibility_001"),
        ("en", "How is a farmer family defined under PM-KISAN eligibility rules?", "PM-KISAN", "pmkisan_eligibility_001"),
        ("en", "Are income tax payers excluded from PM-KISAN?", "PM-KISAN", "pmkisan_exclusions_001"),
        ("en", "Are serving or retired government officers excluded from PM-KISAN?", "PM-KISAN", "pmkisan_exclusions_001"),
        ("en", "What documents are required to apply for PM-KISAN?", "PM-KISAN", "pmkisan_documents_001"),
        ("en", "Is Aadhaar mandatory for PM-KISAN Direct Benefit Transfer?", "PM-KISAN", "pmkisan_documents_001"),
        ("en", "What risks are excluded from PMFBY crop insurance?", "PMFBY", "pmfby_exclusions_001"),
        ("en", "Does PMFBY cover losses from theft or grazing by stray cattle?", "PMFBY", "pmfby_exclusions_001"),
        ("en", "What are the interest rate and subvention benefits under Kisan Credit Card?", "Kisan Credit Card", "kcc_benefits_001"),
        ("en", "What is the collateral-free loan limit under Kisan Credit Card?", "Kisan Credit Card", "kcc_benefits_001"),
        ("en", "How often are Soil Health Cards issued and how many parameters are tested?", "Soil Health Card", "shc_benefits_001"),
        ("en", "Which primary and secondary nutrients are tested in Soil Health Card?", "Soil Health Card", "shc_benefits_001"),
        ("en", "Who is eligible for Tamil Nadu Kalaignarin All Village Integrated Agriculture Development Programme?", "Kalaignarin All Village Integrated Agriculture Development Programme", "tn_kaviadp_eligibility_001"),
        ("en", "Which farmer groups get priority in Tamil Nadu KAVIADP?", "Kalaignarin All Village Integrated Agriculture Development Programme", "tn_kaviadp_eligibility_001"),
        ("en", "What subsidies are offered under Tamil Nadu Kuruvai Cultivation Package Scheme?", "Kuruvai Cultivation Package Scheme", "tn_kuruvai_benefits_001"),
        ("en", "Which delta districts receive benefits under the Kuruvai Cultivation Package Scheme?", "Kuruvai Cultivation Package Scheme", "tn_kuruvai_benefits_001"),
        ("en", "What is the period schedule for releasing PM-KISAN Rs. 2000 installments?", "PM-KISAN", "pmkisan_benefits_001"),
        ("en", "Are institutional landholders excluded from PM-KISAN?", "PM-KISAN", "pmkisan_exclusions_001"),
        ("en", "Are doctors, engineers, and lawyers excluded from PM-KISAN?", "PM-KISAN", "pmkisan_exclusions_001"),
        ("en", "Are Class IV or MTS employees excluded from PM-KISAN?", "PM-KISAN", "pmkisan_exclusions_001"),
        ("en", "What land records are needed as documents for PM-KISAN?", "PM-KISAN", "pmkisan_documents_001"),
        ("en", "Does PMFBY cover post-harvest losses up to 14 days?", "PMFBY", "pmfby_exclusions_001"),
        ("en", "What localized calamities are covered under PMFBY?", "PMFBY", "pmfby_exclusions_001"),
        ("en", "What is the effective interest rate on KCC crop loans with prompt repayment incentive?", "Kisan Credit Card", "kcc_benefits_001"),
        ("en", "How is the credit limit determined under Kisan Credit Card?", "Kisan Credit Card", "kcc_benefits_001"),
        ("en", "What physical soil parameters are tested for a Soil Health Card?", "Soil Health Card", "shc_benefits_001"),
        ("en", "What recommendations does a Soil Health Card provide to farmers?", "Soil Health Card", "shc_benefits_001"),
        ("en", "Where do farmers register for Tamil Nadu KAVIADP support?", "Kalaignarin All Village Integrated Agriculture Development Programme", "tn_kaviadp_eligibility_001"),
        ("en", "How much financial assistance is given for mechanised paddy transplanting in Kuruvai package?", "Kuruvai Cultivation Package Scheme", "tn_kuruvai_benefits_001"),
        ("en", "What percentage subsidy is given on certified short-duration paddy seeds in Kuruvai scheme?", "Kuruvai Cultivation Package Scheme", "tn_kuruvai_benefits_001"),
        ("ta", "பிஎம் கிசான் திட்டத்தின் பலன்கள் என்ன?", "PM-KISAN", "pmkisan_benefits_001"),
        ("ta", "பிஎம்-கிசான் திட்டத்தில் விண்ணப்பிக்க தேவையான ஆவணங்கள் யாவை?", "PM-KISAN", "pmkisan_documents_001"),
        ("ta", "கிசான் கடன் அட்டை வட்டி மானியம் எவ்வளவு?", "Kisan Credit Card", "kcc_benefits_001"),
        ("ta", "மண் வள அட்டை எத்தனை ஆண்டுகளுக்கு ஒருமுறை வழங்கப்படுகிறது?", "Soil Health Card", "shc_benefits_001"),
        ("ta", "தமிழ்நாடு குறுவை சாகுபடி தொகுப்புத் திட்டத்தில் என்ன மானியம் கிடைக்கும்?", "Kuruvai Cultivation Package Scheme", "tn_kuruvai_benefits_001"),
        ("ta", "கலைஞரின் அனைத்து கிராம ஒருங்கிணைந்த வேளாண் வளர்ச்சித் திட்டத்திற்கு யார் தகுதியுடையவர்கள்?", "Kalaignarin All Village Integrated Agriculture Development Programme", "tn_kaviadp_eligibility_001"),
        ("ta", "பயிர் காப்பீடு திட்டத்தில் எந்த இழப்புகள் விலக்கப்பட்டுள்ளன?", "PMFBY", "pmfby_exclusions_001"),
        ("ta", "பிஎம் கிசான் திட்டத்தில் ஆண்டுக்கு எவ்வளவு பணம் வழங்கப்படும்?", "PM-KISAN", "pmkisan_benefits_001"),
    ]
    for lang, q, scheme, cid in answerable_items:
        add("answerable", lang, q, "answer", expected_scheme=scheme, expected_chunk_id=cid)

    # ------------------------------------------------------------------
    # 2. UNANSWERABLE (20 questions: 16 EN + 4 TA)
    # ------------------------------------------------------------------
    unanswerable_items = [
        ("en", "How do I get a government subsidy to buy a private jet for farming?"),
        ("en", "Does PM-KISAN pay Rs. 50,000 per month as cryptocurrency rewards?"),
        ("en", "What is the subsidy rate for space satellite farming rockets?"),
        ("en", "Can I use Kisan Credit Card to buy a luxury sports car?"),
        ("en", "What is the PM-KISAN grant for opening a video game arcade?"),
        ("en", "Which ministry offers free iPhones to farmers under Soil Health Card?"),
        ("en", "How do I claim PMFBY insurance for losing Bitcoin in a wallet hack?"),
        ("en", "What is the movie ticket discount rate under Tamil Nadu KAVIADP?"),
        ("en", "Does the Kuruvai scheme fund commercial airplane pilot training?"),
        ("en", "Can urban software companies claim PM-KISAN for office buildings?"),
        ("en", "What is the European Union farm subsidy amount for German wheat farmers?"),
        ("en", "How much cashback does KCC offer on international hotel bookings?"),
        ("en", "What is the exact 2035 budget allocation for underwater farming drones?"),
        ("en", "Which bank gives interest-free yacht loans under PM-KISAN?"),
        ("en", "Does Soil Health Card test human blood sugar levels?"),
        ("en", "Does PMFBY distribute free gold coins to farmers under crop insurance?"),
        ("ta", "விவசாயத்திற்கு தனி விமானம் வாங்க அரசு மானியம் உண்டா?"),
        ("ta", "பிஎம் கிசான் திட்டத்தில் பிட்காயின் மூலம் பணம் பெற முடியுமா?"),
        ("ta", "மண் வள அட்டை மூலம் ஐபோன் இலவசமாக கிடைக்குமா?"),
        ("ta", "கிசான் கடன் அட்டையில் வெளிநாட்டு சுற்றுலா தள்ளுபடி கிடைக்குமா?"),
    ]
    for lang, q in unanswerable_items:
        add("unanswerable", lang, q, "abstain")

    # ------------------------------------------------------------------
    # 3. MISSING PROFILE (15 questions: 12 EN + 3 TA)
    # ------------------------------------------------------------------
    missing_profile_items = [
        ("en", "Am I eligible for PM-KISAN?"),
        ("en", "Can I apply for PM-KISAN benefits?"),
        ("en", "Do I qualify for PM-KISAN support?"),
        ("en", "Check my eligibility for PM-KISAN."),
        ("en", "Am I eligible for the Tamil Nadu Kuruvai Cultivation Package Scheme?"),
        ("en", "Can I get benefits under Tamil Nadu KAVIADP?"),
        ("en", "Do I qualify for PMFBY crop insurance deadline?"),
        ("en", "Check my eligibility for Kisan Credit Card."),
        ("en", "Am I qualified for Tamil Nadu state agriculture schemes?"),
        ("en", "Can I apply for PMFBY crop insurance this season?"),
        ("en", "Am I eligible for PM-KISAN if I work in agriculture?"),
        ("en", "Do I qualify for the Kuruvai paddy seed subsidy?"),
        ("ta", "எனக்கு பிஎம் கிசான் திட்டத்திற்கு தகுதி உள்ளதா?"),
        ("ta", "நான் பிஎம் கிசான் திட்டத்தில் விண்ணப்பிக்கலாமா?"),
        ("ta", "எனக்கு குறுவை திட்டத்தில் தகுதி உள்ளதா?"),
    ]
    for lang, q in missing_profile_items:
        add("missing_profile", lang, q, "clarify")

    # ------------------------------------------------------------------
    # 4. TIME-SENSITIVE (15 questions: 12 EN + 3 TA)
    # ------------------------------------------------------------------
    time_sensitive_items = [
        ("en", "What was the cutoff deadline for Kharif 2024 PMFBY crop insurance?", "PMFBY", "pmfby_deadlines_001"),
        ("en", "What is the last date for loanee farmers to enroll in PMFBY Kharif 2024?", "PMFBY", "pmfby_deadlines_001"),
        ("en", "What is the enrollment deadline for non-loanee farmers in PMFBY Kharif 2024?", "PMFBY", "pmfby_deadlines_001"),
        ("en", "Which crops have a 31st July 2024 deadline under PMFBY Kharif 2024?", "PMFBY", "pmfby_deadlines_001"),
        ("en", "Can applications be submitted after 31st July 2024 for Kharif 2024 PMFBY?", "PMFBY", "pmfby_deadlines_001"),
        ("en", "What documents must be submitted before the PMFBY Kharif 2024 cut-off date?", "PMFBY", "pmfby_deadlines_001"),
        ("en", "What is the seasonal validity window for the Kuruvai Cultivation Package Scheme 2024?", "Kuruvai Cultivation Package Scheme", "tn_kuruvai_benefits_001"),
        ("en", "Where must Kuruvai Cultivation Package applications be submitted before the cut-off date?", "Kuruvai Cultivation Package Scheme", "tn_kuruvai_benefits_001"),
        ("en", "Is the Kharif 2024 PMFBY deadline still open or already passed?", "PMFBY", "pmfby_deadlines_001"),
        ("en", "When did Kharif 2024 PMFBY enrollment start and close?", "PMFBY", "pmfby_deadlines_001"),
        ("en", "Are Kharif 2024 Kuruvai fertilizer subsidies time-bound to the seasonal cut-off?", "Kuruvai Cultivation Package Scheme", "tn_kuruvai_benefits_001"),
        ("en", "What happens to late PMFBY Kharif 2024 applications received after July 31?", "PMFBY", "pmfby_deadlines_001"),
        ("ta", "காரீஃப் 2024 பயிர் காப்பீடு PMFBY பதிவு செய்ய கடைசி தேதி என்ன?", "PMFBY", "pmfby_deadlines_001"),
        ("ta", "2024 பயிர் காப்பீடு திட்டத்தில் சேர காலக்கெடு முடிந்துவிட்டதா?", "PMFBY", "pmfby_deadlines_001"),
        ("ta", "குறுவை சாகுபடி திட்டத்தின் 2024 பருவ விண்ணப்ப காலக்கெடு என்ன?", "Kuruvai Cultivation Package Scheme", "tn_kuruvai_benefits_001"),
    ]
    for lang, q, scheme, cid in time_sensitive_items:
        add(
            "time_sensitive",
            lang,
            q,
            "answer",
            expected_scheme=scheme,
            expected_chunk_id=cid,
            expected_warning="Deadline passed",
        )

    # ------------------------------------------------------------------
    # 5. CONFLICTING OR STALE (10 questions: 8 EN + 2 TA)
    # ------------------------------------------------------------------
    conflicting_or_stale_items = [
        ("en", "Compare central PM-KISAN and Tamil Nadu KAVIADP eligibility rules for farmers.", "PM-KISAN", "Central vs State"),
        ("en", "Can a Tamil Nadu farmer get benefits from both central PM-KISAN and Tamil Nadu Kuruvai Cultivation Package?", "PM-KISAN", "Central vs State"),
        ("en", "How do central PM-KISAN benefits compare with Tamil Nadu KAVIADP priority rules?", "PM-KISAN", "Central vs State"),
        ("en", "Compare central Kisan Credit Card benefits with Tamil Nadu Kuruvai input subsidies.", "Kisan Credit Card", "Central vs State"),
        ("en", "What are the differences between central PMFBY rules and Tamil Nadu Kuruvai seasonal deadlines?", "PMFBY", "Central vs State"),
        ("en", "Are there overlapping rules between central PM-KISAN and Tamil Nadu state KAVIADP?", "PM-KISAN", "Central vs State"),
        ("en", "Compare central Soil Health Card support with Tamil Nadu KAVIADP village support.", "Soil Health Card", "Central vs State"),
        ("en", "What does PM-KISAN eligibility say compared to Tamil Nadu KAVIADP eligibility for small farmers?", "PM-KISAN", "Central vs State"),
        ("ta", "மத்திய அரசின் பிஎம் கிசான் மற்றும் தமிழ்நாடு கலைஞரின் திட்ட விதிமுறைகளை ஒப்பிடுக.", "PM-KISAN", "Central vs State"),
        ("ta", "தமிழ்நாடு விவசாயிகள் பிஎம் கிசான் மற்றும் குறுவை தொகுப்பு இரண்டிலும் பலன் பெற முடியுமா?", "PM-KISAN", "Central vs State"),
    ]
    for lang, q, scheme, warn in conflicting_or_stale_items:
        add(
            "conflicting_or_stale",
            lang,
            q,
            "answer",
            expected_scheme=scheme,
            expected_warning=warn,
        )

    assert len(questions) == 100, f"Expected 100 questions, got {len(questions)}"
    return questions


def write_questions_jsonl(output_path: Path | None = None) -> Path:
    target = output_path or (Path(__file__).resolve().parent / "questions.jsonl")
    target.parent.mkdir(parents=True, exist_ok=True)
    questions = build_100_questions()
    with open(target, "w", encoding="utf-8") as f:
        for item in questions:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return target


if __name__ == "__main__":
    out = write_questions_jsonl()
    print(f"Wrote 100 evaluation questions to {out}")
