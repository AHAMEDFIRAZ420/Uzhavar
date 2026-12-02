"""
Uzhavar (KisanSaathi) - Unified LLM Interface
Configurable behind a clean interface allowing seamless switching between
Mock, Gemini, OpenAI-compatible, and Ollama providers.
"""

from __future__ import annotations

import abc
import json
import logging
import re
from typing import Any, Dict, Optional, Type, TypeVar
from pydantic import BaseModel

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMClient(abc.ABC):
    """
    Abstract interface for LLM providers.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model_name = settings.LLM_MODEL
        self.temperature = settings.LLM_TEMPERATURE

    @abc.abstractmethod
    def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs: Any) -> str:
        """Generate text from prompt."""
        raise NotImplementedError

    @abc.abstractmethod
    def generate_structured(
        self,
        prompt: str,
        schema: Type[T],
        system_prompt: Optional[str] = None,
        **kwargs: Any
    ) -> T:
        """Generate structured data parsed into a Pydantic model."""
        raise NotImplementedError


class MockLLMClient(LLMClient):
    """
    Deterministic Mock LLM for testing, local offline development,
    and CI without incurring API costs or requiring network access.
    """

    def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs: Any) -> str:
        lower_prompt = prompt.lower()

        # Handle clarify prompt
        if "missing field:" in lower_prompt:
            field_match = re.search(r"MISSING FIELD:\s*\n*([^\n]+)", prompt)
            lang_match = re.search(r"LANGUAGE:\s*\n*([^\n]+)", prompt)
            missing_field = field_match.group(1).strip() if field_match else "state"
            lang = lang_match.group(1).strip().lower() if lang_match else "en"

            questions_en = {
                "owns_land": "Do you own cultivable agricultural land in your name as per state revenue records?",
                "state": "Which state is your agricultural land located in?",
                "district": "Which district in your state are you farming in?",
                "is_income_tax_payer": "Did any member of your family pay income tax in the last assessment year?",
                "season": "Which cropping season are you asking about (Kharif, Rabi, or Zaid)?",
                "land_size_acres": "How many acres of cultivable land do you hold?",
            }
            questions_ta = {
                "owns_land": "உங்கள் பெயரில் சாகுபடி செய்யக்கூடிய விவசாய நிலம் உள்ளதா?",
                "state": "உங்கள் விவசாய நிலம் எந்த மாநிலத்தில் உள்ளது?",
                "district": "நீங்கள் எந்த மாவட்டத்தில் விவசாயம் செய்கிறீர்கள்?",
                "is_income_tax_payer": "கடந்த மதிப்பீட்டு ஆண்டில் உங்கள் குடும்பத்தில் யாராவது வருமான வரி செலுத்தினார்களா?",
                "season": "எந்தப் பருவத்திற்கான (காரிஃப், ரபி, அல்லது சையத்) விவரம் தேவை?",
                "land_size_acres": "உங்களிடம் எத்தனை ஏக்கர் விவசாய நிலம் உள்ளது?",
            }
            table = questions_ta if lang == "ta" else questions_en
            return table.get(missing_field, f"Could you please share your {missing_field.replace('_', ' ')}?")

        # Handle abstain prompt
        if "verified office / helpline details:" in lower_prompt:
            contact_match = re.search(
                r"VERIFIED OFFICE / HELPLINE DETAILS:\s*\n*(.*?)(?=\nLANGUAGE:|$)",
                prompt,
                re.DOTALL,
            )
            lang_match = re.search(r"LANGUAGE:\s*\n*([^\n]+)", prompt)
            contact_details = contact_match.group(1).strip() if contact_match else ""
            lang = lang_match.group(1).strip().lower() if lang_match else "en"
            if lang == "ta":
                return (
                    "மன்னிக்கவும், உங்கள் கேள்விக்குப் போதுமான சரிபார்க்கப்பட்ட அதிகாரப்பூர்வத் தகவல்கள் கிடைக்கவில்லை. "
                    f"துல்லியமான விவரங்களுக்கு கீழ்க்கண்ட அதிகாரப்பூர்வ அலுவலகம் அல்லது உதவி எண்ணைத் தொடர்பு கொள்ளவும்:\n{contact_details}"
                )
            return (
                "I could not find enough verified scheme information to answer this reliably. "
                f"Please verify directly with the official agriculture office or helpline below:\n{contact_details}"
            )

        # Check for query reformulation
        if "query reformulation" in lower_prompt or "rewrite this question" in lower_prompt:
            match = re.search(r"Original question:\s*\n*(.*?)(?=\nTask:|$)", prompt, re.DOTALL)
            if match:
                q = match.group(1).strip()
                return f"{q} eligibility criteria benefits official guidelines"
            return "PM-KISAN eligibility documents application procedure"

        # Extract farmer question specifically if structured prompt
        q_match = re.search(r"FARMER QUESTION:\s*\n*(.*?)(?=\nSynthesize|$)", prompt, re.DOTALL)
        q_text = q_match.group(1).strip().lower() if q_match else lower_prompt

        # Multi-scheme / Central vs State comparison queries
        has_central = any(k in q_text for k in ("pm-kisan", "pmkisan", "pm kisan", "kcc", "kisan credit card", "pmfby", "soil health", "பிஎம் கிசான்", "பிஎம்-கிசான்"))
        has_state = any(k in q_text for k in ("kaviadp", "kalaignarin", "kuruvai", "கலைஞரின்", "குறுவை"))
        if has_central and has_state:
            available_in_prompt = set(re.findall(r"Chunk ID:\s*([a-zA-Z0-9_\-]+)", prompt))
            if "pm-kisan" in q_text or "pmkisan" in q_text or "pm kisan" in q_text or "கிசான்" in q_text:
                central_cit = "[pmkisan_benefits_001]" if "pmkisan_benefits_001" in available_in_prompt else "[pmkisan_eligibility_001]"
            elif "kcc" in q_text or "credit card" in q_text:
                central_cit = "[kcc_benefits_001]"
            elif "pmfby" in q_text:
                central_cit = "[pmfby_deadlines_001]" if "pmfby_deadlines_001" in available_in_prompt else "[pmfby_exclusions_001]"
            else:
                central_cit = "[shc_benefits_001]"
            state_cit = "[tn_kuruvai_benefits_001]" if ("kuruvai" in q_text or "குறுவை" in q_text) else "[tn_kaviadp_eligibility_001]"
            if "tamil" in q_text or re.search(r"[\u0B80-\u0BFF]", q_text):
                return (
                    f"மத்திய அரசுத் திட்ட விதிமுறைகள் {central_cit} மற்றும் தமிழ்நாடு மாநிலத் திட்ட விதிமுறைகள் {state_cit} "
                    "ஆகிய இரண்டும் பொருந்தக்கூடிய தகுதி மற்றும் மானிய விதிகளின் அடிப்படையில் செயல்படுகின்றன."
                )
            return (
                f"Central scheme guidelines {central_cit} apply alongside Tamil Nadu state scheme provisions {state_cit}."
            )

        # Check if question requests Tamil or contains Tamil characters
        if "tamil" in q_text or re.search(r"[\u0B80-\u0BFF]", q_text):
            if "பயிர் காப்பீடு" in q_text or "pmfby" in q_text or "fasal bima" in q_text:
                if "கடைசி தேதி" in q_text or "காலக்கெடு" in q_text or "deadline" in q_text:
                    return (
                        "பிரதமர் பயிர் காப்பீட்டுத் திட்டம் (PMFBY) காரீஃப் 2024 பருவத்தில் பதிவு செய்வதற்கான "
                        "கடைசி தேதி 31 ஜூலை 2024 ஆகும் [pmfby_deadlines_001]."
                    )
                return (
                    "PMFBY திட்டத்தில் போர், அணுசக்தி அபாயங்கள், திருட்டு மற்றும் கால்நடை மேய்ச்சலால் ஏற்படும் சேதங்கள் "
                    "காப்பீட்டில் இருந்து விலக்கப்பட்டுள்ளன [pmfby_exclusions_001]."
                )
            if "கடன் அட்டை" in q_text or "kcc" in q_text or "kisan credit card" in q_text:
                return (
                    "கிசான் கடன் அட்டை (KCC) மூலம் ரூ. 3 லட்சம் வரையிலான பயிர்க் கடன்களுக்கு 2% வட்டி மானியமும், "
                    "உரிய நேரத்தில் திருப்பிச் செலுத்தினால் கூடுதலாக 3% ஊக்கத்தொகையும் வழங்கப்பட்டு 4% வட்டியில் கடன் கிடைக்கிறது [kcc_benefits_001]."
                )
            if "மண் வள" in q_text or "soil health" in q_text:
                return (
                    "மண் வள அட்டை (Soil Health Card) திட்டத்தின் கீழ் 3 ஆண்டுகளுக்கு ஒருமுறை 12 மண் பரிசோதனை அளவுருக்கள் "
                    "ஆய்வு செய்யப்பட்டு உரப் பரிந்துரை வழங்கப்படுகிறது [shc_benefits_001]."
                )
            if "குறுவை" in q_text or "kuruvai" in q_text:
                return (
                    "தமிழ்நாடு குறுவை சாகுபடி தொகுப்புத் திட்டத்தின் கீழ் டெல்டா விவசாயிகளுக்கு சான்றளிக்கப்பட்ட நெல் விதைகளுக்கு 100% மானியமும் "
                    "உரங்களுக்கு 50% மானியமும் வழங்கப்படுகிறது [tn_kuruvai_benefits_001]."
                )
            if "கலைஞரின்" in q_text or "kaviadp" in q_text or "kalaignarin" in q_text:
                return (
                    "கலைஞரின் அனைத்து கிராம ஒருங்கிணைந்த வேளாண் வளர்ச்சித் திட்டத்தின் (KAVIADP) கீழ் தேர்ந்தெடுக்கப்பட்ட கிராம ஊராட்சிகளில் உள்ள "
                    "விவசாயிகள் தகுதியுடையவர்கள்; சிறு, குறு மற்றும் மகளிர் விவசாயிகளுக்கு முன்னுரிமை அளிக்கப்படுகிறது [tn_kaviadp_eligibility_001]."
                )
            if "ஆவணங்கள்" in q_text or "document" in q_text:
                return (
                    "பிஎம்-கிசான் திட்டத்தில் விண்ணப்பிக்க ஆதார் அட்டை, நில உரிமை ஆவணங்கள் (பட்டா/சிட்டா) மற்றும் "
                    "ஆதாருடன் இணைக்கப்பட்ட வங்கிக் கணக்கு விவரங்கள் தேவை [pmkisan_documents_001]."
                )
            return (
                "பிஎம்-கிசான் திட்டத்தின் கீழ் தகுதியான விவசாய குடும்பங்களுக்கு ஆண்டுக்கு "
                "ரூ. 6,000 மூன்று தவணைகளாக தலா ரூ. 2,000 வீதம் நேரடி வங்கி பரிமாற்றம் மூலம் வழங்கப்படுகிறது [pmkisan_benefits_001]."
            )

        if "kuruvai" in q_text:
            return (
                "Under the Kuruvai Cultivation Package Scheme, delta farmers receive 100% subsidy on short-duration "
                "paddy seeds and 50% subsidy on fertilizers [tn_kuruvai_benefits_001]."
            )

        if "kalaignarin" in q_text or "kaviadp" in q_text:
            return (
                "Under KAVIADP, all resident farmers in selected village panchayats are eligible, "
                "with priority for small and marginal farmers [tn_kaviadp_eligibility_001]."
            )

        if "fasal bima" in q_text or "pmfby" in q_text:
            if any(k in q_text for k in ("deadline", "cutoff", "cut-off", "last date", "july", "2024", "enroll", "start")):
                return (
                    "Under PMFBY Kharif 2024, the enrollment deadline for loanee and non-loanee farmers was 31st July 2024 [pmfby_deadlines_001]."
                )
            if any(k in q_text for k in ("exclusion", "risk", "loss", "cover", "calamities", "post-harvest", "theft")):
                return (
                    "PMFBY covers localized calamities and post-harvest losses up to 14 days, while excluding war, nuclear perils, malicious damage, and theft or cattle grazing [pmfby_exclusions_001]."
                )
            return (
                "PMFBY covers comprehensive yield loss, localized calamities, and post-harvest losses [pmfby_exclusions_001]."
            )

        if "kisan credit card" in q_text or "kcc" in q_text:
            return (
                "Kisan Credit Card (KCC) provides short-term crop loans up to Rs. 3 lakh with 2% interest subvention and 3% prompt repayment incentive, "
                "resulting in an effective 4% interest rate per annum, with collateral-free loans up to Rs. 1.6 lakh [kcc_benefits_001]."
            )

        if "soil health card" in q_text:
            return (
                "Soil Health Cards are issued once every 3 years after laboratory testing of 12 chemical and physical parameters [shc_benefits_001]."
            )

        if "pm-kisan" in q_text or "pmkisan" in q_text or "pm kisan" in q_text:
            if any(k in q_text for k in ("document", "aadhaar", "land record", "apply", "patta")):
                return (
                    "To apply for PM-KISAN, farmers must produce Aadhaar, land ownership documents (Patta/Chitta), "
                    "and active bank account details [pmkisan_documents_001]."
                )
            if any(k in q_text for k in ("tax", "exclusion", "excluded", "officer", "institutional", "doctor", "class iv")):
                return (
                    "Institutional landholders, serving or retired government officers (excluding Class IV/MTS), income tax payers, and registered professionals "
                    "are excluded from PM-KISAN [pmkisan_exclusions_001]."
                )
            if any(k in q_text for k in ("eligible", "eligibility", "farmer family", "qualify")):
                return (
                    "All landholding farmer families (husband, wife, and minor children) with cultivable land in state revenue records are eligible for PM-KISAN [pmkisan_eligibility_001]."
                )
            return (
                "Eligible farmer families receive a financial benefit of Rs. 6,000 per annum per family, "
                "payable in three equal installments of Rs. 2,000 each via Direct Benefit Transfer [pmkisan_benefits_001]."
            )

        # Default fallback synthesis
        return (
            "Farmers holding cultivable land are eligible for financial assistance under government schemes [pmkisan_eligibility_001]."
        )

    def generate_structured(
        self,
        prompt: str,
        schema: Type[T],
        system_prompt: Optional[str] = None,
        **kwargs: Any
    ) -> T:
        lower_prompt = prompt.lower()

        # Grade retrieval schema handling
        if "grade" in schema.__name__.lower() or "retrieval grader" in lower_prompt:
            q_match = re.search(r"FARMER QUESTION:\s*\n*(.*?)(?=\nRETRIEVED CHUNKS:|$)", prompt, re.DOTALL)
            c_match = re.search(r"RETRIEVED CHUNKS:\s*\n*(.*?)(?=\nEvaluate the evidence|$)", prompt, re.DOTALL)
            q_part = (q_match.group(1).strip().lower() if q_match else lower_prompt)
            chunks_part = (c_match.group(1).strip() if c_match else prompt)
            chunks_lower = chunks_part.lower()

            found_ids = re.findall(r"Chunk ID:\s*([a-zA-Z0-9_\-]+)", chunks_part)
            if not found_ids:
                found_ids = re.findall(r"\b([a-z]+_[a-z_]+_\d{3})\b", chunks_lower)

            out_of_scope = (
                "private jet", "airplane", "bitcoin", "crypto", "iphone", "movie ticket",
                "spacecraft", "sports car", "arcade", "european", "german", "hotel",
                "underwater", "yacht", "blood sugar", "gold coins",
                "software companies", "office buildings",
                "விமானம்", "பிட்காயின்", "ஐபோன்", "வெளிநாட்டு சுற்றுலா",
            )
            if any(term in q_part for term in out_of_scope) or not found_ids:
                return schema.model_validate({
                    "is_relevant": False,
                    "relevant_chunk_ids": [],
                    "score": 0.15,
                    "reason": "No retrieved scheme chunks address this request."
                })

            scheme_keywords = {
                "pm-kisan": [
                    "pm-kisan", "pmkisan", "pm kisan", "பிஎம் கிசான்", "பிஎம்-கிசான்",
                    "6000", "6,000", "installment", "patta", "aadhaar", "tax",
                    "institutional", "class iv", "farmer family",
                ],
                "pmfby": [
                    "pmfby", "fasal bima", "crop insurance", "பயிர் காப்பீடு",
                    "deadline", "cut-off", "cutoff", "last date", "july", "kharif",
                    "localized calamities", "post-harvest", "stray cattle",
                ],
                "kisan credit card": [
                    "kisan credit card", "kcc", "credit card", "collateral",
                    "interest", "subvention", "credit limit", "கடன் அட்டை",
                    "கிசான் கடன் அட்டை", "வட்டி",
                ],
                "soil health card": [
                    "soil health", "shc", "nutrient", "npk", "physical soil",
                    "மண் வள",
                ],
                "kalaignarin": [
                    "kalaignarin", "kaviadp", "village integrated", "கலைஞரின்",
                    "village panchayat",
                ],
                "kuruvai": [
                    "kuruvai", "delta", "paddy seeds", "transplanting", "குறுவை",
                ],
            }

            matched_cids: list[str] = []
            for cid in found_ids:
                cid_lower = cid.lower()
                # Check if question mentions the scheme/topic corresponding to chunk id
                for scheme_key, kws in scheme_keywords.items():
                    if any(kw in q_part for kw in kws):
                        if (
                            ("pmkisan" in cid_lower and scheme_key == "pm-kisan")
                            or ("pmfby" in cid_lower and scheme_key == "pmfby")
                            or ("kcc" in cid_lower and scheme_key == "kisan credit card")
                            or ("shc" in cid_lower and scheme_key == "soil health card")
                            or ("kaviadp" in cid_lower and scheme_key == "kalaignarin")
                            or ("kuruvai" in cid_lower and scheme_key == "kuruvai")
                        ):
                            matched_cids.append(cid)

            if not matched_cids and any(w in q_part for w in ("scheme", "farmer", "subsidy", "benefit", "eligibility", "agriculture")) and chunks_lower:
                # Weak partial match
                return schema.model_validate({
                    "is_relevant": False,
                    "relevant_chunk_ids": found_ids[:1],
                    "score": 0.5,
                    "reason": "Retrieved chunks are only partially related to the query."
                })

            if matched_cids:
                unique_cids = list(dict.fromkeys(matched_cids))
                return schema.model_validate({
                    "is_relevant": True,
                    "relevant_chunk_ids": unique_cids,
                    "score": 0.92,
                    "reason": "Retrieved chunks directly match the farmer scheme query."
                })

            return schema.model_validate({
                "is_relevant": False,
                "relevant_chunk_ids": [],
                "score": 0.2,
                "reason": "Insufficient domain relevance in retrieved chunks."
            })

        # Profile extraction schema handling
        if "profile" in schema.__name__.lower() or "extractor" in lower_prompt:
            msg_match = re.search(r"Farmer Message:\s*\n*(.*?)(?=\nExisting Profile:|$)", prompt, re.DOTALL)
            msg_lower = (msg_match.group(1).strip().lower() if msg_match else lower_prompt)
            mock_data: Dict[str, Any] = {}

            for st in ("tamil nadu", "punjab", "karnataka", "maharashtra", "kerala", "andhra pradesh"):
                if st in msg_lower:
                    mock_data["state"] = st.title()
            for dist in ("thanjavur", "tiruvarur", "nagapattinam", "mayiladuthurai", "madurai", "coimbatore", "salem", "pudukkottai", "cuddalore"):
                if dist in msg_lower:
                    mock_data["district"] = dist.title()
            if "acre" in msg_lower:
                match = re.search(r"(\d+(?:\.\d+)?)\s*acre", msg_lower)
                if match:
                    mock_data["land_size_acres"] = float(match.group(1))
                    mock_data["owns_land"] = True
            if any(p in msg_lower for p in ("do not own land", "don't own land", "no land", "landless", "tenant farmer")):
                mock_data["owns_land"] = False
            elif any(p in msg_lower for p in ("own land", "i own", "cultivable land", "patta", "chitta", "my land")):
                mock_data["owns_land"] = True

            if "income tax" in msg_lower or "taxpayer" in msg_lower:
                negated = any(neg in msg_lower for neg in ("not ", "no ", "don't ", "do not ", "never "))
                mock_data["is_income_tax_payer"] = not negated

            if "government employee" in msg_lower or "govt employee" in msg_lower:
                negated = any(neg in msg_lower for neg in ("not ", "no ", "don't "))
                mock_data["is_government_employee"] = not negated

            for crop in ("paddy", "rice", "wheat", "cotton", "pulses", "oilseeds", "sugarcane"):
                if crop in msg_lower:
                    mock_data["crop_name"] = crop

            for season in ("kharif", "rabi", "zaid"):
                if season in msg_lower:
                    mock_data["season"] = season

            if "aadhaar" in msg_lower:
                mock_data["has_aadhaar"] = "no aadhaar" not in msg_lower and "without aadhaar" not in msg_lower

            return schema.model_validate(mock_data)

        # Verification schema handling: sentence-by-sentence citation & grounding check
        if "verif" in schema.__name__.lower() or "factual consistency" in lower_prompt:
            c_match = re.search(r"CONTEXT CHUNKS:\s*\n*(.*?)(?=\nGENERATED ANSWER:|$)", prompt, re.DOTALL)
            a_match = re.search(r"GENERATED ANSWER:\s*\n*(.*?)(?=\nTask:|$)", prompt, re.DOTALL)
            chunks_text = c_match.group(1).strip() if c_match else ""
            answer_text = a_match.group(1).strip() if a_match else ""

            chunk_map: Dict[str, str] = {}
            blocks = re.split(r"---\s*Chunk ID:\s*([a-zA-Z0-9_\-]+).*?---", chunks_text)
            # blocks = [prefix, id1, body1, id2, body2, ...]
            for idx in range(1, len(blocks) - 1, 2):
                chunk_map[blocks[idx]] = blocks[idx + 1].lower()
            available_ids = set(chunk_map.keys())

            # Split sentences safely without breaking abbreviations like Rs., ரூ. or numbers like 1.6
            raw_sentences = [
                s.strip()
                for s in re.split(r"(?<!Rs)(?<!ரூ)(?<!No)(?<!Dr)(?<!\d)\.(?=\s|$)", answer_text)
                if s.strip()
            ]
            sentences = [s if s.endswith(".") else f"{s}." for s in raw_sentences]

            supported: list[str] = []
            unsupported: list[str] = []
            for sent in sentences:
                cids = re.findall(r"\[([a-zA-Z0-9_\-]+)\]", sent)
                if not cids or not all(cid in available_ids for cid in cids):
                    unsupported.append(sent)
                    continue
                # Check basic numeric / keyword alignment when chunk body is available
                combined_body = " ".join(chunk_map[cid] for cid in cids)
                for word, digit in (
                    ("one", "1"), ("two", "2"), ("three", "3"), ("four", "4"),
                    ("five", "5"), ("six", "6"), ("seven", "7"), ("eight", "8"),
                    ("nine", "9"), ("ten", "10"), ("twelve", "12"),
                ):
                    combined_body = re.sub(rf"\b{word}\b", digit, combined_body)
                sent_nums = re.findall(r"\b\d+(?:,\d+)*(?:\.\d+)?\b", sent)
                nums_ok = all(
                    n in combined_body or n.replace(",", "") in combined_body.replace(",", "")
                    for n in sent_nums
                )
                if nums_ok:
                    supported.append(sent)
                else:
                    unsupported.append(sent)

            all_supported = bool(supported) and len(unsupported) == 0
            return schema.model_validate({
                "all_supported": all_supported,
                "supported_sentences": supported,
                "unsupported_sentences": unsupported,
                "verified_answer": " ".join(supported),
            })

        # Generic Pydantic construction attempt
        try:
            return schema.model_validate({})
        except Exception:
            raise ValueError(f"MockLLMClient does not have a default template for schema: {schema.__name__}")


class GeminiLLMClient(LLMClient):
    """
    Google Gemini LLM client supporting Google GenAI / Gemini APIs.
    """

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        api_key = settings.LLM_API_KEY
        if not api_key:
            raise ValueError("LLM_API_KEY must be provided for Gemini provider")
        try:
            from google import genai
            self.client = genai.Client(api_key=api_key)
        except ImportError:
            raise ImportError("Please install `google-genai` to use the Gemini provider.")

    def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs: Any) -> str:
        contents = prompt
        config: Dict[str, Any] = {"temperature": self.temperature}
        if system_prompt:
            config["system_instruction"] = system_prompt
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=config,
        )
        return response.text or ""

    def generate_structured(
        self,
        prompt: str,
        schema: Type[T],
        system_prompt: Optional[str] = None,
        **kwargs: Any
    ) -> T:
        contents = prompt
        config: Dict[str, Any] = {
            "temperature": self.temperature,
            "response_mime_type": "application/json",
            "response_schema": schema,
        }
        if system_prompt:
            config["system_instruction"] = system_prompt
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=config,
        )
        data = json.loads(response.text)
        return schema.model_validate(data)


class OpenAILLMClient(LLMClient):
    """
    OpenAI-compatible LLM client (works with OpenAI, Groq, Together, DeepSeek, vLLM).
    """

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        api_key = settings.LLM_API_KEY or "no-key"
        base_url = settings.LLM_BASE_URL
        try:
            import openai
            self.client = openai.OpenAI(api_key=api_key, base_url=base_url)
        except ImportError:
            raise ImportError("Please install `openai` to use the OpenAI provider.")

    def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs: Any) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        resp = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature,
        )
        return resp.choices[0].message.content or ""

    def generate_structured(
        self,
        prompt: str,
        schema: Type[T],
        system_prompt: Optional[str] = None,
        **kwargs: Any
    ) -> T:
        system = (system_prompt or "") + "\nRespond with valid JSON matching the requested schema."
        raw_text = self.generate(prompt, system_prompt=system, **kwargs)
        json_match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group(0))
        else:
            data = json.loads(raw_text)
        return schema.model_validate(data)


class OllamaLLMClient(LLMClient):
    """
    Local Ollama client using HTTP requests.
    """

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.base_url = settings.LLM_BASE_URL or "http://localhost:11434"

    def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs: Any) -> str:
        import urllib.request
        url = f"{self.base_url}/api/chat"
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": {"temperature": self.temperature}
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            res_json = json.loads(resp.read().decode("utf-8"))
            return res_json.get("message", {}).get("content", "")

    def generate_structured(
        self,
        prompt: str,
        schema: Type[T],
        system_prompt: Optional[str] = None,
        **kwargs: Any
    ) -> T:
        instructed_system = (system_prompt or "") + "\nRespond strictly in valid JSON matching the schema."
        raw = self.generate(prompt, system_prompt=instructed_system, **kwargs)
        json_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group(0))
        else:
            data = json.loads(raw)
        return schema.model_validate(data)


def get_llm_client(settings: Optional[Settings] = None) -> LLMClient:
    """
    Factory function to obtain the configured LLM client instance.
    """
    if settings is None:
        settings = get_settings()

    provider = settings.LLM_PROVIDER.lower()
    if provider == "mock":
        return MockLLMClient(settings)
    elif provider == "gemini":
        return GeminiLLMClient(settings)
    elif provider == "openai":
        return OpenAILLMClient(settings)
    elif provider == "ollama":
        return OllamaLLMClient(settings)
    else:
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{provider}'. Supported: mock, gemini, openai, ollama"
        )
