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
        # Check prompt content for common agricultural tasks
        lower_prompt = prompt.lower()

        if "query reformulation" in lower_prompt or "rewrite this question" in lower_prompt:
            # Extract original question from prompt
            match = re.search(r"Original question:\s*\n*(.*?)(?=\nTask:|$)", prompt, re.DOTALL)
            if match:
                q = match.group(1).strip()
                return f"{q} eligibility criteria benefits official guidelines"
            return "PM-KISAN eligibility documents application procedure"

        if "tamil" in lower_prompt:
            return (
                "பிஎம்-கிசான் திட்டத்தின் கீழ் தகுதியான விவசாய குடும்பங்களுக்கு ஆண்டுக்கு "
                "ரூ. 6,000 மூன்று தவணைகளாக தலா ரூ. 2,000 வீதம் நேரடி வங்கி பரிமாற்றம் மூலம் வழங்கப்படுகிறது [pmkisan_benefits_001]."
            )

        if "pm-kisan" in lower_prompt or "pmkisan" in lower_prompt:
            if "benefit" in lower_prompt or "installment" in lower_prompt or "amount" in lower_prompt:
                return (
                    "Eligible farmer families receive a financial benefit of Rs. 6,000 per annum per family, "
                    "payable in three equal installments of Rs. 2,000 each via Direct Benefit Transfer [pmkisan_benefits_001]."
                )
            if "document" in lower_prompt or "apply" in lower_prompt:
                return (
                    "To apply for PM-KISAN, farmers must submit their Aadhaar card, land ownership documents (Patta/Chitta), "
                    "active bank account details linked to Aadhaar, and mobile number [pmkisan_documents_001]."
                )
            if "tax" in lower_prompt or "exclusion" in lower_prompt:
                return (
                    "Persons who paid income tax in the last assessment year or are serving/retired government employees "
                    "are excluded from PM-KISAN benefits [pmkisan_exclusions_001]."
                )
            return (
                "All landholding farmer families with cultivable landholding in their names are eligible for PM-KISAN benefits [pmkisan_eligibility_001]."
            )

        if "fasal bima" in lower_prompt or "pmfby" in lower_prompt:
            return (
                "Under PMFBY Kharif 2024, the enrollment deadline for loanee and non-loanee farmers was 31st July 2024 [pmfby_deadlines_001]. "
                "Risks such as war, nuclear perils, and cattle grazing are strictly excluded [pmfby_exclusions_001]."
            )

        if "kisan credit card" in lower_prompt or "kcc" in lower_prompt:
            return (
                "Kisan Credit Card (KCC) provides short-term crop loans up to Rs. 3 lakh with 2% interest subvention and 3% prompt repayment incentive, "
                "resulting in an effective 4% interest rate per annum [kcc_benefits_001]."
            )

        if "soil health card" in lower_prompt:
            return (
                "Soil Health Cards are issued once every 3 years after laboratory testing of 12 chemical and physical parameters [shc_benefits_001]."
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
            # Check if retrieved chunks contain relevant text
            has_relevant = "pmkisan" in lower_prompt or "pmfby" in lower_prompt or "kcc" in lower_prompt or "soil" in lower_prompt
            mock_data = {
                "is_relevant": has_relevant,
                "relevant_chunk_ids": ["pmkisan_benefits_001"] if has_relevant else [],
                "score": 0.95 if has_relevant else 0.2,
                "reason": "Retrieved chunks match farmer scheme question." if has_relevant else "No matching chunks found."
            }
            return schema.model_validate(mock_data)

        # Profile extraction schema handling
        if "profile" in schema.__name__.lower() or "extractor" in lower_prompt:
            mock_data: Dict[str, Any] = {}
            if "tamil nadu" in lower_prompt:
                mock_data["state"] = "Tamil Nadu"
            if "thanjavur" in lower_prompt:
                mock_data["district"] = "Thanjavur"
            if "acre" in lower_prompt:
                match = re.search(r"(\d+(\.\d+)?)\s*acre", lower_prompt)
                if match:
                    mock_data["land_size_acres"] = float(match.group(1))
            if "income tax" in lower_prompt:
                mock_data["is_income_tax_payer"] = "pay" in lower_prompt and "not" not in lower_prompt
            if "paddy" in lower_prompt:
                mock_data["crop_name"] = "paddy"
            return schema.model_validate(mock_data)

        # Verification schema handling
        if "verif" in schema.__name__.lower() or "factual consistency" in lower_prompt:
            mock_data = {
                "all_supported": True,
                "supported_sentences": [
                    "Eligible farmer families receive a financial benefit of Rs. 6,000 per annum [pmkisan_benefits_001]."
                ],
                "unsupported_sentences": [],
                "verified_answer": "Eligible farmer families receive a financial benefit of Rs. 6,000 per annum [pmkisan_benefits_001]."
            }
            return schema.model_validate(mock_data)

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
        # Parse JSON from output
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
