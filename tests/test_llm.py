"""
Unit tests for the configurable LLM interface, MockLLMClient, and prompt templating.
"""

import unittest
from pydantic import BaseModel, ValidationError
from typing import List

from app.config import Settings
from app.llm import MockLLMClient, get_llm_client
from app.prompts import load_prompt, render_prompt


class MockGradeSchema(BaseModel):
    is_relevant: bool
    relevant_chunk_ids: List[str]
    score: float
    reason: str


class MockProfileSchema(BaseModel):
    state: str = ""
    district: str = ""
    land_size_acres: float = 0.0


class TestLLMInterface(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(LLM_PROVIDER="mock")
        self.client = get_llm_client(self.settings)

    def test_client_is_mock_llm(self):
        self.assertIsInstance(self.client, MockLLMClient)

    def test_mock_llm_generate_pmkisan(self):
        response = self.client.generate("What are the benefits under PM-KISAN?")
        self.assertIn("6,000", response)
        self.assertIn("[pmkisan_benefits_001]", response)

    def test_mock_llm_generate_structured_grading(self):
        prompt = "retrieval grader: question about pmkisan benefits with chunk pmkisan_benefits_001"
        result = self.client.generate_structured(prompt, MockGradeSchema)
        self.assertTrue(result.is_relevant)
        self.assertIn("pmkisan_benefits_001", result.relevant_chunk_ids)
        self.assertGreater(result.score, 0.7)

    def test_mock_llm_tamil_generation(self):
        response = self.client.generate("tamil translation of pmkisan")
        self.assertIn("பிஎம்-கிசான்", response)
        self.assertIn("[pmkisan_benefits_001]", response)

    def test_prompt_template_rendering(self):
        rendered = render_prompt(
            "answer_generation",
            profile_summary="Farmer with 2 acres in Tamil Nadu",
            context_chunks="[pmkisan_benefits_001] Rs. 6000 per year",
            question="How much do I get?"
        )
        self.assertIn("Tamil Nadu", rendered)
        self.assertIn("[pmkisan_benefits_001]", rendered)
        self.assertIn("How much do I get?", rendered)

    def test_invalid_provider_raises_error(self):
        # Settings validates literals and raises ValidationError / ValueError
        with self.assertRaises(ValueError):
            Settings(LLM_PROVIDER="unsupported_provider")  # type: ignore

    def test_factory_invalid_provider_dispatch(self):
        # In case settings has an invalid provider bypassed or dynamically modified
        settings = Settings(LLM_PROVIDER="mock")
        object.__setattr__(settings, "LLM_PROVIDER", "invalid_choice")
        with self.assertRaises(ValueError):
            get_llm_client(settings)


if __name__ == "__main__":
    unittest.main()
