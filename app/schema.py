"""
Uzhavar (KisanSaathi) - Data Schemas & Models
Strict validation for chunk payloads, farmer profiles, graph state, and API contracts.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, TypedDict
from pydantic import BaseModel, Field, field_validator, model_validator


class SchemeLevel(str, Enum):
    CENTRAL = "central"
    STATE = "state"


class SectionType(str, Enum):
    ELIGIBILITY = "eligibility"
    BENEFITS = "benefits"
    DOCUMENTS = "documents"
    HOW_TO_APPLY = "how_to_apply"
    DEADLINES = "deadlines"
    EXCLUSIONS = "exclusions"


class SeasonType(str, Enum):
    KHARIF = "kharif"
    RABI = "rabi"
    ZAID = "zaid"
    ANY = "any"


class SourceType(str, Enum):
    PORTAL = "portal"
    GUIDELINE_PDF = "guideline_pdf"
    GAZETTE = "gazette"
    PIB = "PIB"


class LanguageType(str, Enum):
    EN = "en"
    TA = "ta"


class ChunkSchema(BaseModel):
    """
    Schema for a single chunk stored in JSONL and Qdrant payload.
    Chunk by SECTION, never by fixed token size. Never split eligibility/exclusion rule.
    Must be prefixed with '[Scheme Name - SECTION TITLE]'.
    """
    chunk_id: str = Field(..., description="Unique chunk identifier")
    scheme_name: str = Field(..., description="Standardized name of the agricultural scheme")
    scheme_level: SchemeLevel = Field(..., description="central or state")
    state: Optional[str] = Field(default="all", description="State name or 'all' for nationwide")
    section: SectionType = Field(..., description="Section category")
    season: SeasonType = Field(default=SeasonType.ANY, description="Applicable farming season")
    valid_from: Optional[str] = Field(None, description="ISO valid-from date (YYYY-MM-DD)")
    valid_to: Optional[str] = Field(None, description="ISO valid-to date (YYYY-MM-DD) or None")
    source_url: str = Field(..., description="Official government source URL")
    source_type: SourceType = Field(..., description="Type of source document")
    fetched_on: str = Field(..., description="ISO date when document was retrieved")
    language: LanguageType = Field(default=LanguageType.EN, description="Language code")
    text: str = Field(..., description="Chunk content text, prefixed with scheme name and section title")

    @field_validator("text")
    @classmethod
    def validate_section_prefix(cls, v: str) -> str:
        clean = v.strip()
        if not clean.startswith("[") or "]" not in clean:
            raise ValueError("Chunk text must be prefixed with '[Scheme Name - SECTION TITLE]'")
        return clean

    @field_validator("valid_from", "valid_to", "fetched_on")
    @classmethod
    def validate_date_format(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        try:
            date.fromisoformat(v)
            return v
        except ValueError:
            raise ValueError(f"Date string must be valid ISO YYYY-MM-DD format, got {v}")


class VerifiedContact(BaseModel):
    """
    Official helpline and office information loaded exclusively from verified data file.
    """
    scheme_name: str
    scheme_level: SchemeLevel
    state: str = "all"
    helpline_numbers: List[str] = Field(default_factory=list)
    office_name: str
    address: str
    email: Optional[str] = None
    official_portal: str


class FarmerProfile(BaseModel):
    """
    In-memory farmer session profile. Session-only, never persisted or logged.
    """
    state: Optional[str] = None
    district: Optional[str] = None
    land_size_acres: Optional[float] = None
    owns_land: Optional[bool] = None
    is_institutional_landholder: Optional[bool] = None
    is_income_tax_payer: Optional[bool] = None
    is_government_employee: Optional[bool] = None
    monthly_pension_over_10k: Optional[bool] = None
    caste_category: Optional[str] = None  # General, OBC, SC, ST
    crop_name: Optional[str] = None
    season: Optional[str] = None
    has_aadhaar: Optional[bool] = None
    has_bank_account: Optional[bool] = None


class EligibilityStatus(str, Enum):
    MET = "met"
    NOT_MET = "not_met"
    UNKNOWN = "unknown"


class EligibilityCheckItem(BaseModel):
    criterion: str
    status: EligibilityStatus
    reason: str


class SourceItem(BaseModel):
    chunk_id: Optional[str] = None
    title: str
    url: str
    updated: str


class ConfidenceLevel(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ChatRequest(BaseModel):
    session_id: str
    message: str
    language: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str
    confidence: ConfidenceLevel
    eligibility: List[EligibilityCheckItem] = Field(default_factory=list)
    sources: List[SourceItem] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    trace: List[str] = Field(default_factory=list)


class SessionProfileResponse(BaseModel):
    session_id: str
    profile: Dict[str, Any] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    jsonl_path: Optional[str] = None
    urls: List[str] = Field(default_factory=list)
    scheme_name: Optional[str] = None
    scheme_level: SchemeLevel = SchemeLevel.CENTRAL
    state: str = "all"


class IngestResponse(BaseModel):
    status: str
    chunks_indexed: int
    collection: str


class GradeResult(BaseModel):
    is_relevant: bool = False
    relevant_chunk_ids: List[str] = Field(default_factory=list)
    score: float = 0.0
    reason: str = ""


class VerificationResult(BaseModel):
    all_supported: bool = False
    supported_sentences: List[str] = Field(default_factory=list)
    unsupported_sentences: List[str] = Field(default_factory=list)
    verified_answer: str = ""


class GraphState(TypedDict, total=False):
    question: str
    session_id: str
    language: str
    profile: Dict[str, Any]
    missing_fields: List[str]
    rewritten_query: str
    chunks: List[Dict[str, Any]]
    graded: bool
    grade_status: str  # good | weak | still_weak | nothing
    grade_score: float
    retries: int
    web_fallback_used: bool
    verify_retries: int
    verified_ok: bool
    answer: str
    confidence: str
    eligibility: List[Dict[str, Any]]
    sources: List[Dict[str, Any]]
    warnings: List[str]
    trace: List[str]
