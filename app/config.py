"""
Uzhavar (KisanSaathi) - Configuration Management
Loads typed configuration from environment variables and .env with safe defaults.
Supports pydantic-settings when installed, with seamless built-in fallback to pydantic.BaseModel.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional, Any, Dict
from pydantic import BaseModel, Field

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict
    _HAS_PYDANTIC_SETTINGS = True
except ImportError:
    _HAS_PYDANTIC_SETTINGS = False
    SettingsConfigDict = dict


def _load_dotenv_file(env_path: Path) -> None:
    """Helper to populate os.environ from .env file if not already set."""
    if not env_path.exists():
        return
    try:
        content = env_path.read_text(encoding="utf-8")
        for line in content.splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip("'\"")
            if key and key not in os.environ:
                os.environ[key] = val
    except Exception:
        pass


if _HAS_PYDANTIC_SETTINGS:
    class SettingsBase(BaseSettings):
        model_config = SettingsConfigDict(
            env_file=".env",
            env_file_encoding="utf-8",
            extra="ignore"
        )
else:
    class SettingsBase(BaseModel):  # type: ignore[no-redef]
        def __init__(self, **data: Any):
            env_path = Path(".env")
            _load_dotenv_file(env_path)
            values: Dict[str, Any] = {}
            fields = self.__class__.model_fields
            for field_name in fields:
                if field_name in data:
                    values[field_name] = data[field_name]
                elif field_name in os.environ:
                    raw_val = os.environ[field_name]
                    field_info = fields[field_name]
                    target_type = field_info.annotation
                    if target_type is bool or "bool" in str(target_type).lower():
                        values[field_name] = raw_val.lower() in ("true", "1", "yes")
                    elif target_type is int or "int" in str(target_type).lower():
                        values[field_name] = int(raw_val)
                    elif target_type is float or "float" in str(target_type).lower():
                        values[field_name] = float(raw_val)
                    elif target_type is Path or "Path" in str(target_type):
                        values[field_name] = Path(raw_val)
                    else:
                        values[field_name] = raw_val
            super().__init__(**values)


class Settings(SettingsBase):
    """
    Central application settings.
    """
    # Base Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = Path(__file__).resolve().parent.parent / "data"
    PROCESSED_DATA_DIR: Path = Path(__file__).resolve().parent.parent / "data" / "processed"
    RAW_DATA_DIR: Path = Path(__file__).resolve().parent.parent / "data" / "raw"
    VERIFIED_CONTACTS_PATH: Path = Path(__file__).resolve().parent.parent / "data" / "verified_contacts.json"
    SAMPLE_CHUNKS_PATH: Path = Path(__file__).resolve().parent.parent / "data" / "processed" / "sample_chunks.jsonl"
    PROMPTS_DIR: Path = Path(__file__).resolve().parent / "prompts"
    ADMIN_API_TOKEN: Optional[str] = None

    # LLM Configuration
    LLM_PROVIDER: Literal["mock", "gemini", "openai", "ollama"] = "mock"
    LLM_MODEL: str = "gemini-1.5-flash"
    LLM_API_KEY: Optional[str] = None
    LLM_BASE_URL: Optional[str] = None
    LLM_TEMPERATURE: float = 0.0

    # Qdrant Vector DB
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    QDRANT_COLLECTION: str = "uzhavar_chunks"
    QDRANT_IN_MEMORY: bool = False

    # Embeddings & Cross-Encoder Reranker
    EMBEDDING_MODEL: str = "BAAI/bge-m3"
    RERANKER_MODEL: str = "BAAI/bge-reranker-large"
    EMBEDDING_DEVICE: str = "cpu"

    # Retrieval & RRF Hyperparameters
    RETRIEVAL_TOP_K: int = 10
    RERANK_TOP_K: int = 4
    RRF_K: int = 60

    # Self-Aware Graph Thresholds
    GRADE_THRESHOLD: float = 0.7
    MAX_RETRIES: int = 2
    STALE_SOURCE_THRESHOLD_DAYS: int = 730  # 2 years

    # Service Disclaimer
    DISCLAIMER: str = (
        "Information may change. Verify with your local agriculture office "
        "or the official portal."
    )


# Singleton instance
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Return cached settings instance or create a new one."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
