"""
Configuration module containing Pydantic Settings for VERA.
Manages API keys, model routing, and output directory settings.
"""

from functools import lru_cache
from typing import Any, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # API Keys & Provider Settings
    SEMANTIC_SCHOLAR_API_KEY: str = Field(default="", alias="SEMANTIC_SCHOLAR_API_KEY")
    OPENALEX_API_KEY: str = Field(default="", alias="OPENALEX_API_KEY")
    CROSSREF_API_KEY: str = Field(default="", alias="CROSSREF_API_KEY")
    OPENAI_API_KEY: str = Field(default="", alias="OPENAI_API_KEY")
    ANTHROPIC_API_KEY: str = Field(default="", alias="ANTHROPIC_API_KEY")
    GEMINI_API_KEY: str = Field(default="", alias="GEMINI_API_KEY")

    # DSPy / LLM Settings
    LLM_PROVIDER: str = Field(default="openai", alias="LLM_PROVIDER")
    LLM_MODEL: str = Field(default="gpt-4o-mini", alias="LLM_MODEL")
    LLM_API_KEY: Optional[str] = Field(default=None, alias="LLM_API_KEY")
    LLM_BASE_URL: Optional[str] = Field(default=None, alias="LLM_BASE_URL")
    LLM_TEMPERATURE: float = Field(default=0.2, alias="LLM_TEMPERATURE")

    # Model Router Configuration (Legacy & Embedding compatibility)
    CHEAP_LLM_MODEL: str = "openai/gpt-4o-mini"
    EXPENSIVE_LLM_MODEL: str = "anthropic/claude-3-5-sonnet"
    VERIFICATION_LLM_MODEL: str = "openai/gpt-4o-mini"
    EMBEDDING_MODEL: str = Field(
        default="ollama/mxbai-embed-large", alias="EMBEDDING_MODEL"
    )

    # Execution & Output Settings
    OUTPUT_DIR: str = "outputs"
    LOG_LEVEL: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def apply_runtime_overrides(
    settings_obj: Settings, overrides: dict[str, Any]
) -> Settings:
    cleaned = {
        key: value
        for key, value in overrides.items()
        if value is not None and not (isinstance(value, str) and value.strip() == "")
    }
    return settings_obj.model_copy(update=cleaned)


settings = get_settings()
