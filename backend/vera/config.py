"""
Configuration module containing Pydantic Settings for VERA.
Manages API keys, model routing, and output directory settings.
"""

from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # API Keys
    SEMANTIC_SCHOLAR_API_KEY: str = ""
    OPENALEX_API_KEY: str = ""
    CROSSREF_API_KEY: str = ""
    OPENAI_API_KEY: str = ""
    ANTHROPIC_API_KEY: str = ""
    GEMINI_API_KEY: str = ""

    # Model Router Configuration
    # Layer 1 / Simple tasks (Query decomposition, fast extraction)
    CHEAP_LLM_MODEL: str = "openai/gpt-4o-mini"
    # Layer 2 / Layer 3 / Reasoning tasks (Synthesis, Entailment judging)
    EXPENSIVE_LLM_MODEL: str = "anthropic/claude-3-5-sonnet"
    # Layer 3 Verification LLM model
    VERIFICATION_LLM_MODEL: str = "openai/gpt-4o-mini"
    # Embedding Model Config
    EMBEDDING_MODEL: str = "ollama/mxbai-embed-large"

    # Execution & Output Settings
    OUTPUT_DIR: str = "outputs"
    LOG_LEVEL: str = "INFO"


settings = Settings()
