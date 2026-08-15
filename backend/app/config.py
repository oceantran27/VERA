"""
Configuration module containing Pydantic Settings for the application.
Manages API keys, DB URL, vector store config, and LLM model selections for cheap/expensive tasks.
"""
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # API Keys & URLs
    SEMANTIC_SCHOLAR_API_KEY: str = ""
    OPENALEX_API_KEY: str = ""
    CROSSREF_API_KEY: str = ""
    GROBID_SERVER_URL: str = "http://localhost:8070"

    # Database Configuration
    DATABASE_URL: str = "postgresql+psycopg2://user:password@localhost:5432/vera_db"

    # Vector Store Configuration
    VECTOR_STORE_TYPE: str = "qdrant"
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: str = ""

    # LLM Settings
    OPENAI_API_KEY: str = ""
    ANTHROPIC_API_KEY: str = ""
    GEMINI_API_KEY: str = ""

    # Model Router Config (Cheap vs. Expensive LLMs)
    # Layer 1 / Simple tasks (Query decomposer, simple filtering)
    CHEAP_LLM_MODEL: str = "openai/gpt-4o-mini"
    # Layer 2 / Layer 3 / Reasoning tasks (Synthesis, Entailment judging)
    EXPENSIVE_LLM_MODEL: str = "anthropic/claude-3-5-sonnet"
    # Layer 3 Verification LLM model (gpt-4o-mini)
    VERIFICATION_LLM_MODEL: str = "openai/gpt-4o-mini"
    # Embedding Model Config (mxbai-embed-large-v1)
    EMBEDDING_MODEL: str = "ollama/mxbai-embed-large"

    # Application settings
    LOG_LEVEL: str = "INFO"
    CORS_ORIGINS: List[str] = ["*"]


settings = Settings()
