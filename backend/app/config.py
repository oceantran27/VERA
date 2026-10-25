from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "ResearchPilot API"
    cors_origins_raw: str = Field(default="http://localhost:3000", alias="CORS_ORIGINS")
    llm_provider: str = Field(default="openai", alias="LLM_PROVIDER")
    llm_model: str = Field(default="gpt-4.1-mini", alias="LLM_MODEL")
    llm_api_key: Optional[str] = Field(default=None, alias="LLM_API_KEY")
    llm_base_url: Optional[str] = Field(default=None, alias="LLM_BASE_URL")
    llm_temperature: float = Field(default=0.2, alias="LLM_TEMPERATURE")
    embedding_backend: str = Field(default="auto", alias="EMBEDDING_BACKEND")
    embedding_model: Optional[str] = Field(default=None, alias="EMBEDDING_MODEL")
    local_embedding_model: str = Field(default="BAAI/bge-small-en-v1.5", alias="LOCAL_EMBEDDING_MODEL")
    semantic_scholar_api_key: Optional[str] = Field(default=None, alias="SEMANTIC_SCHOLAR_API_KEY")
    # DEC-ARCH-13: a small LLM rewrites the question into one normalized query and 2 facet sub-queries
    # for SearchAgent (3 queries per source). It shares LLM_PROVIDER/LLM_API_KEY; a model name containing "/"
    # is used verbatim. The plan is cached by (question, model, prompt version) so benchmark runs are replayable.
    search_planner_enabled: bool = Field(default=True, alias="SEARCH_PLANNER_ENABLED")
    search_planner_model: str = Field(default="gpt-4o-mini", alias="SEARCH_PLANNER_MODEL")
    search_plan_cache_path: Optional[str] = Field(default="data/query_plans.json", alias="SEARCH_PLAN_CACHE_PATH")
    # DEC-ARCH-11: intent-driven outline + per-paper section assignment. An empty OUTLINE_MODEL uses LLM_MODEL.
    # The outline is generated once per (question, paper set, model, prompt version) and cached to a file.
    outline_enabled: bool = Field(default=True, alias="OUTLINE_ENABLED")
    outline_model: str = Field(default="", alias="OUTLINE_MODEL")
    outline_cache_path: Optional[str] = Field(default="data/outlines.json", alias="OUTLINE_CACHE_PATH")
    # P7 coverage grid: at most this many grounded gaps go to the writer, ranked by support (heuristic, no source).
    coverage_gap_limit: int = Field(default=5, alias="COVERAGE_GAP_LIMIT")
    gemini_api_key: Optional[str] = Field(default=None, alias="GEMINI_API_KEY")
    qdrant_url: str = Field(default="http://localhost:6333", alias="QDRANT_URL")
    report_db_path: str = Field(default="data/researchpilot.db", alias="REPORT_DB_PATH")
    pipeline_log_dir: str = Field(default="logs/pipeline_runs", alias="PIPELINE_LOG_DIR")
    scibert_csabstruct_model: str = Field(
        default="typeof/distilbert_base_uncased_csabstruct", alias="SCIBERT_CSABSTRUCT_MODEL"
    )
    # "repo@revision" pins a Hugging Face commit. huyakaz/scibert-ner-scierc has no model card, license
    # or training description (see master plan DEC on P2 checkpoint), so the revision is pinned.
    # Document-level role classifier (Cohan et al. 2019, DEC-MODEL-08), "repo@revision". None keeps the
    # per-sentence checkpoint above until the trained model passes the acceptance criteria.
    scibert_role_document_model: Optional[str] = Field(default=None, alias="SCIBERT_ROLE_DOCUMENT_MODEL")
    scierc_tagger_model: str = Field(
        default="huyakaz/scibert-ner-scierc@bfbbb80f6390b24b515e3d9c546db23973631e05",
        alias="SCIERC_TAGGER_MODEL",
    )
    # P2 input: each sentence is tagged with this many neighbouring sentences on each side as context
    # (0 = sentence alone). See .claude/reviews/p2_span_quality_review.md for the measurement.
    scierc_context_window: int = Field(default=1, alias="SCIERC_CONTEXT_WINDOW")
    # P3 pair judge (DEC-ARCH-04, DEC-ARCH-09): SciCo checkpoint as "repo@revision" or a local path. SciCo is
    # the default; set SCICO_PAIR_MODEL to an empty string to fall back to the LLM two-way entailment judge.
    scico_pair_model: Optional[str] = Field(
        default="allenai/longformer-scico@30022f11e6d9c4231b64d1495f1ff11b973a4c10",
        alias="SCICO_PAIR_MODEL",
    )
    scico_batch_size: int = Field(default=16, alias="SCICO_BATCH_SIZE")
    # Clustering threshold, hierarchy stopping threshold and linkage as published for SciCo (Cattan et al.
    # 2021, appendix B.2: 0.6 / 0.4 chosen on validation, average linkage). DEC-ARCH-09: not re-tuned here.
    concept_same_threshold: float = Field(default=0.6, alias="CONCEPT_SAME_THRESHOLD")
    concept_parent_threshold: float = Field(default=0.4, alias="CONCEPT_PARENT_THRESHOLD")
    concept_linkage: Literal["complete", "average"] = Field(default="average", alias="CONCEPT_LINKAGE")
    encoder_device: str = Field(default="auto", alias="ENCODER_DEVICE")
    encoder_batch_size: int = Field(default=16, alias="ENCODER_BATCH_SIZE")

    @property
    def cors_origins(self) -> list[str]:
        return [item.strip() for item in self.cors_origins_raw.split(",") if item.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def apply_runtime_overrides(settings: Settings, overrides: dict[str, Any]) -> Settings:
    cleaned = {
        key: value
        for key, value in overrides.items()
        if value is not None and not (isinstance(value, str) and value.strip() == "")
    }
    return settings.model_copy(update=cleaned)
