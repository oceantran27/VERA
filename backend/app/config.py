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
    llm_model: str = Field(default="gpt-4o-mini", alias="LLM_MODEL")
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
    # DEC-ARCH-26: one LLM call ranks the top SEARCH_RERANK_PREFILTER papers by cosine and the best N are kept.
    # An empty SEARCH_RERANK_MODEL uses LLM_MODEL. The ranking is cached by (prompt version, model, question, pool).
    search_rerank_enabled: bool = Field(default=True, alias="SEARCH_RERANK_ENABLED")
    search_rerank_model: str = Field(default="", alias="SEARCH_RERANK_MODEL")
    search_rerank_prefilter: int = Field(default=40, alias="SEARCH_RERANK_PREFILTER")
    search_rerank_cache_path: Optional[str] = Field(default="data/search_rerank.json", alias="SEARCH_RERANK_CACHE_PATH")
    # DEC-ARCH-34: cluster outline groups the papers by the communities of their similarity graph
    # and names the groups with one LLM call.
    outline_enabled: bool = Field(default=True, alias="OUTLINE_ENABLED")
    outline_model: str = Field(default="", alias="OUTLINE_MODEL")
    outline_cache_path: Optional[str] = Field(default="data/outlines.json", alias="OUTLINE_CACHE_PATH")
    outline_mode: Literal["cluster"] = Field(default="cluster", alias="OUTLINE_MODE")
    # DEC-ARCH-36: group writer writes one sentence per relation-linked group or per paper.
    writer_mode: Literal["groups"] = Field(default="groups", alias="WRITER_MODE")
    group_plan_model: str = Field(default="", alias="GROUP_PLAN_MODEL")
    group_plan_cache_path: Optional[str] = Field(default="data/group_plans.json", alias="GROUP_PLAN_CACHE_PATH")
    # Refactor plan Step 4b (arm lean-edge): "edges" builds the groups from relation edges inside each cluster.
    group_plan_source: Literal["edges"] = Field(default="edges", alias="GROUP_PLAN_SOURCE")
    edge_plan_cache_path: Optional[str] = Field(default="data/edge_plans.json", alias="EDGE_PLAN_CACHE_PATH")
    # P3 prompt and output (DEC-ARCH-36): "5l-a" (default) = conflict / builds_on / support / alternative with the evidence
    # sentence of each edge; "5l-b" = the same relations without evidence sentences (the writer then gets every sentence of
    # the group's papers); "v2" = the four-relation baseline.
    edge_mode: Literal["v2", "5l-a", "5l-b"] = Field(default="5l-a", alias="EDGE_MODE")
    group_plan_rationale: Literal["before", "none", "after"] = Field(default="before", alias="GROUP_PLAN_RATIONALE")
    writer_sentences_per_paper: int = Field(default=2, alias="WRITER_SENTENCES_PER_PAPER")
    qdrant_url: str = Field(default="http://localhost:6333", alias="QDRANT_URL")
    report_db_path: str = Field(default="data/researchpilot.db", alias="REPORT_DB_PATH")
    pipeline_log_dir: str = Field(default="logs/pipeline_runs", alias="PIPELINE_LOG_DIR")

    @property
    def cors_origins(self) -> list[str]:
        return [item.strip() for item in self.cors_origins_raw.split(",") if item.strip()]

    @property
    def api_keys(self) -> list[str]:
        if not self.llm_api_key:
            return []
        return [item.strip() for item in self.llm_api_key.split(",") if item.strip()]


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
