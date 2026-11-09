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
    # DEC-ARCH-32: paragraph outline from one LLM call (sub-question and papers per paragraph). An empty OUTLINE_MODEL
    # uses LLM_MODEL. The outline is cached to a file by (prompt version, model, question, paper set, outline input).
    outline_enabled: bool = Field(default=True, alias="OUTLINE_ENABLED")
    outline_model: str = Field(default="", alias="OUTLINE_MODEL")
    outline_cache_path: Optional[str] = Field(default="data/outlines.json", alias="OUTLINE_CACHE_PATH")
    # Refactor plan (.claude/docs/refactor.md): "cluster" groups the papers by the communities of their similarity graph
    # and names the groups with one LLM call, instead of the LLM outline ("llm", the default until the plan's Gate 2).
    outline_mode: Literal["llm", "cluster"] = Field(default="llm", alias="OUTLINE_MODE")
    # DEC-EVAL-21 arm A3-g: "groups" plans one sentence per group of papers (one LLM call over the sentence units) and
    # writes them in a second call, instead of the per-section writer. An empty GROUP_PLAN_MODEL uses LLM_MODEL.
    writer_mode: Literal["sections", "groups"] = Field(default="sections", alias="WRITER_MODE")
    group_plan_model: str = Field(default="", alias="GROUP_PLAN_MODEL")
    group_plan_cache_path: Optional[str] = Field(default="data/group_plans.json", alias="GROUP_PLAN_CACHE_PATH")
    # Refactor plan Step 4b (arm lean-edge): "edges" builds the groups of the group-plan writer from relation edges
    # inside each outline section (one LLM call per section, app/services/edge_plan.py) instead of one planning call.
    group_plan_source: Literal["llm", "edges"] = Field(default="llm", alias="GROUP_PLAN_SOURCE")
    edge_plan_cache_path: Optional[str] = Field(default="data/edge_plans.json", alias="EDGE_PLAN_CACHE_PATH")
    # Rationale ablation (scripts/rationale_ablation.py): where the planner writes its one-to-two sentence `rationale`
    # in each group: "before" kind/point (default, the shipped prompt), "after" unit_ids, or "none" (no rationale).
    group_plan_rationale: Literal["before", "none", "after"] = Field(default="before", alias="GROUP_PLAN_RATIONALE")
    # DEC-ARCH-20: LLM rewrite of an abstract into sentence units. An empty UNITS_MODEL uses LLM_MODEL.
    units_model: str = Field(default="", alias="UNITS_MODEL")
    # DEC-ARCH-23: LLM roles over sentence units. An empty ROLES_MODEL uses LLM_MODEL.
    roles_model: str = Field(default="", alias="ROLES_MODEL")
    # DEC-ARCH-23: LLM mentions over sentence units. An empty MENTIONS_MODEL uses LLM_MODEL.
    mentions_model: str = Field(default="", alias="MENTIONS_MODEL")
    # DEC-ARCH-24: P3 LLM concept graph over sentence units (concept_graph.py). An empty CONCEPTS_MODEL uses LLM_MODEL.
    concepts_model: str = Field(default="", alias="CONCEPTS_MODEL")
    concepts_cache_path: Optional[str] = Field(default="data/concept_graph.json", alias="CONCEPTS_CACHE_PATH")
    # DEC-ARCH-28: mentions per concept-graph call; later blocks see the concepts built so far. 0 (default) sends all
    # mentions of a type in one call: a first A/B on 3 questions showed no benefit of blocks of 100 (taken from SPARROW's
    # block size, no source for scientific mentions), see evidence.md.
    concepts_block_size: int = Field(default=0, alias="CONCEPTS_BLOCK_SIZE")
    # DEC-ARCH-29: code gives one id to mentions with the same normalized wording or an abbreviation and its expansion
    # before the LLM clusters them. On by default since 2026-11-04 (design.md section 3.2a, evidence.md section 3.10).
    concepts_pregroup: bool = Field(default=True, alias="CONCEPTS_PREGROUP")
    # DEC-ARCH-30: two-step concept graph. Step 1 clusters mentions of one meaning in small blocks (no parents), step 2
    # links the concept names to parents. On by default since 2026-11-04 (design.md section 3, item 3b).
    concepts_two_step: bool = Field(default=True, alias="CONCEPTS_TWO_STEP")
    # DEC-ARCH-31: one LLM judgement over the distinct Method/Task strings of all papers before P3 (mention_admission.py):
    # rejects non-concepts, marks broad families, fixes the type. On by default since 2026-11-04.
    mentions_admission: bool = Field(default=True, alias="MENTIONS_ADMISSION")
    mentions_admission_model: str = Field(default="", alias="MENTIONS_ADMISSION_MODEL")  # empty = MENTIONS_MODEL
    mentions_admission_reason: bool = Field(default=True, alias="MENTIONS_ADMISSION_REASON")  # false = judge answers without the `reason` key (DEC-EVAL-23)
    # P7 coverage grid: at most this many grounded gaps go to the writer, ranked by support (heuristic, no source).
    coverage_gap_limit: int = Field(default=5, alias="COVERAGE_GAP_LIMIT")
    # Group-plan writer (WRITER_MODE=groups): at most this many groups per paper (heuristic, no source). The sectioned
    # writer has no sentence cap (DEC-ARCH-32).
    writer_sentences_per_paper: int = Field(default=2, alias="WRITER_SENTENCES_PER_PAPER")
    # DEC-ARCH-18: WRITER_EVIDENCE=abstracts gives the Baseline-Outline arm: same outline, raw abstracts only.
    writer_evidence: Literal["units", "abstracts"] = Field(default="units", alias="WRITER_EVIDENCE")
    # DEC-ARCH-32: the sectioned writer also receives the outline planner's note of each paper (arm vera-notes).
    writer_paper_notes: bool = Field(default=False, alias="WRITER_PAPER_NOTES")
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
