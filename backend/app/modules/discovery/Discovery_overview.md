# Discovery Module — Overview

> Place this file at `app/modules/discovery/Agent_discovery_overview.md`. Remember to link it from the project overview if the repository uses a module table there.
> Updated: `2026-07-17` — Last updated by: `@codex`

---

## 1. One-Minute Summary (TL;DR)

- **What this module does:** The `discovery` module turns an English research question into up to three sub-queries using LLM structured output, retrieves paper candidates via multi-source retrieval (Semantic Scholar API primary, arXiv API fallback; max 10 papers hard cap per sub-query), deduplicates candidates by normalized canonical DOI, ranks papers via multi-factor scoring, persists discovery run results, and exposes the result for later retrieval. Heuristic query decomposition fallback is disabled; exceptions during decomposition bubble up directly to FastAPI's Global Exception Handler returning HTTP 500/502 error status codes with structured JSON error details.
- **Why it exists / the problem it solves:** It provides the first stage of the VERA pipeline: a stable, repeatable way to go from a research question to a ranked paper list without mixing in synthesis or verification concerns.
- **Status:** 🚧 In progress (MVP in-memory active, database persistence pending)
- **Importance / risk if modified incorrectly:** Core module; mistakes can break the whole literature discovery pipeline, produce duplicate papers, lose provenance, or create API/data-contract drift for downstream layers.

---

## 2. Scope & Responsibilities

- **This module is responsible for:**
  - Validating discovery requests and enforcing the Layer 1 public contract
  - Submitting search queries via multi-source retrieval (Semantic Scholar API primary + arXiv API fallback)
  - Normalizing paper metadata and DOI values (abstract-only level)
  - Deduplicating candidates by canonical DOI in-memory
  - Assigning per-run multi-factor relevance scores (embedding similarity + citation count + recency decay)
  - Logging discovery run results and outputs to console
- **This module is NOT responsible for:**
  - PDF parsing, full-text availability checks, or full-text extraction (deferred to Layer 2)
  - Literature synthesis, comparison tables, or narrative summaries
  - Claim verification, entailment judgment, or conflict detection
  - Client-facing auth/session management
  - Public APIs for internal helper steps such as query decomposition or ranking
  - Treating stored discovery results as a cache source for future runs
- **Dependencies:** `app.core`, `app.shared`, `app.infrastructure.external_apis.arxiv_client`, `app.infrastructure.external_apis.semantic_scholar_client`, `app.infrastructure.llm`, `litellm`, httpx, FastAPI, Pydantic, sentence-transformers
- **Used by:** `app.api.v1_router`, `app.main`, downstream Layer 2 consumers, and any agent that needs Layer 1 discovery results

---

## 3. Location in the Project Structure

```text
app/modules/discovery/
├── router.py
├── service.py
├── repository.py
├── schemas.py
├── exceptions.py
└── components/
    ├── query_decomposer.py
    ├── arxiv_retriever.py
    ├── doi_normalizer.py
    ├── metadata_normalizer.py
    ├── candidate_consolidator.py
    ├── relevance_ranker.py
    └── embedding_provider.py
```

- **Entry-point file or directory:** `app/modules/discovery/router.py` and `app/modules/discovery/service.py`
- **Module-specific configuration file, if any:** None yet; configuration is inherited from `app/config.py` and app-wide settings

---

## 4. Internal Architecture & Patterns

- **Applied patterns:** Service Layer + Strategy/Factory Pattern for Embedding Providers + componentized workflow stages inside a modular monolith
- **Internal flow diagram:**

```text
FastAPI Route
    -> Discovery Service
        -> arXiv Retriever
        -> DOI / Metadata Normalizer
        -> Candidate Consolidator
        -> Relevance Ranker
            -> Embedding Provider Strategy (BGE v1.5 / MPNet)
```

- **Libraries or packages specific to this module:** `sentence-transformers`, `numpy`, `httpx`
- **In-Memory MVP Mode Note:** To accelerate first MVP completion, the database persistence layer (SQLAlchemy Models, Repository, Alembic migrations) is temporarily bypassed. All retrieval consolidation, deduplication, and semantic ranking calculations occur in-memory on RAM, and results are printed directly to the console. Full persistent storage remains on the project roadmap to be implemented post-MVP.

---

## 5. Public API / Interface

> This is the contract exposed to other modules or agents. Do not change it casually.

### REST Endpoints, if any

| Method | Path                                        | Description                              | Auth required   |
| ------ | ------------------------------------------- | ---------------------------------------- | --------------- |
| POST   | `/api/v1/discovery-runs`                    | Create and execute a new discovery run   | Not defined yet |
| GET    | `/api/v1/discovery-runs/{discovery_run_id}` | Retrieve a stored discovery result       | Not defined yet |
| GET    | `/api/v1/papers?doi=...`                    | Retrieve a stored canonical paper by DOI | Not defined yet |

### Functions / Services Exported Externally, for internal modules

```python
class Layer1DiscoveryService:
    async def create_discovery_run(self, request)
    async def get_discovery_run(self, discovery_run_id)
    async def get_paper_by_doi(self, doi)
```

The service is currently scaffold-only. It exists so the module has a stable orchestration boundary before the real workflow is implemented.

### Events Emitted / Consumed, for event-driven systems

| Event    | Type | Payload | Consumers |
| -------- | ---- | ------- | --------- |
| None yet | —    | —       | —         |

This module is currently REST-driven and does not emit or consume event bus messages.

---

## 6. Detailed Data Model

> Document field-level details for the entities owned by this module. This is separate from the high-level ER diagram in the Project Overview.

### Entity: `DiscoveryRunModel`

| Field                  | Type        | Required | Notes                                                          |
| ---------------------- | ----------- | -------- | -------------------------------------------------------------- |
| `id`                   | UUID        | ✅       | Internal database PK                                           |
| `public_id`            | string      | ✅       | External run identifier returned by the API                    |
| `research_question`    | text        | ✅       | Normalized original question                                   |
| `requested_max_papers` | int         | ✅       | Optional request control; defaults to module policy            |
| `status`               | enum/string | ✅       | `PROCESSING`, `COMPLETED`, `COMPLETED_WITH_WARNINGS`, `FAILED` |
| `total_papers`         | int         | ✅       | Final count of ranked papers in this run                       |
| `warning_data`         | jsonb       | ✅       | Client-safe warnings, if any                                   |
| `error_code`           | string      | ⛔       | Set only for failed runs                                       |
| `error_message`        | text        | ⛔       | Client-safe failure message                                    |
| `created_at`           | datetime    | ✅       | Run creation time                                              |
| `completed_at`         | datetime    | ⛔       | Set when run is no longer `PROCESSING`                         |

**Related migration:** pending

### Entity: `DiscoveryQueryModel`

| Field              | Type        | Required | Notes                                                              |
| ------------------ | ----------- | -------- | ------------------------------------------------------------------ |
| `id`               | UUID        | ✅       | Internal DB PK                                                     |
| `discovery_run_id` | UUID        | ✅       | FK → `discovery_runs.id`                                           |
| `query_order`      | smallint    | ✅       | `1` or `2`                                                         |
| `query_text`       | text        | ✅       | Query submitted to arXiv                                           |
| `retrieval_status` | enum/string | ✅       | `PENDING`, `IN_PROGRESS`, `COMPLETED`, `COMPLETED_EMPTY`, `FAILED` |
| `requested_count`  | int         | ✅       | Raw result limit requested from arXiv                              |
| `raw_result_count` | int         | ✅       | Total raw rows returned                                            |
| `retrieved_count`  | int         | ✅       | Accepted/usable candidates                                         |
| `error_code`       | string      | ⛔       | Query-level failure code                                           |
| `error_message`    | text        | ⛔       | Query-level failure message                                        |
| `started_at`       | datetime    | ⛔       | Retrieval start timestamp                                          |
| `completed_at`     | datetime    | ⛔       | Retrieval completion timestamp                                     |
| `created_at`       | datetime    | ✅       | Record creation time                                               |

**Related migration:** pending

### Entity: `PaperModel`

| Field                 | Type        | Required | Notes                                      |
| --------------------- | ----------- | -------- | ------------------------------------------ |
| `doi`                 | text        | ✅       | Canonical paper primary key                |
| `title`               | text        | ✅       | Display title                              |
| `title_normalized`    | text        | ✅       | Whitespace-normalized title                |
| `abstract`            | text        | ⛔       | Normalized abstract, may be null           |
| `published_date`      | date        | ⛔       | Source publication date                    |
| `source_updated_date` | date        | ⛔       | Latest source update date                  |
| `primary_category`    | string      | ⛔       | arXiv primary category                     |
| `categories`          | array[text] | ✅       | All source categories                      |
| `entry_url`           | text        | ⛔       | Source entry URL                           |
| `journal_reference`   | text        | ⛔       | Optional journal ref                       |
| `comment`             | text        | ⛔       | Optional source comment                    |
| `source`              | string      | ✅       | Expected canonical source value is `arxiv` |
| `created_at`          | datetime    | ✅       | First insertion time                       |
| `updated_at`          | datetime    | ✅       | Last metadata update time                  |

**Related migration:** pending

### Entity: `PaperAuthorModel`

| Field          | Type     | Required | Notes                              |
| -------------- | -------- | -------- | ---------------------------------- |
| `paper_doi`    | text     | ✅       | FK → `papers.doi`                  |
| `author_order` | smallint | ✅       | Preserves source order             |
| `author_name`  | text     | ✅       | Display name as returned by source |
| `created_at`   | datetime | ✅       | Insert time                        |

Primary key: `(paper_doi, author_order)`

**Related migration:** pending

### Entity: `PaperRetrievalModel`

| Field                     | Type     | Required | Notes                                  |
| ------------------------- | -------- | -------- | -------------------------------------- |
| `id`                      | UUID     | ✅       | Retrieval event PK                     |
| `discovery_run_id`        | UUID     | ✅       | FK → `discovery_runs.id`               |
| `discovery_query_id`      | UUID     | ✅       | FK → `discovery_queries.id`            |
| `paper_doi`               | text     | ✅       | FK → `papers.doi`                      |
| `source`                  | string   | ✅       | Source name, currently arXiv           |
| `retrieval_mode`          | string   | ✅       | Currently `ARXIV_API`                  |
| `source_rank`             | int      | ✅       | Rank in the external source response   |
| `source_record_reference` | text     | ✅       | External record identifier / reference |
| `query_text_snapshot`     | text     | ✅       | Query used at retrieval time           |
| `retrieved_at`            | datetime | ✅       | Retrieval timestamp                    |

**Related migration:** pending

### Entity: `DiscoveryPaperModel`

| Field                 | Type     | Required | Notes                                |
| --------------------- | -------- | -------- | ------------------------------------ |
| `discovery_run_id`    | UUID     | ✅       | FK → `discovery_runs.id`             |
| `paper_doi`           | text     | ✅       | FK → `papers.doi`                    |
| `rank_position`       | int      | ✅       | Final ranking order in the run       |
| `relevance_score`     | numeric  | ✅       | Final score for this run             |
| `semantic_similarity` | numeric  | ✅       | Semantic component of score          |
| `query_support_score` | numeric  | ✅       | Query coverage bonus                 |
| `score_method`        | string   | ✅       | Immutable method snapshot            |
| `score_model`         | string   | ✅       | Immutable model snapshot             |
| `score_input_basis`   | string   | ✅       | `TITLE_AND_ABSTRACT` or `TITLE_ONLY` |
| `created_at`          | datetime | ✅       | Score creation time                  |

Primary key: `(discovery_run_id, paper_doi)`

**Related migration:** pending

---

## 7. Detailed Business Flows

### Flow: Discovery run creation

1. The client submits an English research question to `POST /api/v1/discovery-runs`.
2. The module validates the request and creates a discovery run record.
3. The LLM-powered query decomposer produces up to 3 scientific search sub-queries using structured output mode.
4. Multi-source retriever fetches candidates for each sub-query (Semantic Scholar API primary + arXiv API fallback; hard cap 10 candidates per sub-query).
5. Retrieved candidates are normalized (abstract-only), deduplicated by canonical DOI, ranked via multi-factor scoring (embedding similarity + citation count + recency decay), and returned as a discovery result.

**Edge cases to handle:**

- Empty or invalid research question → reject before query generation (HTTP 400)
- Query decomposition failure → raises `QueryDecompositionError`, immediately halting execution and handled by Global Exception Handler (returning HTTP 500 / 502 with structured error JSON)
- Retrieval failure across sources → marks run status as `FAILED` or raises `ExternalAPIError`

**Important business rules that must not be violated:**

- Every generated sub-query must be submitted to the multi-source retriever
- A new discovery run must not reuse stored results as its discovery source
- The returned run must preserve provenance and ranking metadata

### Flow: Query generation and retrieval

1. The original research question is passed into the `QueryDecomposer` (LLM-powered via `LiteLLMProvider` using `CHEAP_LLM_MODEL`).
2. The model generates up to 3 derived search sub-queries with `temperature = 0.0` and structured Pydantic output (`sub_queries`, `rationale`).
3. The multi-source retriever sends each sub-query to Semantic Scholar (primary) with fallback to arXiv (if Semantic Scholar fails or returns empty).
4. The module captures source rank, query text, retrieval mode, and timestamps for provenance.

**Edge cases to handle:**

- Multiple sub-queries may return the same paper (deduplicated by canonical DOI)
- Primary source (Semantic Scholar) fails or rate-limits (429) → seamlessly falls back to arXiv API
- A query may complete successfully but return no usable papers

**Important business rules that must not be violated:**

- No more than 3 sub-queries are allowed per decomposition run (clamped at `sub_queries[:3]`)
- Hard cap of 10 candidates max per sub-query
- Queries are internal workflow artifacts; they are not public API endpoints

### Flow: DOI normalization and deduplication

1. Each raw arXiv candidate is normalized into canonical metadata.
2. DOI is normalized and validated.
3. Candidates without a valid DOI are excluded from canonical persistence and final output.
4. Candidates with the same normalized DOI are merged into one canonical paper record.

**Edge cases to handle:**

- DOI may arrive as a URL or prefixed string
- A paper can be returned multiple times across queries
- Optional metadata may be missing in some source rows but present in others

**Important business rules that must not be violated:**

- DOI is the canonical deduplication key
- arXiv IDs must not replace DOI as the canonical identifier
- Non-null metadata should be preserved when merging candidates

### Flow: Ranking and persistence

1. Deduplicated papers are ranked against the original research question using a multi-factor formula combining:
   - **Abstract Semantic Embedding Similarity** ($S_{semantic}$, weight = 0.6)
   - **Citation Count Log-Normalization** ($S_{citation}$, weight = 0.2)
   - **Publication Recency Decay** ($S_{recency}$, weight = 0.2)
2. The module assigns a composite relevance score $S_{final} = 0.6 S_{semantic} + 0.2 S_{citation} + 0.2 S_{recency}$ and ranking order per discovery run.
3. Canonical papers, author records, retrieval provenance, and ranked snapshots are persisted.
4. The completed result is stored so it can be retrieved later without calling arXiv again.

**Edge cases to handle:**

- Papers without abstracts may still be ranked using title-only input
- Ranking scores belong to the current discovery run and may differ across runs
- Empty discovery results are valid if the source returned no usable papers

**Important business rules that must not be violated:**

- Ranking occurs after deduplication
- A completed run must include `completed_at`
- Stored results are for retrieval, not for discovery source reuse

### Flow: Retrieval of previous runs and stored papers

1. A client requests a previous discovery run by `discovery_run_id`.
2. The module reconstructs the stored run, queries, ranked papers, warnings, and error state.
3. A client may also request a canonical paper by DOI.
4. The module returns the persisted paper metadata and author list.

**Edge cases to handle:**

- Missing run ID → return not found
- Missing DOI → return not found

**Important business rules that must not be violated:**

- Retrieval must not trigger a fresh arXiv search
- Paper lookup is a stored read only, not a discovery action

---

## 8. Progress Tracking

### ✅ Completed

- [x] Discovery module scaffold created with router, service, repository, and component placeholders
- [x] Layer 1 DTOs and public routes aligned to the discovery-run contract
- [x] Canonical Layer 1 database models created for run, query, paper, provenance, and ranking storage
- [x] Real discovery workflow implementation - MVP in-memory active (RAM execution)
- [x] Multi-source retrieval integration (Semantic Scholar API primary, arXiv API fallback; max 10 candidates hard cap per sub-query)
- [x] LLM-powered query decomposition (`QueryDecomposer`) using LiteLLM/GPT-5-mini with JSON mode, few-shot prompt engineering (`temperature = 0.0`), and extensible `BaseLLMProvider` architecture
- [x] Global exception handling and strict exception propagation (`QueryDecompositionError`, `ExternalAPIError`) returning HTTP 500/502 error responses
- [x] Abstract-Only Layer 1 scope enforcement (removed full-text / PDF availability checks)
- [x] DOI normalization and metadata normalization logic
- [x] Candidate consolidation / deduplication in-memory logic by canonical DOI
- [x] Multi-factor relevance ranking combining semantic embedding similarity (0.6), citation count log-normalization (0.2), and recency decay (0.2)
- [x] Dev-mode ANSI RED error logging and failure status reporting

### 🚧 In progress

- [ ] Preparation for Layer 2 and Layer 3 integration

### 📋 Planned but not started

- [ ] Database persistence repository methods and discovery-run DB write/read integration (to be implemented post-MVP validation)
- [ ] Layer 1 migrations and DB integration tests

### 🐛 Known Issues / Technical Debt

- Database schemas are defined but temporarily bypassed to allow high-speed MVP testing in-memory on RAM

---

## 9. Testing

- **Available test types:** unit, integration
- **Test location:** `tests/unit/modules/discovery/`
- **Command for running this module's tests:**

```bash
pytest tests/unit/modules/discovery
```

- **Current / target coverage:**
  - Current: route registration, active in-memory discovery endpoint behavior, input validation, multi-source retrieval, LLM query decomposition, multi-factor ranking, and global exception handling
  - Target: complete database integration, migration tests, and repository persistence mapping post-MVP

---

## 10. Module-Specific Conventions

- Module-specific naming conventions, if different from project-wide conventions:
  - Public discovery run IDs are API-facing strings starting with `DR-`
  - Query identifiers in the public contract are `Q1`, `Q2`, `Q3`
  - Canonical paper identity is always normalized DOI
- Module-specific error handling, such as custom exception classes or error codes:
  - Use custom `VeraException` subclasses (`QueryDecompositionError`, `ExternalAPIError`, `LLMExecutionError`)
  - Exceptions during pipeline execution bubble up directly to FastAPI's Global Exception Handler returning HTTP 500 / 502 error responses with structured JSON error details
- Module-specific validation rules:
  - Research question must be a non-empty English string (whitespace-only rejected with HTTP 400)
  - Default `max_papers` is `3`
  - Every generated sub-query must be sent to the multi-source retriever (up to 3 sub-queries)
  - Every retained paper must have a valid DOI (or arXiv fallback DOI)
  - Ranking belongs to the current discovery run, not to the canonical paper record

---

## 11. Notes for AI Agents Working on This Module

- Before making changes, carefully read section 5 (Public API / Interface). Do not change routes, response fields, or identifier semantics without checking the downstream contract.
- When adding a field to the data model, update both the SQLAlchemy model and this overview file.
- Keep discovery logic inside Layer 1. If a change involves PDF parsing, evidence extraction, synthesis, or verification, it belongs in another module (Layer 2 / Layer 3).
- Treat the current scaffold as the intended seam for implementation work: router → service → repository → components → DB models.
- Preserve canonical DOI behavior and per-run provenance. These are core invariants of the module.
- After completing a task, update section 8 (Progress Tracking) and, if needed, the project overview.
- Other special considerations:
  - Multi-source retrieval is active using Semantic Scholar API as primary source and arXiv API as fallback
  - Query decomposition is LLM-powered without heuristic fallback
  - Do not treat stored discovery results as a source for new discovery runs
