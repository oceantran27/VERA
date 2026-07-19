# VERA Backend — Project Overview

> This file is the project's high-level "brain" for AI agents. Place it at the repository root. Suggested names: `PROJECT_OVERVIEW.md` or `.agent/PROJECT_OVERVIEW.md`.
> Updated: `2026-07-17` — Last updated by: `@codex`

---

## 1. One-Minute Summary (TL;DR)

- **What this project does:** VERA Backend is a FastAPI-based backend for evidence-grounded scientific claim verification and literature review support. It coordinates paper discovery, paper processing, and verification workflows across a modular 3-layer architecture.
- **Who it is for:** Internal agents and developers building the pipeline, plus downstream systems that consume paper metadata, ranked discovery results, and verification outputs.
- **Current status:** `Major refactor in progress`
- **The most important thing the agent must remember:** Treat the backend as a modular monolith. Preserve layer boundaries and do not let one layer quietly absorb responsibilities that belong to another.

---

## 2. Goals & Problem Statement

- **Problem:** Scientific evidence workflows need a structured way to move from a research question to candidate papers, then to synthesis and verification, without mixing retrieval logic, full-text processing, and claim checking in one ad hoc flow.
- **Solution:** This backend separates the pipeline into Layer 1 Discovery, Layer 2 Synthesis, and Layer 3 Verification, with shared infrastructure and common data contracts in between.
- **Out of scope:** This project is not a general-purpose search engine, not a citation manager, and not a multi-tenant product platform. It should not grow new cross-cutting responsibilities unless the layer specs explicitly require them.
- **Primary target users/personas:**
  - Internal AI agents that need repository context before coding
  - Backend developers maintaining the scientific workflow
  - Downstream pipeline consumers that rely on stable API contracts and persisted outputs

---

## 3. Tech Stack

| Layer | Technology | Version | Notes |
|---|---|---|---|
| Frontend | None in this repository | — | Backend-only project |
| Backend | FastAPI | `^0.110.0` | Main API framework |
| Database | PostgreSQL | via SQLAlchemy | Canonical persistence layer |
| Cache / Queue | None established | — | No queue or cache dependency is part of the current baseline |
| Auth | None established | — | No auth layer is defined in the current backend scaffold |
| Infrastructure / Hosting | Local development + environment-based config | — | Configured via `.env` / `Settings` |
| CI/CD | Not defined in repo | — | No repo-local pipeline contract yet |
| Testing | Pytest | `^8.0.0` | Unit/integration test scaffolding |
| Monitoring / Logging | App logging + FastAPI error handling | — | Logging exists; observability is minimal |

**Package manager:** `poetry`  
**Required language and version:** Python `^3.10`  
**Style / lint conventions:** Black, Isort, Mypy are present in dev dependencies; follow existing Python formatting and type-hint patterns.

---

## 4. High-Level Architecture

The backend is a modular monolith with three logical layers:

- Layer 1: Discovery
- Layer 2: Synthesis
- Layer 3: Verification

Shared support code lives under `app/core`, `app/db`, `app/infrastructure`, and `app/shared`.

```text
Client / Internal Agent
        |
        v
    FastAPI App
        |
        +--> Layer 1: Discovery -----> paper candidates / ranked discovery result
        |
        +--> Layer 2: Synthesis -----> full-text processing / structured outputs
        |
        +--> Layer 3: Verification --> claim/evidence analysis / verdicts
        |
        +--> Shared Core, DB Models, Infrastructure Clients
```

- **Architecture style:** Modular monolith
- **Main patterns:** Service layer, repository boundary, component-based workflow orchestration
- **Communication between services:** REST within the API surface; internal Python calls between modules/components
- **Important architectural decisions (brief ADRs):**
  - Keep major workflows in one backend service for easier development and fewer moving parts.
  - Maintain separate layer contracts so discovery, synthesis, and verification can evolve independently.
  - Use persisted domain data and structured DTOs so downstream layers can re-read results without recomputing everything.

---

## 5. Project Directory Structure

```text
backend/
├── app/
│   ├── api/                 # API router composition
│   ├── core/                # dependency injection, exceptions, logging, middleware
│   ├── db/                  # SQLAlchemy base and models
│   ├── infrastructure/      # external API clients, LLM, parsing, vector store, cache
│   ├── modules/             # discovery, synthesis, verification modules
│   ├── orchestration/       # pipeline-level coordination
│   ├── shared/              # shared enums and schemas
│   ├── config.py            # application settings
│   └── main.py              # FastAPI entrypoint
├── alembic/                 # migrations
├── evaluation/              # evaluation assets / experiments
├── scripts/                 # operational scripts
├── tests/                   # unit and integration tests
├── README.md
├── AGENTS.md
├── PROJECT_OVERVIEW.template.md
└── MODULE_OVERVIEW.template.md
```

**File and folder naming conventions:** Python package/module naming is mostly `snake_case`; keep new module files and folders consistent with existing `app/modules/*` and `app/db/models/*` layout.  
**Files or folders that must NOT be edited manually / are auto-generated:** migration outputs under `alembic/versions` should be treated carefully; generated caches such as `__pycache__` should not be edited manually.

---

## 6. Main Modules / Domains

> Each module should have its own detailed file based on Template 2. Link those files here when they exist.

| Module | Short description | Status | Detailed link |
|---|---|---|---|
| `discovery` | Paper discovery, query generation, retrieval, ranking, and discovery-run persistence | 🚧 In progress (MVP in-memory active, database persistence pending) | — |
| `synthesis` | Full-text parsing, structured extraction, clustering, and synthesis output generation | 🚧 In progress | — |
| `verification` | Claim segmentation, evidence retrieval, entailment, conflict detection, and explanation generation | 🚧 In progress | — |
| `orchestration` | Cross-layer pipeline coordination and run-state handling | 🚧 In progress | — |
| `shared` | Shared enums, schemas, and cross-module contracts | ✅ Done | — |
| `core` | App-wide dependencies, exceptions, middleware, and logging | ✅ Done | — |
| `db` | SQLAlchemy base and canonical persistence models | 🚧 In progress | — |
| `infrastructure` | External integrations such as arXiv, OpenAlex, Semantic Scholar, LLMs, parsing, and vector store clients | 🚧 In progress | — |

---

## 7. Core Data Flows

> List the 2–5 most important end-to-end business flows across the system, rather than flows limited to a single module.

### Flow: Paper discovery from research question

```text
Research question -> API request -> validate input -> generate queries
-> retrieve candidate papers -> normalize and persist metadata
-> deduplicate / rank -> return discovery run
```

- **Entry point:** `POST /api/v1/discovery-runs`
- **Related modules:** `discovery`, `shared`, `db`, `infrastructure`
- **Related data models:** discovery run, discovery query, paper, paper retrieval, discovery paper

### Flow: Retrieve a previous discovery result

```text
Client -> GET discovery run by id -> read persisted run / queries / ranked papers
-> return stored result
```

- **Entry point:** `GET /api/v1/discovery-runs/{discovery_run_id}`
- **Related modules:** `discovery`, `db`
- **Related data models:** discovery run, discovery query, discovery paper, paper retrieval

### Flow: Stored paper lookup by DOI

```text
Client -> GET paper by DOI -> lookup canonical paper record -> return metadata
```

- **Entry point:** `GET /api/v1/papers?doi=...`
- **Related modules:** `discovery`, `db`
- **Related data models:** paper, paper author

### Flow: Discovery-to-synthesis handoff

```text
Layer 1 ranked papers -> Layer 2 reads metadata / PDFs -> structured extraction and synthesis
```

- **Entry point:** downstream pipeline contract
- **Related modules:** `discovery`, `synthesis`, `orchestration`
- **Related data models:** paper metadata, ranked paper list, extracted passages

### Flow: Claim verification

```text
Claim input -> Layer 3 breaks claim into evidence tasks -> retrieves evidence -> judges support/refute
```

- **Entry point:** verification API / pipeline entry
- **Related modules:** `verification`, `infrastructure`, `db`
- **Related data models:** claims, passages, evidence, verdicts

---

## 8. High-Level Data / Domain Model

The project centers around scientific papers and workflow runs that move through the pipeline.

```text
DiscoveryRun (1) ── (N) DiscoveryQuery
DiscoveryQuery (1) ── (N) PaperRetrieval ── (1) Paper
Paper (1) ── (N) PaperAuthor
DiscoveryRun (1) ── (N) DiscoveryPaper ── (1) Paper

Paper metadata can later feed synthesis and verification workflows.
```

| Entity | Description | Owning module |
|---|---|---|
| DiscoveryRun | One execution of a paper discovery workflow | discovery |
| DiscoveryQuery | One generated query inside a discovery run | discovery |
| Paper | Canonical paper metadata stored by normalized identifier | discovery / db |
| PaperAuthor | Ordered author display names for a paper | discovery / db |
| PaperRetrieval | Provenance for which query returned which paper | discovery / db |
| DiscoveryPaper | Ranked paper snapshot for a specific discovery run | discovery / db |
| Claim / Evidence entities | Verification-stage domain objects for evidence checking | verification |
| Extraction / Synthesis entities | Full-text and summary outputs for downstream analysis | synthesis |

---

## 9. Progress Tracking

### ✅ Completed
- [x] Core app skeleton and modular backend layout
- [x] Initial Layer 1 contract refactor and discovery scaffolding
- [x] Basic test scaffolding for route and metadata registration
- [x] Layer 1 discovery implementation - MVP in-memory workflow (real arXiv API, metadata/DOI normalizer, consolidation, BGE-v1.5 and MPNet Strategy pattern semantic relevance ranking, dev-mode RED error logging)

### 🚧 In progress
- [ ] Layer 2 synthesis and Layer 3 verification module planning

### 📋 Planned but not started
- [ ] Module-specific overview files for `synthesis`, `verification`, and `orchestration`
- [ ] Detailed layer specs and implementation plans for each layer
- [ ] Full database persistence migration and integration work for the Layer 1 persistence flow (PostgreSQL / repository mapping post-MVP)

### ❌ Considered but intentionally not implemented
- [ ] Collapse the 3-layer design into one flat workflow — reason: the project depends on clear layer boundaries for maintainability and future expansion
- [ ] Add client-facing complexity control across every stage — reason: the first version should keep the public contracts minimal and stable

---

## 10. General Conventions & Constraints

- **Coding conventions:** Prefer small service/repository/component boundaries, Python type hints, and explicit Pydantic or SQLAlchemy models for public contracts and persisted entities.
- **Git workflow:** Use descriptive feature branches and avoid rewriting unrelated user changes. Do not revert or overwrite work you did not create.
- **Security:** Never commit secrets, API keys, credentials, or raw sensitive provider responses. Keep warning/error messages client-safe.
- **Performance constraints:** Favor simple, predictable pipeline execution first; do not optimize prematurely by merging responsibilities across layers.
- **Common pitfalls / lessons learned:** The discovery layer already had legacy multi-source and cache-oriented code paths; future work should respect the new monolith contract and avoid reintroducing hidden retrieval branches.

---

## 11. Environments & Operations

| Environment | URL | Notes |
|---|---|---|
| Local | `http://127.0.0.1:8000` | Start with `uvicorn app.main:app --reload` |
| Staging | Not defined | Not present in repo |
| Production | Not defined | Not present in repo |

**Commands for running the project locally:**

```bash
# setup
poetry install

# run development server
uvicorn app.main:app --reload

# run tests
pytest

# build
# no dedicated build step is defined for this backend repository
```

---

## 12. Related Documentation

- Design / Figma: not defined in repo
- API docs (Swagger / Postman): FastAPI auto-generated OpenAPI docs at runtime
- Product specification / PRD:
  - `README.md`
  - `AGENTS.md`
  - `PROJECT_OVERVIEW.template.md`
  - `MODULE_OVERVIEW.template.md`
- Related repositories, if this is a multi-repo project: not defined

---

## 13. Notes for AI Agents

> Provide specific behavioral instructions for agents working on this project.

- Before modifying code, **always read** the repository overview plus the relevant module overview if it exists.
- When adding a new module, **create** a module overview file using Template 2 and update section 6 in this file.
- Treat Layer 1, Layer 2, and Layer 3 as separate responsibilities even though they live in one backend repository.
- Prefer the simplest implementation that matches the current spec; do not expand scope into adjacent workflows without explicit direction.
- If a change affects public API shape, persisted entities, or layer boundaries, document it in the appropriate overview file before or alongside the code change.
- After completing a major task, update section 9 (Progress Tracking).
