# VERA

VERA is an evidence-based scientific literature discovery, synthesis, and citation-grounded report drafting system. Give it a research question and it searches papers, extracts claim-level evidence from abstracts, builds an **Evidence Graph**, and drafts a citation-aware Related Work section.

VERA is a graduation-thesis project developed as a fork of, and on top of, [ResearchPilot](https://arxiv.org/abs/2603.14629) (arXiv:2603.14629): it keeps ResearchPilot's FastAPI + SSE + Next.js architecture and replaces the flat extraction/synthesis stages with an Evidence Graph (`Module-EGS`) to fix citation and synthesis gaps. Contribution = combining published techniques (SciBERT-style encoders, SciCo, NLI judge) and measuring the improvement over the original ResearchPilot (`Baseline-Flat` vs `VERA-Core`); isolating ablations (no-outline, no-graph, random-graph control) are optional, and `Baseline-Outline` is required only if the thesis claims the gain comes from the graph (updated 24/10/2026).

> Single source of truth for plans, decisions, and nomenclature: [`.claude/plans/vera_master_plan.md`](.claude/plans/vera_master_plan.md) and [`.claude/docs/glossary.md`](.claude/docs/glossary.md). Contributor/agent guidance: [`CLAUDE.md`](CLAUDE.md).

## Screenshots

![Home](./assets/home.png)
![Running](./assets/running.png)
![Report overview](./assets/report1.png)
![Report detail](./assets/report2.png)

## Pipeline and status

| Stage | Status | Notes |
|---|---|---|
| `P0a_Search` | 🟢 Implemented | LLM query planner (1 normalized + 2 sub-queries), Semantic Scholar + arXiv restricted to Computer Science, deduplication, top-10 by abstract cosine, partial-failure tolerant |
| `P0b_CitationLinks` | 🔵 Spec only | Frozen to appendix |
| `P1_SentenceRoles` | 🟢 Implemented | Sentence splitter + CSAbstruct 5-class roles (pretrained encoder) |
| `P2_EntitySpans` | 🟢 Implemented | SciERC token NER, exact-offset spans, span cleaning |
| `P3_ConceptHierarchy` | 🟡 In progress | SciCo DAG replacing the v1 concept alignment agent |
| `P6_ThematicClustering` | 🟡 In progress | Intent-driven outline + per-paper section assignment coded (`outline.py`, full mode only, saved in the report); the sectioned writer that will use it is specified in the plan |
| `P7_CoverageGrid`, `P9` | 🔵 Spec only | Method × task coverage grid (grounded research gaps), graph reasoning |
| `P5` | 🔵 Spec only (Optional) | Scope filtering; only if over-general concepts make the grid noisy |
| `P7_ComparabilityMatrix` | 🟣 Frozen | Task × metric matrix (frozen 18/10/2026) |
| `P10_GraphWriter` | 🟠 v1 running / 🔵 spec | v1 `WriterAgent` is live; a sectioned writer (one paragraph per outline section, cites only that section's papers) is planned |
| `P8_ClaimRelation` | 🟣 Frozen POC | Kept as appendix proof of concept |
| Citation verification | 🟢 Implemented | Post-hoc NLI judge, offline evaluation |

Status legend and full detail: [`vera_master_plan.md §4.2`](.claude/plans/vera_master_plan.md). Extraction guarantees a provenance invariant: every claim and entity is an exact verbatim substring of the source abstract (`abstract[start:end] == mention.text`).

## Stack

- Backend: FastAPI, DSPy, PyTorch + Transformers (encoders), Python 3.11+
- Frontend: Next.js (App Router), React 19, Tailwind CSS v4
- Vector store: Qdrant · Persistence: SQLite
- Embeddings: provider-hosted (LiteLLM) or local `BAAI/bge-small-en-v1.5`

## Quickstart

### Docker Compose

```bash
cp backend/.env.example backend/.env
make up
```

Frontend: <http://localhost:3000> · Backend docs: <http://localhost:8000/docs>. Without `make`: `docker compose up --build`.

### Local development

Backend:

```bash
cd backend
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
uvicorn app.main:app --reload
```

Frontend:

```bash
cd frontend
npm install
npm run dev
```

Qdrant:

```bash
docker run -p 6333:6333 qdrant/qdrant:v1.13.4
```

## Configuration

The backend reads `backend/.env`:

```env
LLM_PROVIDER=openai
LLM_MODEL=gpt-4.1-mini
LLM_API_KEY=your_key_here
LLM_BASE_URL=
EMBEDDING_BACKEND=auto
EMBEDDING_MODEL=
LOCAL_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
SCIBERT_CSABSTRUCT_MODEL=typeof/distilbert_base_uncased_csabstruct
SCIERC_TAGGER_MODEL=huyakaz/scibert-ner-scierc@bfbbb80f6390b24b515e3d9c546db23973631e05
SCIERC_CONTEXT_WINDOW=1
SCIBERT_ROLE_DOCUMENT_MODEL=
ENCODER_DEVICE=auto
ENCODER_BATCH_SIZE=16
SEMANTIC_SCHOLAR_API_KEY=
SEARCH_PLANNER_MODEL=gpt-4o-mini
OUTLINE_ENABLED=true
OUTLINE_MODEL=
QDRANT_URL=http://localhost:6333
REPORT_DB_PATH=data/researchpilot.db
CORS_ORIGINS=http://localhost:3000
```

- One LLM API key is required (OpenAI, Anthropic, Groq, OpenRouter, or an OpenAI-compatible base URL).
- `SEMANTIC_SCHOLAR_API_KEY` is optional but recommended; arXiv needs no key.
- `SEARCH_PLANNER_MODEL` rewrites the question into search queries; an empty `OUTLINE_MODEL` uses `LLM_MODEL` for the outline. Plans and outlines are cached under `data/`.
- The full list of variables (`SEARCH_PLANNER_ENABLED`, `SCICO_PAIR_MODEL`, `LLM_TEMPERATURE`, `GEMINI_API_KEY`, `PIPELINE_LOG_DIR`, ...) is in `backend/.env.example` and `backend/app/config.py`.
- Embedding modes: `auto` (remote if configured, else local), `remote`, `local`.
- Encoder checkpoints are pretrained and pinned via `repo@revision`; `SCIBERT_ROLE_DOCUMENT_MODEL` is empty by default (per-sentence roles). The first run downloads models.

## API

- `POST /research` — body `{question, runtime?}`; streams SSE events `queued`, `agent_started`, `agent_progress`, `agent_completed`, `done`, `error`
- `GET /report/{id}` — saved report JSON
- `GET /reports` — recent report summaries
- `GET /reports/search?query=...` — semantic search over past reports (keyword fallback if Qdrant is unavailable)
- `GET /config`, `GET /health`

## Testing

```bash
cd backend && python -m pytest      # collection takes about a minute
cd frontend && npm test
```

`make test` runs both (the Makefile assumes `python3` and `/tmp`; on Windows run the commands above). Offline evaluation scripts (`backend/eval_report.py`, `backend/run_benchmark_pipeline.py`) are not part of the request path.

## Troubleshooting

- `POST /research` fails immediately: check `LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY` in `backend/.env`.
- Qdrant errors: make sure Qdrant is running at `QDRANT_URL`.
- Slow first run: encoder and embedding models are downloaded on first use.
- SSE stuck behind a proxy: reverse proxies must allow streaming and avoid buffering.

## Project layout

```text
vera/
  backend/        app/ (services, evaluation, utils), scripts/, tests/
  frontend/       app/, tests/
  assets/         README screenshots
  data/           local data (e.g. related_work_papers/, git-ignored)
  .claude/        plans, docs, reviews, rules, skills
  docker-compose.yml, Makefile, CLAUDE.md, LICENSE
```

## Acknowledgements

Built on [ResearchPilot](https://arxiv.org/abs/2603.14629). Licensed under MIT (see `LICENSE`).
