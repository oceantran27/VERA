# VERA

VERA is an evidence-based scientific literature discovery, synthesis, and citation-grounded report drafting system. Give it a research question and it searches papers, groups them into outline sections with a paper-similarity graph, finds relation edges between the papers of each section, and drafts a citation-aware literature-review section whose sentences trace back to original abstract sentences.

VERA is a graduation-thesis project developed as a fork of, and on top of, [ResearchPilot](https://arxiv.org/abs/2603.14629) (arXiv:2603.14629): it keeps ResearchPilot's FastAPI + SSE + Next.js architecture and replaces the flat extraction/synthesis stages with a two-tier paper graph (`Module-EGS`, main pipeline `lean-edge`) to fix citation and synthesis gaps. Contribution = combining published techniques (embedding clusters, GRASP/SurveyGraph-style relation edges, group-wise sentence writing with a trace to the original sentence) and measuring it on OARelatedWork against the earlier full pipeline `vera-core` and the human text.

> Plans, decisions and nomenclature: [`.claude/docs/plan.md`](.claude/docs/plan.md) and [`.claude/docs/glossary.md`](.claude/docs/glossary.md). Contributor/agent guidance: [`CLAUDE.md`](CLAUDE.md).

## Screenshots

![Home](./assets/home.png)
![Running](./assets/running.png)
![Report overview](./assets/report1.png)
![Report detail](./assets/report2.png)

## Pipeline

Main pipeline `lean-edge`: search (`P0a`) → original sentences as evidence units (`L1`) → cluster outline: local embeddings, nearest-neighbour graph, Louvain, one naming call (`L2`) → relation edges inside each cluster, one call per cluster (`L3`) → group writer, one sentence per group of papers (`L4`), with an automated structural and multi-source synthesis evaluation and a blind hand-read of support. It is run through `backend/run_benchmark_pipeline.py --arm lean-edge`; `POST /research` still runs the earlier `full` pipeline (sentence units, roles, mentions, concept hierarchy, LLM outline, coverage grid, sectioned writer), kept as the comparison base. Stage status, decisions and the roadmap: [`.claude/docs/plan.md`](.claude/docs/plan.md); algorithms: [`design.md`](.claude/docs/design.md); code layout: [`architecture.md`](.claude/docs/architecture.md). Provenance invariant: every evidence unit is tied to its original abstract sentence (in `lean-edge` it is that sentence), and the model returns only paper labels, sentence numbers and relation names for edges, never text that is cited.

## Stack

- Backend: FastAPI, DSPy, PyTorch + sentence-transformers (local embeddings), Python 3.11+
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
LLM_MODEL=gpt-4o-mini
LLM_API_KEY=your_key_here
LLM_BASE_URL=
EMBEDDING_BACKEND=auto
EMBEDDING_MODEL=
LOCAL_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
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
- `SEARCH_PLANNER_MODEL` rewrites the question into search queries; an empty `OUTLINE_MODEL` uses `LLM_MODEL` for the outline. Plans and outlines are cached under `data/`. After the embedding step the search ranks the 40 closest papers with one LLM call (`SEARCH_RERANK_MODEL`, empty uses `LLM_MODEL`; `SEARCH_RERANK_ENABLED=false` turns it off) and caches the ranking.
- The full list of variables (`SEARCH_PLANNER_ENABLED`, `LLM_TEMPERATURE`, `PIPELINE_LOG_DIR`, ...) is in `backend/.env.example` and `backend/app/config.py`.
- `lean-edge` is selected by the benchmark runner through `OUTLINE_MODE=cluster` (cluster outline with local embeddings), `WRITER_MODE=groups` (group writer) and `GROUP_PLAN_SOURCE=edges` (relation edges per cluster, cached in `EDGE_PLAN_CACHE_PATH`; `GROUP_PLAN_MODEL` empty uses `LLM_MODEL`); the defaults (`llm`, `sections`, `llm`) keep the `full` pipeline.
- In the `full` pipeline, sentence units, roles, mentions and the concept graph are extracted with LLM calls (per-step models `UNITS_MODEL`, `ROLES_MODEL`, `MENTIONS_MODEL`, `CONCEPTS_MODEL`; empty uses `LLM_MODEL`) and the Related Work is written one paragraph per outline section. `WRITER_EVIDENCE=abstracts` gives the writer raw abstracts instead of units; `CONCEPTS_BLOCK_SIZE` (default 0) optionally splits the concept-graph calls into blocks of that many mentions; `CONCEPTS_PREGROUP` (default on) gives identical or abbreviated mentions one id before the model clusters them; `CONCEPTS_TWO_STEP` (default on) clusters in small blocks first and links parents on the concept names afterwards; `MENTIONS_ADMISSION` (default on, model `MENTIONS_ADMISSION_MODEL`, `MENTIONS_ADMISSION_REASON` default on keeps the judge's short reason key) lets one LLM call per question reject non-concepts and mark broad families among the Method/Task mentions before the concept graph. `WRITER_PAPER_NOTES` (default off) also gives the sectioned writer the outline step's one-clause note of each paper. `COVERAGE_GAP_LIMIT` (default 5) caps the research gaps written under the final heading.
- Embedding modes: `auto` (remote if configured, else local), `remote`, `local`.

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

`make test` runs both (the Makefile assumes `python3` and `/tmp`; on Windows run the commands above). Offline evaluation tools are not part of the request path: `backend/eval_report.py` scores one saved report; `backend/run_benchmark_pipeline.py` runs the 45 benchmark questions per arm (`--arm`, `--search-only`); `python -m app.evaluation.eval_runner` scores an arm and `python -m app.evaluation.eval_compare` compares two; the main pipeline runs on OARelatedWork (`--arm lean-edge --papers-file ...`, `scripts/oarw_prepare.py`) and its sentences are checked by a blind hand-read (`scripts/handread_sheet.py`). Evaluation scoring is deterministic and local; the protocol is in [`design.md`](.claude/docs/design.md) §7.

## Troubleshooting

- `POST /research` fails immediately: check `LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY` in `backend/.env`.
- Qdrant errors: make sure Qdrant is running at `QDRANT_URL`.
- Slow first run: the local embedding model is downloaded on first use.
- SSE stuck behind a proxy: reverse proxies must allow streaming and avoid buffering.

## Project layout

```text
vera/
  backend/        app/ (services, evaluation, utils), scripts/, tests/
  frontend/       app/, tests/
  assets/         README screenshots
  data/           local data (e.g. related_work_papers/, git-ignored)
  .claude/        docs, rules, skills
  docker-compose.yml, Makefile, CLAUDE.md, LICENSE
```

## Acknowledgements

Built on [ResearchPilot](https://arxiv.org/abs/2603.14629). Licensed under MIT (see `LICENSE`).
