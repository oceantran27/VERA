# VERA

VERA is an evidence-based scientific literature discovery, synthesis, and citation-grounded report drafting system. Give it a research question and it searches papers, groups them into outline sections with a paper-similarity graph, finds relation edges between the papers of each section, and drafts a citation-aware literature-review section whose sentences trace back to original abstract sentences.

VERA is a graduation-thesis project that proposes a research method; the frontend exists only to make demos easier. It is built on a FastAPI + SSE + Next.js architecture. Its core is a two-tier paper graph (`Module-EGS`, the VERA Core pipeline) that keeps every citation traceable to an original abstract sentence. Contribution = combining published techniques (embedding clusters, GRASP/SurveyGraph-style relation edges, group-wise sentence writing with a trace to the original sentence) and measuring it on OARelatedWork.

> Plans, decisions and nomenclature: [`.claude/docs/plan.md`](.claude/docs/plan.md) and [`.claude/docs/glossary.md`](.claude/docs/glossary.md). Contributor/agent guidance: [`CLAUDE.md`](CLAUDE.md).

## Screenshots

![Home](./assets/home.jpg)

The interface has three parts: the question and the pipeline progress on the left, the draft in the middle (one block per outline section; every citation `[Rn]` is a button), and the evidence on the right, which shows the original abstract sentences behind the clicked citation inside the full abstract. For a report from the query-frame arm an overview above the draft shows how the question was read, how the aspects are covered and the smoothed statements with their sentences.

## Pipeline

Canonical pipeline VERA Core: search (`Search`) → original sentences as evidence units (`Segment`) → cluster outline: local embeddings, nearest-neighbour graph, Louvain, one naming call (`Cluster`) → relation edges inside each cluster (`Relate`) → group writer, multi-paper synthesized sentences (`Write`), with automated structural and multi-source synthesis evaluation. It runs natively in `POST /research` and can be evaluated with `backend/run_benchmark_pipeline.py --arm vera`. Stage status, decisions and the roadmap: [`.claude/docs/plan.md`](.claude/docs/plan.md); algorithms: [`.claude/docs/design.md`](.claude/docs/design.md); code layout: [`.claude/docs/architecture.md`](.claude/docs/architecture.md). Provenance invariant: every evidence unit is tied to its original abstract sentence, and the model returns only paper labels, sentence numbers and relation names for edges, never text that is cited.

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
REPORT_DB_PATH=data/vera.db
CORS_ORIGINS=http://localhost:3000
```

- One LLM API key is required (OpenAI, Anthropic, Groq, OpenRouter, or an OpenAI-compatible base URL).
- `SEMANTIC_SCHOLAR_API_KEY` is optional but recommended; arXiv needs no key.
- `SEARCH_PLANNER_MODEL` rewrites the question into search queries; an empty `OUTLINE_MODEL` uses `LLM_MODEL` for the outline. Plans and outlines are cached under `data/`. After the embedding step the search ranks the 40 closest papers with one LLM call (`SEARCH_RERANK_MODEL`, empty uses `LLM_MODEL`; `SEARCH_RERANK_ENABLED=false` turns it off) and caches the ranking.
- The full list of variables (`SEARCH_PLANNER_ENABLED`, `LLM_TEMPERATURE`, `PIPELINE_LOG_DIR`, ...) is in `backend/.env.example` and `backend/app/config.py`.
- The pipeline builds a cluster outline with local embeddings, finds relation edges per cluster (cached in `EDGE_PLAN_CACHE_PATH`; the query frame in `FRAME_CACHE_PATH`) and writes with the group writer. The edge step asks for the relations `conflict`, `builds_on`, `support` and `alternative` with the evidence sentence of each.
- Embedding modes: `auto` (remote if configured, else local), `remote`, `local`.

## API

- `POST /research` — body `{question, runtime?}` (`runtime.use_frame: false` skips `Frame` and `Present`, the two steps added to the five-step core; default from `USE_FRAME`, on); streams SSE events `queued`, `agent_started`, `agent_progress`, `agent_completed`, `done`, `error`
- `GET /report/{id}` — saved report JSON
- `GET /reports` — recent report summaries
- `GET /reports/search?query=...` — semantic search over past reports (keyword fallback if Qdrant is unavailable)
- `GET /config`, `GET /health`

## Testing

```bash
cd backend && python -m pytest      # collection takes about a minute
cd frontend && npm test
```

`make test` runs both (`make test-backend PYTHON=py -3.11` on Windows; otherwise run the commands above). Use Python 3.11: newer Python versions cannot resolve `requirements.txt` (numpy < 2). Offline evaluation tools are not part of the request path: `backend/eval_report.py` scores one saved report; `backend/run_benchmark_pipeline.py` runs the 45 benchmark questions per arm (`--arm`, `--search-only`); `python -m app.evaluation.eval_runner` scores an arm and `python -m app.evaluation.eval_compare` compares two; the main pipeline runs on OARelatedWork (`--arm vera --papers-file ...`, `scripts/oarw_prepare.py`) and its sentences are checked by a blind hand-read (`scripts/handread_sheet.py`). Evaluation scoring is deterministic and local; the protocol is in [`design.md`](.claude/docs/design.md) §7.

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

## License

Licensed under MIT (see `LICENSE`).
