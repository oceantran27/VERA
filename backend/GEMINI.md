# VERA Backend Constitution & Context

## 1. Project Purpose
VERA is an evidence-based scientific literature discovery, synthesis, claim verification, and research report drafting system designed for research and CLI execution with standard file I/O (JSON and Markdown).

## 2. Project Structure
The codebase strictly adheres to a flat Multi-Agent Python structure:
- `vera/`: Core Python package containing shared utilities (`config.py`, `schemas.py`, `prompts.py`, `llm.py`, `embeddings.py`, `search.py`, `pipeline.py`, `cli.py`).
- `vera/agents/`: Dedicated multi-agent modules (`search_agent.py`, `extraction_agent.py`, `synthesis_agent.py`, `writer_agent.py`, `verification_agent.py`).
- `main.py`: Root CLI entry point.
- `tests/`: Flat test suite corresponding directly to `vera/` modules (`conftest.py`, `test_search_agent.py`, `test_extraction_agent.py`, `test_synthesis_agent.py`, `test_writer_agent.py`, `test_verification_agent.py`, `test_pipeline.py`, `test_cli.py`).
- `scripts/`: Standalone operational utilities (`run_pipeline_cli.py`, `seed_evidence_index.py`).
- `evaluation/`: Benchmark scripts and evaluation datasets (`evaluation/benchmarks/`).
- `outputs/`: Default directory for generated JSON reports and Markdown summaries.

## 3. Tech Stack & Environment
- **Runtime**: Python 3.10+ (Active: Python 3.11)
- **Dependency Manager**: Poetry
- **Data Contracts**: Pydantic v2 & Pydantic-Settings
- **Agent Orchestration & LLM**: DSPy & LiteLLM (OpenAI, Gemini, Claude, Ollama)
- **Embeddings & ML Libraries**: Scikit-Learn (HDBSCAN), Scipy, NumPy
- **HTTP Client**: HTTPX (async REST clients for Semantic Scholar & arXiv)
- **Testing & Tooling**: Pytest, Black, Isort, Mypy

## 4. Execution Model
Execute directly via CLI:
- Full Pipeline (5-Agent): `poetry run python main.py run --query "<query>" --output outputs/report.json`
- SearchAgent: `poetry run python main.py search --query "<query>" --output outputs/papers.json`
- ExtractionAgent: `poetry run python main.py extract --input outputs/papers.json --output outputs/extractions.json`
- SynthesisAgent: `poetry run python main.py synthesize --input outputs/extractions.json --papers outputs/papers.json --output outputs/synthesis.json`
- WriterAgent: `poetry run python main.py write --input outputs/synthesis.json --papers outputs/papers.json --output outputs/related_work.md`
- VerificationAgent: `poetry run python main.py verify --draft outputs/related_work.md --papers outputs/papers.json --output outputs/verification.json`

## 5. Core Invariants
- **Agent Isolation**: All inter-agent data flows must use Pydantic models defined in `vera/schemas.py`.
- **DSPy Declarative Prompts**: Prompt logic for Extraction, Synthesis, Writing, and Verification must be expressed as `dspy.Signature` and `dspy.Module`.
- **Deterministic Citation Mapping**: WriterAgent and VerificationAgent must deterministically map and check paper references (`[R1], [R2]...`).
- **Preservation**: Do not change random seeds, scoring weights ($0.6 \text{ Semantic} + 0.2 \text{ Citation} + 0.2 \text{ Recency}$), or clustering hyperparameters without explicit authorization.

## 6. Verification Commands
- **Run Tests**: `poetry run pytest` (or targeted: `poetry run pytest tests/test_<agent>_agent.py`)
- **Code Formatting Check**: `poetry run black --check vera tests`
- **Import Order Check**: `poetry run isort --check-only vera tests`
- **Type Checking**: `poetry run mypy vera`
