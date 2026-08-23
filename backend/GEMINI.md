# VERA Backend Constitution & Context

## 1. Project Purpose
VERA is an evidence-based scientific claim verification and literature synthesis system designed for research and CLI execution with standard file I/O.

## 2. Project Structure
The codebase strictly adheres to a flat Python structure:
- `vera/`: Core Python package containing 3 modular layers and shared utilities (`config.py`, `schemas.py`, `prompts.py`, `llm.py`, `embeddings.py`, `search.py`, `discovery.py`, `synthesis.py`, `verification.py`, `pipeline.py`, `cli.py`).
- `main.py`: Root CLI entry point.
- `tests/`: Flat test suite corresponding directly to `vera/` modules (`conftest.py`, `test_discovery.py`, `test_synthesis.py`, `test_verification.py`, `test_pipeline.py`, `test_cli.py`).
- `scripts/`: Standalone operational utilities (`run_pipeline_cli.py`, `seed_evidence_index.py`).
- `evaluation/`: Benchmark scripts and evaluation datasets (`evaluation/benchmarks/`).
- `outputs/`: Default directory for generated JSON reports and Markdown summaries.

## 3. Tech Stack & Environment
- **Runtime**: Python 3.10+ (Active: Python 3.11)
- **Dependency Manager**: Poetry
- **Data Contracts**: Pydantic v2 & Pydantic-Settings
- **LLM / Embeddings**: LiteLLM, Sentence-Transformers / Ollama (`mxbai-embed-large`)
- **Scientific & ML Libraries**: Scikit-Learn (HDBSCAN), Scipy, NumPy
- **HTTP Client**: HTTPX (async REST clients for Semantic Scholar & arXiv)
- **Testing & Tooling**: Pytest, Black, Isort, Mypy

## 4. Execution Model
Execute directly via CLI:
- Full Pipeline: `poetry run python main.py run --query "<query>" --output outputs/report.json`
- Layer 1 Discovery: `poetry run python main.py discover --query "<query>" --output outputs/papers.json`
- Layer 2 Synthesis: `poetry run python main.py synthesize --input outputs/papers.json --output outputs/synthesis.json`
- Layer 3 Verification: `poetry run python main.py verify --input outputs/synthesis.json --output outputs/verification.json`

## 5. Core Invariants
- **Layer Isolation**: All cross-layer data flows must use Pydantic models defined in `vera/schemas.py`.
- **Phase C Determinism**: The Layer 2 Comparison Table Builder (`vera/synthesis.py`) must remain 100% rule-based with zero LLM calls.
- **Cascade Gate Verification**: Layer 3 entailment judging uses a strict cascade gate (Lexical -> NLI similarity -> 3-question LLM escalation).
- **Preservation**: Do not change random seeds, scoring weights, or clustering hyperparameters without explicit authorization.

## 6. Verification Commands
- **Run Tests**: `poetry run pytest` (or targeted: `poetry run pytest tests/test_<module>.py`)
- **Code Formatting Check**: `poetry run black --check vera tests`
- **Import Order Check**: `poetry run isort --check-only vera tests`
- **Type Checking**: `poetry run mypy vera`
