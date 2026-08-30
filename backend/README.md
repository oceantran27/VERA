# VERA (Evidence-Based Scientific Claim Verification & Literature Synthesis System)

VERA is a research-grade scientific literature discovery, cross-paper synthesis, and claim verification engine powered by a **5-Agent DSPy Architecture** and designed for terminal / CLI execution with structured file I/O.

---

## 1. Architecture Overview

VERA coordinates five specialized agents via an asynchronous pipeline orchestrator (`PipelineService`):

- **SearchAgent (`vera/agents/search_agent.py`)**
  - Scientific query decomposition (1–3 academic sub-queries via LLM)
  - Async parallel multi-source retrieval (Semantic Scholar + arXiv)
  - Canonical DOI normalization (`10.` & `10.48550/arxiv.`) & deduplication
  - Hybrid 3-factor relevance ranking ($0.6 \text{ semantic} + 0.2 \text{ citation} + 0.2 \text{ recency}$)

- **ExtractionAgent (`vera/agents/extraction_agent.py`)**
  - Structured fact extraction from abstracts via DSPy `ExtractionSignature`
  - Extracts `claims`, `methods`, `datasets`, `results`, and `limitations`

- **SynthesisAgent (`vera/agents/synthesis_agent.py`)**
  - Thematic literature clustering (HDBSCAN over dense text embeddings)
  - Cross-paper synthesis via DSPy `SynthesisSignature` (`consensus`, `contradictions`, `open_gaps`)

- **WriterAgent (`vera/agents/writer_agent.py`)**
  - Deterministic bibliography mapping (`[R1], [R2]...`)
  - Publication-ready Related Work review drafting in Markdown via DSPy `WriterSignature`

- **VerificationAgent (`vera/agents/verification_agent.py`)**
  - Bibliographic citation integrity validation (detects invalid citation tags)
  - Claim decontextualization into atomic propositions via DSPy `ClaimDecontextualizeSignature`
  - Dual-source evidence retrieval (raw abstract embeddings + structured extractions)
  - Fact-checking & entailment judging via DSPy `EntailmentSignature` (`SUPPORTED`, `CONFLICTING`, `UNSUPPORTED`)
  - Audit table generation and overall document `faithfulness_score` calculation

---

## 2. Project Layout

```text
vera-backend/
├── pyproject.toml              # Dependencies & tool configurations (dspy, litellm, pydantic, scikit-learn)
├── .env.example                # Multi-provider environment configuration template
├── main.py                     # Root CLI entry point
│
├── vera/                       # Core Python package
│   ├── __init__.py             # Public agent & pipeline exports
│   ├── config.py               # Pydantic Settings (API keys, provider routing)
│   ├── schemas.py              # Unified Pydantic DTOs & StatusEvent models
│   ├── prompts.py              # Centralized prompt templates & system instructions
│   ├── llm.py                  # DSPy context manager & multi-provider routing
│   ├── embeddings.py           # Text embedding client & cosine similarity
│   ├── search.py               # Semantic Scholar & arXiv search clients
│   ├── pipeline.py             # Multi-Agent orchestrator (PipelineService)
│   ├── cli.py                  # CLI commands & argument parser
│   └── agents/                 # Specialized Agent implementations
│       ├── search_agent.py     # SearchAgent: Search & hybrid ranking
│       ├── extraction_agent.py # ExtractionAgent: Structured fact extraction
│       ├── synthesis_agent.py  # SynthesisAgent: Thematic clustering & cross-paper synthesis
│       ├── writer_agent.py     # WriterAgent: Academic Related Work drafting
│       └── verification_agent.py # VerificationAgent: Claim verification & audit table
│
└── tests/                      # Flat test suite
    ├── conftest.py             # Test fixtures & mocks
    ├── test_search_agent.py    # SearchAgent unit tests
    ├── test_extraction_agent.py# ExtractionAgent unit tests
    ├── test_synthesis_agent.py # SynthesisAgent unit tests
    ├── test_writer_agent.py    # WriterAgent unit tests
    ├── test_verification_agent.py # VerificationAgent unit tests
    ├── test_pipeline.py        # Multi-agent end-to-end integration tests
    └── test_cli.py             # CLI commands & file I/O tests
```

---

## 3. Installation & Setup

1. Install dependencies with Poetry:
   ```bash
   poetry install
   ```

2. Copy `.env.example` to `.env` and configure your preferred provider:
   ```bash
   cp .env.example .env
   ```

   **Supported Providers:**
   - **Google Gemini (Recommended Free Tier):** Set `GEMINI_API_KEY=...`
   - **OpenAI (Default):** Set `OPENAI_API_KEY=...`
   - **Anthropic Claude:** Set `ANTHROPIC_API_KEY=...`
   - **Local Offline Ollama (100% Free):** Run `ollama pull llama3.1` and set `LLM_PROVIDER=ollama`

---

## 4. CLI Usage & File I/O

VERA runs directly from the command line with standard file inputs and outputs:

### 1. End-to-End Multi-Agent Pipeline Run
```bash
poetry run python main.py run --query "How does deep learning improve protein folding?" --max-papers 5 --output outputs/report.json
```
*(Generates both `outputs/report.json` and a formatted academic `outputs/report.md` with an Evidence-Grounded Audit Table)*

### 2. Standalone Agent Commands

- **SearchAgent (Search & Rank):**
  ```bash
  poetry run python main.py search --query "AlphaFold CASP14 accuracy" --max-papers 5 --output outputs/papers.json
  ```

- **ExtractionAgent (Extract Structured Abstract Facts):**
  ```bash
  poetry run python main.py extract --input outputs/papers.json --output outputs/extractions.json
  ```

- **SynthesisAgent (Cluster & Cross-Paper Synthesis):**
  ```bash
  poetry run python main.py synthesize --input outputs/extractions.json --papers outputs/papers.json --output outputs/synthesis.json
  ```

- **WriterAgent (Draft Related Work Markdown Review):**
  ```bash
  poetry run python main.py write --input outputs/synthesis.json --papers outputs/papers.json --output outputs/related_work.md
  ```

- **VerificationAgent (Audit Draft Claims against Evidence):**
  ```bash
  poetry run python main.py verify --draft outputs/related_work.md --papers outputs/papers.json --output outputs/verification.json
  ```

---

## 5. Verification & Quality Commands

```bash
# Run full automated test suite (23 unit & integration tests)
poetry run pytest

# Check code formatting & import ordering
poetry run black --check vera tests
poetry run isort --check-only vera tests

# Run static type checking
poetry run mypy vera
```
