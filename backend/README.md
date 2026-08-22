# VERA (Evidence-Based Scientific Claim Verification System)

VERA is a research-grade scientific literature discovery, cross-paper synthesis, and claim verification engine with a clean **Flat Project Structure** designed for terminal / CLI execution with file I/O.

---

## 1. Architecture Overview

VERA operates as a modular, 3-layer pipeline:

- **Layer 1: Discovery (`vera/discovery.py`)**
  - Scientific query decomposition (1–3 sub-queries via LLM)
  - Multi-source academic retrieval (Semantic Scholar primary + arXiv fallback)
  - Canonical DOI normalization & in-memory candidate deduplication
  - Multi-factor relevance ranking ($0.6 \text{ semantic} + 0.2 \text{ citation} + 0.2 \text{ recency}$)

- **Layer 2: Synthesis (`vera/synthesis.py`)**
  - **Phase A:** Thematic raw-abstract clustering (HDBSCAN + dense text embeddings)
  - **Phase B:** Dynamic cluster-conditioned schema generation & structured fact extraction (with Heterogeneity Safeguard)
  - **Phase C:** 100% rule-based deterministic comparison table builder
  - **Phase D:** 0-LLM rule-based paper-section relinker
  - **Phase E:** Scoped narrative synthesizer with abstract passthrough and flow continuity

- **Layer 3: Verification (`vera/verification.py`)**
  - **Step 0:** Deterministic bibliographic integrity & retraction validation
  - **Step 1:** Claim segmentation & decontextualization into atomic factual assertions
  - **Step 2:** Scoped evidence passage retrieval over raw abstracts + comparison tables
  - **Step 3:** Warranted-entailment judging (Cascade Gate NLI + 3-question LLM escalation)
  - **Step 4:** Cross-paper conflict detection on an 11-point intensity scale
  - **Step 5:** Evidence-grounded explanation builder and audit view generation

---

## 2. Flat Project Layout

```text
vera-backend/
├── pyproject.toml              # Clean dependencies (Pydantic, LiteLLM, Scikit-learn, Scipy, Pytest)
├── .env.example                # Environment variables template
├── main.py                     # Root CLI entry point
│
├── vera/                       # Flat source package
│   ├── __init__.py             # Package exports
│   ├── config.py               # Minimal Pydantic Settings
│   ├── schemas.py              # Unified Pydantic DTOs across all 3 layers
│   ├── prompts.py              # Centralized prompt templates
│   ├── llm.py                  # LiteLLM client wrapper with structured output parsing
│   ├── embeddings.py           # Text embedding client & cosine similarity
│   ├── search.py               # Semantic Scholar & arXiv search clients
│   ├── discovery.py            # Layer 1: Literature Discovery
│   ├── synthesis.py            # Layer 2: Literature Synthesis
│   ├── verification.py         # Layer 3: Claim Verification
│   ├── pipeline.py             # End-to-end pipeline orchestrator
│   └── cli.py                  # CLI commands & argument parser
│
└── tests/                      # Flat test suite
    ├── conftest.py             # Test fixtures & mocks
    ├── test_discovery.py       # Layer 1 tests
    ├── test_synthesis.py       # Layer 2 tests
    ├── test_verification.py    # Layer 3 tests
    ├── test_pipeline.py        # End-to-end integration tests
    └── test_cli.py             # CLI command & File I/O tests
```

---

## 3. Installation & Setup

1. Install dependencies:
   ```bash
   poetry install
   ```

2. Configure environment variables in `.env`:
   ```env
   OPENAI_API_KEY=sk-...
   ANTHROPIC_API_KEY=sk-ant-...
   SEMANTIC_SCHOLAR_API_KEY=...
   CHEAP_LLM_MODEL=openai/gpt-4o-mini
   EXPENSIVE_LLM_MODEL=anthropic/claude-3-5-sonnet
   EMBEDDING_MODEL=ollama/mxbai-embed-large
   ```

---

## 4. CLI Usage & File I/O

VERA runs directly from the command line with standard file inputs and outputs:

### 1. End-to-End Pipeline Run
```bash
python main.py run --query "Do mRNA vaccines provide long-term immunity?" --output outputs/report.json
```
*(Generates both `outputs/report.json` and a human-readable `outputs/report.md`)*

You can also provide query inputs via file:
```bash
python main.py run --input-file query.txt --output outputs/report.json
```

### 2. Individual Layer Commands
- **Layer 1 Discovery:**
  ```bash
  python main.py discover --query "AlphaFold protein structure prediction" --max-papers 5 --output outputs/papers.json
  ```

- **Layer 2 Synthesis:**
  ```bash
  python main.py synthesize --input outputs/papers.json --output outputs/synthesis.json
  ```

- **Layer 3 Verification:**
  ```bash
  python main.py verify --input outputs/synthesis.json --output outputs/verification.json
  ```

---

## 5. Running Tests

Run the complete test suite with:
```bash
poetry run pytest -v
```
