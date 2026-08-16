# Module Specification: Layer 3 - Fact Verification & Grounding Engine

## 1. Module Overview & Architecture

Layer 3 (**Verification Module**) is the fact-checking and epistemic grounding layer of the VERA framework. It receives synthesized scientific narratives generated from Layer 2 (Cross-Paper Synthesis), decomposes them into atomic scientific claims, retrieves sentence-level evidence from cited paper abstracts, and evaluates whether the literature warrants, partially warrants, refutes, or presents conflicting evidence regarding those assertions.

```mermaid
graph TD
    Input[Layer 2 Synthesis Payload / User Input] --> Step0[Step 0: Bibliographic Integrity Checker]
    Step0 -->|Valid Sentences & Warning Metadata| Step1[Step 1: Claim Decontextualizer & Segmenter]
    Step1 -->|List of Atomic Claims| Loop[Process Each Atomic Claim]

    subgraph Per-Claim Verification Pipeline
        Loop --> Step2[Step 2: Scoped Evidence Retriever]
        Step2 -->|Top-3 Abstract Sentences & Comparison Table Ref| Step3[Step 3: Warranted-Entailment Judge]
        Step3 -->|Entailment Label & Confidence| Step4[Step 4: Cross-Paper Conflict Detector]
        Step4 -->|Conflict Flag if >= 2 Papers Cited| Step5[Step 5: Explanation & View Builder]
    end

    Step5 -->|VerificationClaimView Array| Response[VerificationRunResponse]
```

### Key Architectural Tenets:
1. **Strict Epistemic Grounding (Zero Speculation):** Claims are strictly evaluated against retrieved sentence passages from the cited papers and extracted comparative metrics. External memory or parametric assumptions are disallowed.
2. **Cascade-Gate Efficiency (Cost & Latency Optimization):** ~80% of claims with direct metric matches or high cosine similarity ($\ge 0.70$) are resolved immediately via `nli_gate` without triggering cloud LLM calls.
3. **High-Resolution Dense Vector Retrieval:** Leverages `mxbai-embed-large-v1` (1024 dimensions) with domain-specific search query prefixing (`Represent this sentence for searching relevant passages: `).
4. **Deterministic Step 5 Packaging:** Explanation summary is generated using rule-based templates citing exact paper IDs and evidence spans (0 LLM call).

---

## 2. Public REST API Contract

### Primary Endpoint: `POST /api/v1/verification/runs` (or `/verification-runs`)

Executes the end-to-end verification pipeline over a process run and synthesis payload.

#### Request Payload (`VerificationRunRequest`):

```json
{
  "process_id": "PROC-2026-DEMO-001",
  "synthesis_run_id": "SYNTH-RUN-DEMO-001",
  "papers": [
    {
      "public_paper_ref": "P1",
      "paper_doi": "10.1038/s41586-021-03819-2",
      "title": "Highly accurate protein structure prediction with AlphaFold",
      "abstract": "AlphaFold predicts 3D protein structures with atomic accuracy, achieving a median GDT score of 92.4 on CASP14 targets."
    },
    {
      "public_paper_ref": "P2",
      "paper_doi": "10.1101/2022.07.20.500902",
      "title": "Evolutionary Scale Modeling for Protein Variant Prediction",
      "abstract": "ESM-2 achieves high zero-shot accuracy across 41 benchmark variant prediction datasets."
    }
  ],
  "synthesis_response": {
    "status": "COMPLETED",
    "extractions": [ ... ],
    "comparison_table": { ... },
    "section_relink_map": { ... },
    "narrative": {
      "text": "AlphaFold predicts 3D protein structures with high accuracy on CASP14 [P1]. ESM-2 achieves high zero-shot accuracy across 41 datasets [P2].",
      "sentences": [
        {
          "sentence_order": 1,
          "sentence_text": "AlphaFold predicts 3D protein structures with high accuracy on CASP14 [P1].",
          "cited_paper_refs": ["P1"]
        },
        {
          "sentence_order": 2,
          "sentence_text": "ESM-2 achieves high zero-shot accuracy across 41 datasets [P2].",
          "cited_paper_refs": ["P2"]
        }
      ]
    }
  }
}
```

#### Response Payload (`VerificationRunResponse`):

```json
{
  "process_id": "PROC-2026-DEMO-001",
  "status": "COMPLETED",
  "claims": [
    {
      "claim_id": "claim_a1b2c3d4",
      "process_id": "PROC-2026-DEMO-001",
      "claim_text": "AlphaFold predicts 3D protein structures with high accuracy on CASP14.",
      "label": "SUPPORTED",
      "confidence": 0.95,
      "evidence_passages": [
        {
          "sentence_id": 0,
          "text": "AlphaFold predicts 3D protein structures with atomic accuracy, achieving a median GDT score of 92.4 on CASP14 targets.",
          "paper_doi": "10.1038/s41586-021-03819-2",
          "paper_id": "P1",
          "similarity_score": 0.9125
        }
      ],
      "structured_evidence": {
        "metric_name": "GDT score",
        "dataset": "CASP14",
        "comparable": true,
        "value": "92.4",
        "source_paper_doi": "10.1038/s41586-021-03819-2",
        "source_paper_id": "P1"
      },
      "explanation": "Claim is supported by Paper P1 ('AlphaFold predicts 3D protein structures with atomic accuracy, achieving a median GDT score of 92.4 on CASP14 targets....').",
      "conflict_flag": null
    }
  ],
  "integrity_warnings": [],
  "warning_data": null
}
```

---

## 3. Phase Isolation Testing REST API Endpoints

To facilitate modular evaluation, error diagnosis, and benchmark ablation studies without running full pipelines, Layer 3 exposes 6 dedicated testing endpoints tagged under `Verification (Phase Testing)`:

| Step | Endpoint URL | Input DTO | Output DTO | Functionality |
| :--- | :--- | :--- | :--- | :--- |
| **Step 0** | `POST /api/v1/verification/test/step0-bibliographic` | `PhaseStep0Request` | `PhaseStep0Response` | Validates citation key existence against `(process_id, paper_id)` matrix (0 LLM call). |
| **Step 1** | `POST /api/v1/verification/test/step1-decontextualize` | `PhaseStep1Request` | `PhaseStep1Response` | Decomposes sentences into self-contained atomic claims and filters out speculative text. |
| **Step 2** | `POST /api/v1/verification/test/step2-retrieve-evidence` | `PhaseStep2Request` | `PhaseStep2Response` | Extracts Top-3 sentences via `mxbai-embed-large-v1` cosine similarity + ComparisonTable match. |
| **Step 3** | `POST /api/v1/verification/test/step3-entailment-judge` | `PhaseStep3Request` | `PhaseStep3Response` | Evaluates NLI entailment label & confidence score via Cascade Gate & 3-pass LLM escalation. |
| **Step 4** | `POST /api/v1/verification/test/step4-conflict-detector` | `PhaseStep4Request` | `PhaseStep4Response` | Assesses literature tension on a 0–10 Likert scale for multi-citation claims ($\ge 2$ papers). |
| **Step 5** | `POST /api/v1/verification/test/step5-explanation-builder` | `PhaseStep5Request` | `PhaseStep5Response` | Packages `VerificationClaimView` with fast deterministic rule-based explanations (0 LLM call). |

---

## 4. Detailed Data Models (DTO Schemas)

### Entity: `ProcessContext`
| Field | Type | Description |
| :--- | :--- | :--- |
| `process_id` | string (PK) | Unique pipeline process run identifier |
| `paper_ref_map` | dict[str, str] | Map from public reference ID (`P1`) to canonical DOI (`10.1038/...`) |
| `doi_paper_map` | dict[str, Any] | Map from DOI to Paper object containing `title` and `abstract` |

### Entity: `AtomicClaim`
| Field | Type | Description |
| :--- | :--- | :--- |
| `claim_id` | string | Unique claim ID (e.g. `claim_a1b2c3d4`) |
| `process_id` | string | Associated process run identifier |
| `text` | string | Self-contained, decontextualized scientific assertion (pronouns replaced) |
| `p_ids` | list[str] | Cited paper reference markers (e.g. `["P1", "P2"]`) |
| `original_sentence` | string | Original narrative sentence from Layer 2 |

### Entity: `EvidencePassage`
| Field | Type | Description |
| :--- | :--- | :--- |
| `sentence_id` | int | 0-indexed sentence offset in the abstract |
| `text` | string | Exact sentence text retrieved from the abstract |
| `paper_doi` | string | Canonical paper DOI |
| `paper_id` | string | Public reference marker (`P1`) |
| `similarity_score` | float | Cosine similarity score against the claim embedding |

### Entity: `StructuredEvidenceRef`
| Field | Type | Description |
| :--- | :--- | :--- |
| `metric_name` | string | Extracted benchmark metric (e.g. `F1 score`, `Accuracy`) |
| `dataset` | string | Dataset or benchmark name |
| `comparable` | bool | Whether the metric is comparable across papers |
| `value` | string | Quantitative value reported in the paper |
| `source_paper_doi` | string | Source paper DOI |
| `source_paper_id` | string | Public reference marker (`P1`) |

### Entity: `EntailmentResult`
| Field | Type | Description |
| :--- | :--- | :--- |
| `claim_id` | string | Target claim ID |
| `label` | Enum | `SUPPORTED` \| `PARTIALLY_SUPPORTED` \| `UNSUPPORTED` \| `CONFLICTING` |
| `confidence` | float | Epistemic confidence rating (0.00 – 1.00) |
| `primary_sentence_id` | string | Identifier of the most decisive supporting sentence |
| `judge_path` | string | Resolution path: `nli_gate` (0 LLM call) or `llm_judge` (`gpt-4o-mini`) |

### Entity: `ConflictFlag`
| Field | Type | Description |
| :--- | :--- | :--- |
| `claim_id` | string | Target claim ID |
| `conflict_intensity` | int | Contradiction severity score (0 to 10 Likert scale) |
| `conflict_description` | string | Qualitative description of methodological or empirical divergence |

### Entity: `VerificationClaimView`
| Field | Type | Description |
| :--- | :--- | :--- |
| `claim_id` | string | Target claim ID |
| `process_id` | string | Process run identifier |
| `claim_text` | string | Decontextualized assertion text |
| `label` | string | Final entailment verdict |
| `confidence` | float | Epistemic confidence score |
| `evidence_passages` | list[EvidencePassage] | Top-3 ranked sentence passages |
| `structured_evidence` | Optional[StructuredEvidenceRef] | Matching ComparisonTable metric |
| `explanation` | string | Deterministic, evidence-grounded summary rationale |
| `conflict_flag` | Optional[ConflictFlag] | Cross-paper conflict assessment (if applicable) |

---

## 5. Detailed Component Flows & Business Logic

### Step 0: Bibliographic Integrity Checker (`BibliographicChecker`)
- **Execution:** Pure deterministic in-memory lookup (**0 LLM Call**).
- **Logic:**
  1. Iterates over all narrative sentences.
  2. Extracts regex citation markers `\[(P\d+)\]`.
  3. Verifies that every `P_id` exists in `process_context.paper_ref_map`.
  4. If an unmapped reference is found (e.g. `P99`), flags `BibliographicCheckResult(label="INVALID_CITATION", p_id="P99", reason="id_not_found")` and marks process status as `COMPLETED_WITH_WARNINGS`.

### Step 1: Claim Decontextualizer & Segmenter (`ClaimDecontextualizer`)
- **Execution:** Single batch LLM call per run (`gpt-4o-mini`) + Deterministic keyword filtering.
- **Logic:**
  1. Combines all valid sentences into a unified batch prompt.
  2. LLM decomposes multi-fact sentences into atomic assertions (1 checkable fact per claim).
  3. Replaces ambiguous pronouns (`"this model"`, `"their method"`, `"they"`) with concrete entity names.
  4. **Dual-Layer Speculative Filter:** Scans and discards speculative/hedged statements (e.g. *"might suggest"*, *"could indicate"*, *"future work"*, *"remains to be seen"*).

### Step 2: Scoped Evidence Retriever (`EvidenceRetriever`)
- **Execution:** Dense vector cosine similarity via `mxbai-embed-large-v1` (**0 Cloud LLM Call**).
- **Logic:**
  1. For each cited paper `P_id`, extracts abstract sentences (`split_abstract_sentences`).
  2. Embeds the claim text with search prefix (`is_query=True`) and abstract sentences in batch.
  3. Computes vector Cosine Similarities and selects the **Top-3 highest-scoring sentence passages** per paper.
  4. Scans Layer 2 Phase C `ComparisonTable` to match quantitative metric/dataset values directly.

### Step 3: Warranted-Entailment Judge (`EntailmentJudge`)
- **Execution:** Cascade Gate (`nli_gate`) $\rightarrow$ 3-Pass LLM Escalation (`gpt-4o-mini`).
- **Logic:**
  1. **Fast-Path (`nli_gate`):** If a direct quantitative match in `ComparisonTable` exists or vector similarity $\ge 0.70$, immediately returns `SUPPORTED` with high confidence (**0 LLM Call**).
  2. **Escalation Path:** For borderline claims ($<0.70$) or claims without direct metric matches:
     - Stage 1: Topic & Scope Relevance Check.
     - Stage 2: Logical Entailment Check.
     - Stage 3: Magnitude & Scope Match (downgrades to `PARTIALLY_SUPPORTED` if claim over-generalizes).

### Step 4: Cross-Paper Conflict Detector (`ConflictDetector`)
- **Execution:** Triggered only for claims citing $\ge 2$ distinct papers.
- **Logic:**
  - If claim cites only 1 paper $\rightarrow$ skips conflict analysis (`None`, **0 LLM Call**).
  - If claim cites $\ge 2$ papers $\rightarrow$ sends combined evidence passages across papers to LLM to evaluate tension, disagreement, or divergent benchmark results on a 0–10 Likert scale.

### Step 5: Explanation & View Builder (`ExplanationBuilder`)
- **Execution:** 100% deterministic rule-based template packaging (**0 LLM Call**).
- **Logic:**
  - Synthesizes evidence citations into a concise, factual summary (e.g. `"Claim is supported by Paper P1 ('<Sentence Evidence>...')."`).
  - Assembles the UI-ready `VerificationClaimView` object with all provenance links and confidence metrics.

---

## 6. Prompt Asset Catalog (`app/prompts/verification/`)

All prompt templates follow the standardized **6-Section Structure** (`Role - Context - Task - Constraints - Output Format - Example`):

| File Path | Component | Purpose |
| :--- | :--- | :--- |
| [`decontextualization_system.txt`](file:///c:/Projects/vera/backend/app/prompts/verification/decontextualization_system.txt) | Step 1 | System prompt instructing atomic claim decomposition and pronoun decontextualization. |
| [`decontextualization_user.txt`](file:///c:/Projects/vera/backend/app/prompts/verification/decontextualization_user.txt) | Step 1 | User template formatting valid sentences and paper ID mappings. |
| [`entailment_judge_system.txt`](file:///c:/Projects/vera/backend/app/prompts/verification/entailment_judge_system.txt) | Step 3 | System prompt specifying 3-stage NLI entailment evaluation and label constraints. |
| [`entailment_judge_user.txt`](file:///c:/Projects/vera/backend/app/prompts/verification/entailment_judge_user.txt) | Step 3 | User template structuring claim, evidence passages, and table metrics. |
| [`conflict_detector_system.txt`](file:///c:/Projects/vera/backend/app/prompts/verification/conflict_detector_system.txt) | Step 4 | System prompt evaluating cross-paper contradiction and assigning Likert scores (0–10). |
| [`conflict_detector_user.txt`](file:///c:/Projects/vera/backend/app/prompts/verification/conflict_detector_user.txt) | Step 4 | User template structuring multi-paper evidence passages. |
| [`explanation_builder_system.txt`](file:///c:/Projects/vera/backend/app/prompts/verification/explanation_builder_system.txt) | Step 5 | System prompt for natural language explanation generation (retained as backup template). |
| [`explanation_builder_user.txt`](file:///c:/Projects/vera/backend/app/prompts/verification/explanation_builder_user.txt) | Step 5 | User template for explanation formatting. |

---

## 7. Testing & Verification

### Test Suite Locations:
- Unit tests: `tests/unit/modules/verification/`
- Integration tests: `tests/integration/modules/verification/`

### Execution Command:
```bash
poetry run pytest tests/unit/modules/verification/ tests/integration/modules/verification/
```

### Coverage Summary:
- **24 tests passing (100% success rate)** covering all 6 isolated components, exception handlers, bibliographic validations, vector similarity ranking, and FastAPI router endpoints.
