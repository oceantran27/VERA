# Synthesis Module — Overview

> Place this file at `app/modules/synthesis/Agent_synthesis_overview.md`. Link it from the project overview's module table (section 6) once created.
> Updated: `2026-07-28` — Last updated by: `@codex`

---

## 1. One-Minute Summary (TL;DR)

- **What this module does:** The `synthesis` module consumes a completed Layer 1 discovery run (ranked `PaperModel` records keyed by canonical DOI, abstract-only) and produces, per paper, a structured `PaperExtraction` (method / approach_type / dataset / metric / result / contribution, each field traceable to a sentence in the abstract), groups papers into approach clusters, generates a structured comparison table, generates a citation-marked narrative synthesis, and flags internal numeric inconsistencies between the narrative and the structured extraction — all before any claim reaches Layer 3.
- **Why it exists / the problem it solves:** It is the second stage of the VERA pipeline: it turns a ranked list of abstracts into evidence-grounded, provenance-tagged synthesis output, so Layer 3 verification never has to re-derive facts from raw text — it only has to check claims against structured, already-sourced data.
- **Status:** 📋 Planned — not started (this document is the pre-implementation spec)
- **Importance / risk if modified incorrectly:** This module is the evidence backbone for Layer 3. If provenance (`sentence_id`) is lost or field values are hallucinated here, every downstream verification label (`SUPPORTED` / `UNSUPPORTED` / etc.) becomes meaningless regardless of how well Layer 3 is implemented. Treat provenance correctness as a harder requirement than narrative fluency.

---

## 2. Scope & Responsibilities

- **This module is responsible for:**
  - Reading a completed discovery run's ranked papers (`DiscoveryPaperModel` join `PaperModel` by `paper_doi`) as its sole input source
  - Per-paper structured extraction from **abstract text only** (no PDF, no full-text parsing, no external fetch)
  - Sentence-level provenance tagging (`sentence_id`) for every extracted field
  - Clustering papers by `approach_type` / `method` similarity
  - Generating a structured, extractive (non-LLM-authored-values) comparison table
  - Generating a citation-marked (`[P_id]`) narrative synthesis grounded strictly in extracted structured data
  - Self-consistency checking between narrative claims and structured `result` values
  - Persisting all of the above so Layer 3 can read it without recomputation
- **This module is NOT responsible for:**
  - PDF parsing, full-text retrieval, or full-text availability checks (explicitly out of scope — Layer 1 is abstract-only by current project decision, not deferred, **cancelled**)
  - Fetching data from arXiv / Semantic Scholar / any external API (all data must already exist in `PaperModel`)
  - Claim segmentation, decontextualization, entailment judging, or conflict detection (Layer 3)
  - Re-ranking or re-deduplicating papers (already final from Layer 1 — synthesis must not silently drop or reorder ranked papers)
  - Modifying `PaperModel`, `DiscoveryPaperModel`, or any Layer 1 table
  - Client-facing auth/session management
- **Dependencies:** `app.core`, `app.shared`, `app.db` (read-only access to Layer 1 tables), `app.infrastructure.llm`, `litellm`, `sentence-transformers` (reused from discovery's embedding provider for clustering), Pydantic
- **Used by:** `app.api.v1_router`, `app.main`, Layer 3 (`verification` module) as its sole upstream data source

---

## 3. Location in the Project Structure

```text
app/modules/synthesis/
├── router.py
├── service.py
├── repository.py
├── schemas.py
├── exceptions.py
└── components/
    ├── structured_extractor.py      # Step 1
    ├── extraction_clusterer.py      # Step 2
    ├── comparison_table_builder.py  # Step 3
    ├── narrative_synthesizer.py     # Step 4
    └── consistency_checker.py       # Step 5
```

- **Entry-point file or directory:** `app/modules/synthesis/router.py` and `app/modules/synthesis/service.py`
- **Module-specific configuration file, if any:** None yet; configuration inherited from `app/config.py`. A `SYNTHESIS_LLM_MODEL` setting should be added if a different model than discovery's `CHEAP_LLM_MODEL` is desired for extraction/generation (recommend a stronger model here than in Layer 1, since output quality gates everything downstream).

---

## 4. Internal Architecture & Patterns

- **Applied patterns:** Service Layer + componentized workflow stages (mirrors discovery's pattern), sequential per-paper processing for Step 1 to bound LLM context and simplify error isolation
- **Internal flow diagram:**

```text
FastAPI Route
    -> Synthesis Service
        -> Structured Extractor        (per paper, sequential)
        -> Extraction Clusterer        (embedding + LLM naming)
        -> Comparison Table Builder    (pure data transform, no LLM authoring)
        -> Narrative Synthesizer       (grounded generation)
        -> Consistency Checker         (rule-based + LLM-as-judge fallback)
```

- **Libraries or packages specific to this module:** `sentence-transformers` (reused embedding provider from discovery for Step 2 clustering — do not re-instantiate a second model; share the provider), `litellm`
- **Abstract-Only Mode Note:** Unlike the original 3-layer plan, this module has **no full-text parsing stage**. All extraction, clustering, table-building, and narrative generation operate exclusively on the `abstract` field of `PaperModel`. Provenance identifiers are `sentence_id` (index of a sentence within the abstract), not `passage_id`. Papers with a `null` abstract (see `PaperModel.abstract`, nullable) must be excluded from extraction with a warning, not silently skipped — see Section 7, Edge Cases.

---

## 5. Public API / Interface

> This is the contract exposed to other modules or agents. Do not change it casually.

### REST Endpoints, if any

| Method | Path                                              | Description                                            | Auth required   |
| ------ | ------------------------------------------------- | ------------------------------------------------------ | --------------- |
| POST   | `/api/v1/synthesis-runs`                          | Create and execute a synthesis run for a discovery run | Not defined yet |
| GET    | `/api/v1/synthesis-runs/{synthesis_run_id}`       | Retrieve a stored synthesis result                     | Not defined yet |
| GET    | `/api/v1/synthesis-runs/{synthesis_run_id}/table` | Retrieve only the comparison table for a synthesis run | Not defined yet |

Request body for `POST /api/v1/synthesis-runs`:

```json
{
  "discovery_run_id": "DR-...",
  "cluster_by": "approach_type"
}
```

- `discovery_run_id` is **required**. Synthesis must not accept a raw research question or paper list directly — it only operates on a previously completed, persisted discovery run. This preserves the layer boundary (Section 10 of the project overview: "do not let one layer quietly absorb responsibilities that belong to another").
- If the referenced discovery run's `status` is not `COMPLETED` or `COMPLETED_WITH_WARNINGS`, reject with HTTP 409.

### Functions / Services Exported Externally, for internal modules

```python
class Layer2SynthesisService:
    async def create_synthesis_run(self, discovery_run_id: str) -> SynthesisRunResult
    async def get_synthesis_run(self, synthesis_run_id: str) -> SynthesisRunResult
```

`SynthesisRunResult` (returned object, consumed directly by Layer 3 — this is the actual cross-layer contract, more important than the REST shape above):

```python
class SynthesisRunResult(BaseModel):
    synthesis_run_id: str
    discovery_run_id: str
    status: Literal["PROCESSING", "COMPLETED", "COMPLETED_WITH_WARNINGS", "FAILED"]
    paper_extractions: list[PaperExtraction]
    clusters: list[ExtractionCluster]
    comparison_table: ComparisonTable
    narrative: NarrativeSynthesis
    consistency_flags: list[ConsistencyFlag]
    warning_data: dict | None
    created_at: datetime
    completed_at: datetime | None
```

### Events Emitted / Consumed, for event-driven systems

| Event    | Type | Payload | Consumers |
| -------- | ---- | ------- | --------- |
| None yet | —    | —       | —         |

REST-driven only, same as discovery.

---

## 6. Detailed Data Model

### Entity: `SynthesisRunModel`

| Field                  | Type        | Required | Notes                                                              |
| ---------------------- | ----------- | -------- | ------------------------------------------------------------------ |
| `id`                   | UUID        | ✅       | Internal database PK                                               |
| `public_id`            | string      | ✅       | External run identifier, convention: `SR-...` (mirrors `DR-...`)   |
| `discovery_run_id`     | UUID        | ✅       | FK → `discovery_runs.id`. **Immutable once set.**                  |
| `status`               | enum/string | ✅       | `PROCESSING`, `COMPLETED`, `COMPLETED_WITH_WARNINGS`, `FAILED`     |
| `cluster_count`        | int         | ✅       | Number of clusters produced                                        |
| `excluded_paper_count` | int         | ✅       | Papers skipped due to null/empty abstract (see Section 7)          |
| `warning_data`         | jsonb       | ✅       | Client-safe warnings (e.g. excluded papers, low-confidence fields) |
| `error_code`           | string      | ⛔       | Set only for failed runs                                           |
| `error_message`        | text        | ⛔       | Client-safe failure message                                        |
| `created_at`           | datetime    | ✅       | Run creation time                                                  |
| `completed_at`         | datetime    | ⛔       | Set when run is no longer `PROCESSING`                             |

### Entity: `PaperExtractionModel`

| Field                       | Type     | Required | Notes                                                                                            |
| --------------------------- | -------- | -------- | ------------------------------------------------------------------------------------------------ |
| `id`                        | UUID     | ✅       | Internal DB PK                                                                                   |
| `synthesis_run_id`          | UUID     | ✅       | FK → `synthesis_runs.id`                                                                         |
| `paper_doi`                 | text     | ✅       | FK → `papers.doi` (canonical key — **not** a new `paper_id`, reuse DOI)                          |
| `public_paper_ref`          | string   | ✅       | Short display ref for citation markers, e.g. `P1`, `P2` (per-run, stable within a synthesis run) |
| `method`                    | text     | ⛔       | Null if not stated in abstract                                                                   |
| `method_sentence_id`        | int      | ⛔       | Sentence index in abstract; null if `method` is null                                             |
| `approach_type`             | text     | ⛔       | Null if not inferable                                                                            |
| `approach_type_sentence_id` | int      | ⛔       |                                                                                                  |
| `dataset`                   | text     | ⛔       |                                                                                                  |
| `dataset_sentence_id`       | int      | ⛔       |                                                                                                  |
| `metric`                    | text     | ⛔       |                                                                                                  |
| `metric_sentence_id`        | int      | ⛔       |                                                                                                  |
| `contribution`              | text     | ⛔       |                                                                                                  |
| `contribution_sentence_id`  | int      | ⛔       |                                                                                                  |
| `extraction_confidence`     | string   | ✅       | `HIGH` / `LOW`, set `LOW` if ≥3 of 5 non-result fields are null                                  |
| `created_at`                | datetime | ✅       |                                                                                                  |

**Note:** `limitation` field is explicitly **excluded from this schema** per project decision — abstracts rarely state limitations, and forcing extraction of an absent field is a hallucination vector. Do not re-add it without a corresponding upstream data source (i.e. full-text) becoming available again.

### Entity: `PaperExtractionResultModel` (child of `PaperExtractionModel`, models the `result` array)

| Field                 | Type | Required | Notes                                                                                                                              |
| --------------------- | ---- | -------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `id`                  | UUID | ✅       | Internal DB PK                                                                                                                     |
| `paper_extraction_id` | UUID | ✅       | FK → `paper_extractions.id`                                                                                                        |
| `metric_name`         | text | ✅       |                                                                                                                                    |
| `value`               | text | ✅       | Stored as text to preserve original formatting (e.g. `"92.3%"`, `"0.89 F1"`) — parse to numeric only at consumption time in Step 5 |
| `dataset`             | text | ⛔       |                                                                                                                                    |
| `condition`           | text | ⛔       | e.g. "zero-shot", "5-fold CV"                                                                                                      |
| `sentence_id`         | int  | ✅       | Provenance within the paper's abstract                                                                                             |

### Entity: `ExtractionClusterModel`

| Field              | Type     | Required | Notes                          |
| ------------------ | -------- | -------- | ------------------------------ |
| `id`               | UUID     | ✅       | Internal DB PK                 |
| `synthesis_run_id` | UUID     | ✅       | FK → `synthesis_runs.id`       |
| `cluster_label`    | text     | ✅       | LLM-assigned short description |
| `cluster_order`    | smallint | ✅       | Display order                  |
| `created_at`       | datetime | ✅       |                                |

### Entity: `ExtractionClusterMemberModel`

| Field                 | Type | Required | Notes                                                |
| --------------------- | ---- | -------- | ---------------------------------------------------- |
| `cluster_id`          | UUID | ✅       | FK → `extraction_clusters.id`                        |
| `paper_extraction_id` | UUID | ✅       | FK → `paper_extractions.id`                          |
| `is_boundary_case`    | bool | ✅       | True if paper plausibly fits >1 cluster (see Step 2) |

Primary key: `(cluster_id, paper_extraction_id)`

### Entity: `NarrativeSentenceModel`

| Field                | Type        | Required | Notes                                                                              |
| -------------------- | ----------- | -------- | ---------------------------------------------------------------------------------- |
| `id`                 | UUID        | ✅       | Internal DB PK — this **is** the `claim_id` seam that Layer 3 Step 1/2 consumes    |
| `synthesis_run_id`   | UUID        | ✅       | FK → `synthesis_runs.id`                                                           |
| `sentence_order`     | int         | ✅       | Position within the narrative                                                      |
| `sentence_text`      | text        | ✅       | The generated sentence, with `[P_id]` markers inline                               |
| `cited_paper_refs`   | array[text] | ✅       | Parsed `public_paper_ref` values referenced by this sentence, e.g. `["P1","P3"]`   |
| `consistency_status` | enum/string | ✅       | `CONSISTENT`, `FLAGGED_INCONSISTENT`, `NOT_APPLICABLE` (no numeric claim to check) |
| `consistency_detail` | text        | ⛔       | e.g. `"sentence states 92% but structured data states 89.6%"`                      |
| `created_at`         | datetime    | ✅       |                                                                                    |

**Related migrations:** all pending — this module has no persistence yet, per project status.

---

## 7. Detailed Business Flows

### Flow: Synthesis run creation (orchestration)

1. Client submits `discovery_run_id` to `POST /api/v1/synthesis-runs`.
2. Service loads the discovery run's ranked papers (`DiscoveryPaperModel` join `PaperModel` on `paper_doi`, ordered by `rank_position`).
3. Papers with `abstract IS NULL` or empty after whitespace normalization are excluded and counted in `excluded_paper_count`; a warning entry is added — **do not silently drop them from the response** (client must be able to see which papers were skipped and why).
4. Remaining papers proceed through Steps 1 to 5 in order.
5. Result is persisted and returned.

**Edge cases to handle:**

- Discovery run not found → HTTP 404
- Discovery run status is `PROCESSING` or `FAILED` → HTTP 409 (cannot synthesize an incomplete/failed run)
- Discovery run has zero ranked papers → valid, return `COMPLETED` with empty extraction/cluster/narrative and a warning
- All papers excluded due to null abstracts → valid, same as above

**Important business rules that must not be violated:**

- Synthesis must never call Semantic Scholar, arXiv, or any external retrieval API — if a field is missing, it is missing; do not "fill in" via a fresh external lookup, since that would blur the Layer 1 / Layer 2 boundary
- `discovery_run_id` reference is immutable; a synthesis run always traces to exactly one discovery run
- Paper ordering in `paper_extractions` should preserve the discovery run's `rank_position` ordering unless clustering explicitly reorders for display

### Flow: Structured Extraction (Step 1)

1. For each included paper (sequential, not parallel — mirrors discovery's dev-mode simplicity and keeps failures isolated to one paper instead of the whole batch), send `{doi, title, abstract}` to the LLM with a fixed JSON schema prompt.
2. Split the abstract into sentences (simple sentence tokenizer, e.g. regex or `nltk.sent_tokenize`) and index them `0..n` **before** calling the LLM, so the LLM can reference `sentence_id` by index in its structured output rather than re-emitting sentence text (reduces drift between the field value and the cited sentence).
3. Prompt requires the LLM to output `null` for any of `method` / `approach_type` / `dataset` / `metric` / `contribution` not stated in the abstract, plus a `result` array where each entry has its own `sentence_id`.
4. Compute `extraction_confidence`: `LOW` if 3+ of the 5 scalar fields are null, else `HIGH`.
5. Persist as `PaperExtractionModel` + child `PaperExtractionResultModel` rows.

**Edge cases to handle:**

- LLM returns a `sentence_id` out of range for the abstract's sentence count → clamp is not acceptable (would silently mis-attribute provenance); reject that field as `null` and log a component-level warning instead
- LLM returns non-null value for `result` metric with no discernible numeric value in the abstract → still store `value` as text; do not force-cast to float here (defer to Step 5)
- Single-sentence abstracts (rare but possible for older/malformed entries) → all fields necessarily share `sentence_id = 0`; this is valid, not an error

**Important business rules that must not be violated:**

- No field may be populated by the LLM's world knowledge about the paper — only from the abstract text provided in this call
- `limitation` field must not be added to the schema (project decision, see Section 6)
- Every non-null field must carry a `sentence_id`; a non-null field with `sentence_id = null` is an invariant violation and should raise `ExtractionProvenanceError` in this module's `exceptions.py` (mirrors discovery's custom `VeraException` subclass pattern)

### Flow: Grouping & Clustering (Step 2)

1. Encode `method + approach_type` (concatenated, per paper) using the **shared embedding provider from discovery** (reuse `BGE v1.5` — do not introduce a second embedding model unless a concrete quality reason is documented, to keep infra footprint consistent with Layer 1).
2. Run clustering (k-means with silhouette-based k selection, or HDBSCAN if paper count is small/variable per run — recommend HDBSCAN since discovery runs may return anywhere from 0 to ~30 papers and fixed-k doesn't generalize).
3. For each cluster, call LLM once with the member papers' `method`/`approach_type` values to generate a short `cluster_label`.
4. Detect boundary cases (papers whose embedding sits near a cluster decision boundary, e.g. cosine similarity to two centroids within a small delta) and mark `is_boundary_case = true`; such papers may appear as members of more than one cluster row.

**Edge cases to handle:**

- Fewer than 3 papers with non-null `approach_type` → skip clustering, put all papers in a single `"Ungrouped"` cluster rather than forcing a meaningless split
- All papers have identical `approach_type` text → single cluster, valid

**Important business rules that must not be violated:**

- Clustering must run only on Step 1 output; it must not re-read abstracts directly
- Cluster labels are LLM-generated text, not another extractive field — do not require `sentence_id` for `cluster_label`

### Flow: Comparison Table Generation (Step 3)

1. Pure data transform: for each cluster, build one row per paper using already-extracted `PaperExtractionModel` + `PaperExtractionResultModel` fields.
2. LLM is used **only** to decide column presentation order / labels if the client requests a formatted Markdown table; the underlying values are never re-generated by the LLM.
3. Each cell embeds `{value, source_sentence_id, source_paper_doi}`.

**Edge cases to handle:**

- A field is `null` for a given paper → render cell as `"—"` (or `None` in JSON), not an empty string that could be misread as "confirmed absent"

**Important business rules that must not be violated:**

- No LLM call in this step may alter a field's value — extractive-first is a hard constraint, not a style preference, because the table is what Layer 3's Bibliographic Integrity check and the eventual user-facing UI both treat as ground truth alongside the narrative

### Flow: Narrative Synthesis Generation (Step 4)

1. Input to the LLM is **only** structured `PaperExtraction` + `ComparisonTable` data — never raw abstracts directly (this forces grounding through the already-verified structured layer, catching extraction errors early rather than letting the LLM re-derive from source text a second time with different phrasing).
2. Prompt constraints (all must be explicit in the system/user prompt, not assumed):
   - Every sentence must be self-contained (no "this method", "both studies" without naming the paper)
   - Every sentence must carry at least one `[P_id]` marker referencing `public_paper_ref`
   - The LLM must not introduce any fact, number, or claim not present in the structured input
3. Split the generated narrative into sentences, persist each as a `NarrativeSentenceModel` row with parsed `cited_paper_refs`.

**Edge cases to handle:**

- LLM output contains a `[P_id]` not present in any `PaperExtractionModel.public_paper_ref` for this run → treat as a **generation error**, not a downstream concern; retry generation once, then fail the run with `NarrativeGenerationError` if it recurs (do not silently pass an invalid marker to Layer 3 — Layer 3's Bibliographic Integrity Check exists to catch citation drift from _source data_, not from Layer 2's own generation bugs)
- A sentence has zero `[P_id]` markers → reject/regenerate that sentence; a synthesis narrative sentence with no citation has no place in an evidence-grounded pipeline

**Important business rules that must not be violated:**

- Narrative generation must never read `PaperModel.abstract` directly — only the Step 1/3 structured outputs, to keep a single controlled point of grounding
- `[P_id]` markers must resolve to `public_paper_ref`, not to `paper_doi` directly (keeps citation markers short/stable and decouples display identifiers from the canonical key)

### Flow: Self-Consistency Flag (Step 5)

1. For each `NarrativeSentenceModel`, attempt to extract a numeric claim (regex for percentages/decimals/common metric patterns).
2. If found, look up the corresponding `PaperExtractionResultModel.value` for the cited paper(s) and compare after normalizing both to float where possible.
3. If a rule-based numeric mismatch is found → `FLAGGED_INCONSISTENT` with a specific detail message.
4. If no numeric claim is extractable but the sentence makes a qualitative claim (contribution/approach description) → LLM-as-judge compares sentence against the structured `contribution`/`method` field text.
5. Sentences with no comparable claim at all → `NOT_APPLICABLE`.

**Edge cases to handle:**

- Value format mismatch (e.g. abstract says `"F1 0.89"`, narrative says `"89%"`) → attempt unit-aware normalization before flagging; if normalization is ambiguous, flag as `FLAGGED_INCONSISTENT` with detail noting the ambiguity rather than silently passing it (favor over-flagging here; false positives are cheap to review, false negatives defeat the point of this step)

**Important business rules that must not be violated:**

- This step is diagnostic only — it must not modify or delete the narrative sentence. Flags are metadata for Layer 3 and for human review, not an auto-correction mechanism.

---

## 8. Progress Tracking

### ✅ Completed

- [x] None — this module has not been started

### 🚧 In progress

- [ ] This specification document (pre-implementation)

### 📋 Planned but not started

- [ ] `synthesis` module scaffold (router, service, repository, schemas, exceptions, components/)
- [ ] `SynthesisRunModel`, `PaperExtractionModel`, `PaperExtractionResultModel`, `ExtractionClusterModel`, `ExtractionClusterMemberModel`, `NarrativeSentenceModel` SQLAlchemy models + Alembic migrations
- [ ] Step 1: Structured Extractor component (LLM structured output, sentence-indexed provenance)
- [ ] Step 2: Extraction Clusterer component (shared embedding provider + HDBSCAN + LLM labeling)
- [ ] Step 3: Comparison Table Builder component (pure transform)
- [ ] Step 4: Narrative Synthesizer component (grounded generation, citation validation)
- [ ] Step 5: Consistency Checker component (rule-based + LLM-as-judge fallback)
- [ ] `POST /api/v1/synthesis-runs` and `GET /api/v1/synthesis-runs/{id}` routes
- [ ] Unit/integration tests

### ❌ Considered but intentionally not implemented

- [ ] `limitation` field in `PaperExtractionModel` — reason: abstracts rarely state limitations; forcing this field is a hallucination vector (project decision, 2026-07-28)
- [ ] Full-text parsing / PDF ingestion for this module — reason: project scope decision to remain abstract-only; not deferred, cancelled
- [ ] Sentence-level retrieval/re-ranking within a single abstract before Step 5 comparison — reason: abstracts are short enough (~4-8 sentences) that a retrieval step over them adds latency and a new failure mode without improving accuracy over reading the full abstract directly

---

## 9. Testing

- **Available test types:** unit, integration (target — none exist yet)
- **Test location:** `tests/unit/modules/synthesis/`
- **Command for running this module's tests:**

```bash
pytest tests/unit/modules/synthesis
```

- **Current / target coverage:**
  - Current: none
  - Target: per-component unit tests for each of the 5 steps (especially provenance invariant checks in Step 1 and citation-marker validation in Step 4, since these are the two places a silent failure would be hardest to detect downstream), plus one integration test that runs a full discovery run's output through all 5 steps end-to-end

---

## 10. Module-Specific Conventions

- Module-specific naming conventions:
  - Public synthesis run IDs: `SR-...` (mirrors discovery's `DR-...`)
  - Per-run citation markers: `P1`, `P2`, ... (`public_paper_ref`), stable within one synthesis run only — do not reuse across runs or treat as a global paper identifier (that remains `paper_doi`)
  - Canonical paper identity inherited from Layer 1: always `paper_doi`, never a newly minted `paper_id`
  - Provenance field naming: `sentence_id` (abstract-only), not `passage_id` — the latter would imply full-text passage tracking this module does not do
- Module-specific error handling:
  - `ExtractionProvenanceError` — raised when a non-null extracted field lacks a valid `sentence_id`
  - `NarrativeGenerationError` — raised when generated narrative contains an unresolvable `[P_id]` or an uncitable sentence, after one retry
  - Follow discovery's pattern: these subclass the shared `VeraException` base and bubble to the Global Exception Handler (HTTP 500/502 with structured JSON), no module-local try/except swallowing
- Module-specific validation rules:
  - A synthesis run requires a `discovery_run_id` referencing a run with status `COMPLETED` or `COMPLETED_WITH_WARNINGS`
  - Every non-null scalar field in `PaperExtractionModel` must have a non-null corresponding `*_sentence_id`
  - Every `NarrativeSentenceModel` must have at least one entry in `cited_paper_refs`

---

## 11. Notes for AI Agents Working on This Module

- Before making changes, read Section 5 (Public API / Interface) — `SynthesisRunResult` is the real contract Layer 3 depends on; the REST shape is secondary.
- This module must only read from Layer 1 tables (`papers`, `discovery_papers`, `discovery_runs`) — never write to them, and never call `arxiv_client` / `semantic_scholar_client` directly. If a task seems to require fresh external data, it does not belong in this module.
- Treat `sentence_id` provenance as a hard invariant, not a best-effort field. When in doubt between "leave it null" and "guess a value," always leave it null — Layer 3's entire verification design assumes Layer 2 provenance is trustworthy.
- Do not add the `limitation` field back to `PaperExtractionModel` without an explicit, separate project decision — this was deliberately cut for the abstract-only scope.
- Keep Step 3 (comparison table) free of any LLM-authored values — if a future request asks the table to "summarize" or "clean up" a cell's content, push back the way this document does: that belongs in the narrative step, not the table step.
- After completing a task, update Section 8 (Progress Tracking) here and, if the module's status changes materially, update the `synthesis` row in the project overview's module table (Section 6).
