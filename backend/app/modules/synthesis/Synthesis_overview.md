# Synthesis Module — Overview

> Place this file at `app/modules/synthesis/Synthesis_overview.md`. Link it from the project overview's module table (section 6) once created.
> Updated: `2026-08-07` — Last updated by: `@codex`

---

## 1. One-Minute Summary (TL;DR)

- **What this module does:** The `synthesis` module consumes a completed Layer 1 discovery run (ranked `PaperModel` records keyed by canonical DOI, abstract-only) and produces, per paper, a structured `PaperExtraction` (method / approach_type / dataset / metric / result / contribution, each field traceable to a sentence in the abstract), groups papers into approach clusters, generates a structured comparison table, generates a citation-marked narrative synthesis, and flags internal numeric inconsistencies between the narrative and the structured extraction — all before any claim reaches Layer 3.
- **Why it exists / the problem it solves:** It is the second stage of the VERA pipeline: it turns a ranked list of abstracts into evidence-grounded, provenance-tagged synthesis output, so Layer 3 verification never has to re-derive facts from raw text — it only has to check claims against structured, already-sourced data.
- **Status:** 🚧 In progress (Steps 1–4 Implemented & Validated with 35 passing unit tests)
- **Importance / risk if modified incorrectly:** This module is the evidence backbone for Layer 3. If provenance (`sentence_id`) is lost or field values are hallucinated here, every downstream verification label (`SUPPORTED` / `UNSUPPORTED` / etc.) becomes meaningless regardless of how well Layer 3 is implemented. Treat provenance correctness as a harder requirement than narrative fluency.

---

## 2. Scope & Responsibilities

- **This module is responsible for:**
  - Reading candidate paper metadata (`PaperInputSchema` / discovery ranked papers) as its primary input source
  - Per-paper structured extraction from **abstract text only** (no PDF, no full-text parsing, no external fetch)
  - Sentence-level provenance tagging (`sentence_id`) for every extracted field
  - Clustering papers by `approach_type` / `method` similarity via HDBSCAN dense embeddings
  - Generating a structured, extractive (non-LLM-authored-values) comparison table (100% rule-based data transform)
  - Generating a citation-marked (`[P_id]`) narrative synthesis grounded strictly in extracted structured data via a single LLM call with drop-and-warn validation
  - Self-consistency checking between narrative claims and structured `result` values (Step 5)
  - Persisting all of the above so Layer 3 can read it without recomputation
- **This module is NOT responsible for:**
  - PDF parsing, full-text retrieval, or full-text availability checks (explicitly out of scope — Layer 1 is abstract-only by current project decision, not deferred, **cancelled**)
  - Fetching data from arXiv / Semantic Scholar / any external API (all data must already exist in input metadata)
  - Claim segmentation, decontextualization, entailment judging, or conflict detection (Layer 3)
  - Re-ranking or re-deduplicating papers (already final from Layer 1 — synthesis must not silently drop or reorder ranked papers)
  - Modifying `PaperModel`, `DiscoveryPaperModel`, or any Layer 1 table
  - Client-facing auth/session management
- **Dependencies:** `app.core`, `app.shared`, `app.db`, `app.infrastructure.llm`, `litellm`, `sentence-transformers` (reused from discovery's embedding provider for clustering), `scikit-learn` (for `sklearn.cluster.HDBSCAN`), Pydantic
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
├── Synthesis_overview.md
└── components/
    ├── structured_extractor.py      # Step 1 (Implemented)
    ├── paper_clusterer.py           # Step 2 (Implemented - HDBSCAN + LLM labeling)
    ├── comparison_table_builder.py  # Step 3 (Implemented - Rule-based transform)
    ├── narrative_synthesizer.py     # Step 4 (Implemented - Single call + Drop-and-Warn)
    └── consistency_checker.py       # Step 5 (Planned)
```

- **Entry-point file or directory:** `app/modules/synthesis/router.py` and `app/modules/synthesis/service.py`
- **Module-specific configuration file, if any:** Configuration inherited from `app/config.py` (`settings.CHEAP_LLM_MODEL`).

---

## 4. Internal Architecture & Patterns

- **Applied patterns:** Service Layer + componentized workflow stages (mirrors discovery's pattern), sequential per-paper processing for Step 1 to bound LLM context and simplify error isolation.
- **Internal flow diagram:**

```text
FastAPI Route (POST /api/v1/synthesis/run)
    -> Synthesis Service (SynthesisService.run)
        -> Structured Extractor        (Step 1: per paper, sequential)
        -> Paper Clusterer             (Step 2: HDBSCAN + shared BGE v1.5 + LLM labeling)
        -> Comparison Table Builder    (Step 3: pure 100% rule-based transform, no LLM)
        -> Narrative Synthesizer       (Step 4: single LLM call + Drop-and-Warn Checks A/B)
        -> Consistency Checker         (Step 5: rule-based + LLM-as-judge fallback)
```

- **Libraries or packages specific to this module:** `sentence-transformers` (reused embedding provider singleton from discovery for Step 2 clustering), `scikit-learn` (`sklearn.cluster.HDBSCAN`), `litellm`.
- **Abstract-Only Mode Note:** All extraction, clustering, table-building, and narrative generation operate exclusively on the `abstract` field of candidate papers. Provenance identifiers are `sentence_id` (0-indexed sentence within abstract), not `passage_id`.

---

## 5. Public API / Interface

### REST Endpoints

| Method | Path | Description | Auth required |
| ------ | ---- | ----------- | ------------- |
| POST | `/api/v1/synthesis/extract` | Step 1: Perform LLM-based structured extraction per paper abstract | None (dev/MVP) |
| POST | `/api/v1/synthesis/run` | Run complete synthesis workflow (Step 1 -> Step 2 -> Step 3 -> Step 4) | None (dev/MVP) |
| POST | `/api/v1/synthesis-runs` | Create and execute synthesis run for discovery run ID (Production DB target) | Not defined yet |
| GET | `/api/v1/synthesis-runs/{id}` | Retrieve stored synthesis result | Not defined yet |

Request body for `POST /api/v1/synthesis/run` (MVP mode):

```json
{
  "papers": [
    {
      "paper_doi": "10.48550/arXiv.2301.00001",
      "title": "VERA: Evidence-Grounded Scientific Claim Verification System",
      "abstract": "Abstract text here...",
      "public_paper_ref": "P1",
      "citation_count": 120,
      "published_date": "2024-01-15",
      "rank_position": 1
    }
  ]
}
```

### Response DTO (`SynthesisResponse`):

```python
class SynthesisResponse(BaseModel):
    status: Literal["COMPLETED", "COMPLETED_WITH_WARNINGS", "FAILED"] = "COMPLETED"
    extractions: List[PaperExtraction] = Field(default_factory=list)
    clusters: List[ExtractionCluster] = Field(default_factory=list)
    comparison_table: ComparisonTable = Field(default_factory=ComparisonTable)
    narrative: NarrativeSynthesis = Field(default_factory=NarrativeSynthesis)
    warning_data: Optional[Dict[str, Any]] = None
```

---

## 6. Detailed Data Model (DTO Schemas)

### Entity: `PaperInputSchema`
| Field | Type | Required | Notes |
| ----- | ---- | -------- | ----- |
| `paper_doi` | string | ✅ | Canonical DOI identifier |
| `title` | string | ✅ | Paper title |
| `abstract` | string | ⛔ | Abstract text (nullable) |
| `public_paper_ref` | string | ⛔ | Display reference (e.g. `P1`, `P2`) |
| `citation_count` | int | ⛔ | Citation count for recency/influence ranking |
| `published_date` | string | ⛔ | Publication date (YYYY or YYYY-MM-DD) |
| `rank_position` | int | ⛔ | Discovery rank position used for tie-breaking |

### Entity: `PaperExtraction`
| Field | Type | Required | Notes |
| ----- | ---- | -------- | ----- |
| `paper_doi` | string | ✅ | Canonical paper DOI |
| `public_paper_ref` | string | ✅ | Display reference (`P1`, `P2`) |
| `method` | string | ⛔ | Core methodology |
| `method_sentence_id` | int | 0-indexed sentence provenance in abstract |
| `approach_type` | string | ⛔ | High-level paradigm/category |
| `approach_type_sentence_id` | int | ⛔ | Sentence provenance |
| `dataset` | string | ⛔ | Primary dataset benchmarked |
| `dataset_sentence_id` | int | ⛔ | Sentence provenance |
| `metric` | string | ⛔ | Primary evaluation metric |
| `metric_sentence_id` | int | ⛔ | Sentence provenance |
| `contribution` | string | ⛔ | Key finding summary |
| `contribution_sentence_id` | int | ⛔ | Sentence provenance |
| `results` | list[PaperExtractionResult] | ✅ | Quantitative result items |
| `extraction_confidence` | string | ✅ | `HIGH` / `LOW` (LOW if $\ge 3$ scalar fields null) |

**Note:** `limitation` field is explicitly **excluded** per project decision.

### Entity: `ExtractionCluster` & `ExtractionClusterMember`
- `ExtractionClusterMember`: `paper_doi: str`, `public_paper_ref: str`, `is_boundary_case: bool`
- `ExtractionCluster`: `cluster_label: str` (LLM-assigned 3-6 word description), `cluster_order: int`, `members: list[ExtractionClusterMember]`

### Entity: `ComparisonTable`
- `ComparisonTableEntry`: `value: str`, `condition: Optional[str]`, `source_sentence_id: int`, `source_paper_doi: str`, `public_paper_ref: str`
- `ComparisonSubGroup`: `metric_name: str`, `dataset: Optional[str]`, `comparable: bool` (true if $\ge 2$ distinct papers), `entries: list[ComparisonTableEntry]`
- `ClusterComparisonTable`: `cluster_label: str`, `sub_groups: list[ComparisonSubGroup]`
- `ComparisonTable`: `clusters: list[ClusterComparisonTable]`

### Entity: `NarrativeSynthesis` & `NarrativeSentence`
- `NarrativeSentence`: `sentence_order: int`, `sentence_text: str` (with `[P_id]` markers), `cited_paper_refs: list[str]`
- `NarrativeSynthesis`: `text: str`, `sentences: list[NarrativeSentence]`, `excluded_sentences: list[dict]`, `missing_papers: list[str]`

---

## 7. Detailed Business Flows

### Flow: Structured Extraction (Step 1)
1. Split abstract into 0-indexed sentences (`tokenize_abstract`).
2. Send prompt to LLM requiring extraction of `method`, `approach_type`, `dataset`, `metric`, `contribution`, and `results` array, each with `sentence_id`.
3. Validate `sentence_id` provenance (non-null value must have `sentence_id`). Clamp out-of-bounds IDs to `None` with log warning.
4. Calculate `extraction_confidence` (`LOW` if $\ge 3$ scalar fields null, else `HIGH`).

### Flow: Grouping & Clustering (Step 2)
1. Filter eligible papers (`approach_type != null`).
2. Concatenate `method + " " + approach_type` and embed using shared `BGE v1.5` `EmbeddingProviderFactory` singleton.
3. Run **HDBSCAN** (`metric="cosine"`, `min_cluster_size=2`, `min_samples=1`, `cluster_selection_epsilon=0.15`).
4. **Boundary Case Detection:** Compute centroid cosine similarity; mark `is_boundary_case=True` if delta similarity to second-best centroid is $\le 0.05$.
5. **Representative Member Selection:** Rank members by `0.5 * recency_score + 0.5 * citation_score` (tie-breaker: `rank_position`). Select top 5 for LLM labeling.
6. **Cluster Labeling:** Call LLM once per cluster to generate a short noun phrase (3-6 words).
7. Noise (`-1`) and `approach_type = null` papers are routed to fixed `"Ungrouped"` cluster. Short-circuit to `"Ungrouped"` if $< 3$ papers have non-null `approach_type`.

### Flow: Comparison Table Generation (Step 3)
1. **100% Rule-based data transform** (zero LLM calls).
2. For each cluster, group `results` by normalized `(metric_name.strip().lower(), (dataset or "").strip().lower())`.
3. Mark `comparable: true` if sub-group contains entries from **2 or more distinct papers**, else `comparable: false`.
4. Preserve original casing for `metric_name` and `dataset` display.

### Flow: Narrative Synthesis Generation (Step 4)
1. **Single LLM Call:** Single prompt call for full synthesis run receiving `extractions` + `comparison_table` (never raw abstracts directly).
2. **Prompt Constraints:**
   - Mandatory `[P_id]` citation markers in every sentence.
   - Sub-group comparative narration (`comparable: true` allows direct numeric comparisons; `comparable: false` narrates in own context).
   - Research-gap framing when a cluster has $\ge 2$ non-overlapping `comparable: false` sub-groups.
   - Individual non-comparative narration for `"Ungrouped"`.
3. **Drop-and-Warn Sentence Validation:**
   - **Check A:** Must contain $\ge 1$ `[P_id]` marker. If missing -> drop sentence, log warning in `excluded_sentences` (`MISSING_CITATION_MARKER`).
   - **Check B:** Every `[P_id]` marker must resolve to a valid `public_paper_ref` in run. If invalid (e.g. `[P99]`) -> drop sentence, log warning in `excluded_sentences` (`UNRESOLVED_CITATION_MARKER`).
   - No per-sentence retry/regeneration.
4. **Coverage Check:** Identifies papers with 0 surviving sentences citing them and adds to `missing_papers` (`papers_missing_from_narrative`).
5. **Status Determination:** Sets `status = "COMPLETED_WITH_WARNINGS"` if excluded sentences, missing papers, excluded papers, or low-confidence extractions exist, else `"COMPLETED"`.

---

## 8. Progress Tracking

### ✅ Completed
- [x] Step 1: Structured Extractor component (`structured_extractor.py`, sentence provenance, confidence rating)
- [x] Step 2: Extraction Clusterer component (`paper_clusterer.py`, HDBSCAN + BGE v1.5 + recency ranking + boundary detection + LLM labeling)
- [x] Step 3: Comparison Table Builder component (`comparison_table_builder.py`, 100% rule-based data transform)
- [x] Step 4: Narrative Synthesizer component (`narrative_synthesizer.py`, single LLM call + Drop-and-Warn Checks A/B + coverage check)
- [x] Prompts externalization (`app/prompts/synthesis/`)
- [x] Unit test suite (**35 passing unit tests**)

### 🚧 In progress
- [ ] Step 5: Consistency Checker component (`consistency_checker.py`, rule-based numeric check + LLM-as-judge fallback)

### 📋 Planned but not started
- [ ] SQLAlchemy DB Models & Alembic migrations (`SynthesisRunModel`, `PaperExtractionModel`, etc.)

---

## 9. Testing

- **Test location:** `tests/unit/modules/synthesis/`
- **Command:**

```bash
poetry run pytest tests/unit/modules/synthesis
```

- **Current coverage:** 35 unit tests passing across Step 1, Step 2, Step 3, and Step 4 components.
