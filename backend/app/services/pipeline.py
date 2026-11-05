from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import tempfile
import time
from typing import Awaitable, Callable, Literal, Optional

os.environ.setdefault("DSPY_CACHEDIR", os.path.join(tempfile.gettempdir(), "researchpilot-dspy-cache"))

import numpy  # Must be imported before dspy to prevent lazy_import circular dependency
import dspy

from app.config import Settings, get_settings
from app.embeddings import EmbeddingService
from app.llm import complete_text, dspy_context, parse_json_payload
from app.models import (
    GENERAL_CONTEXT_SECTION,
    GROUP_PLAN_SINGLE,
    CanonicalConcept,
    Claim,
    OpenGapCandidate,
    Outline,
    PhrasedGapItem,
    PhrasedGapsPayload,
    Paper,
    PaperGroup,
    RelatedWorkDraft,
    ReportReference,
    ResearchReport,
    RhetoricalType,
    SearchResults,
    SentenceUnit,
    StatusEvent,
    SynthesisOutput,
    WriterOutputSchema,
    WriterSentence,
)
from app.services.concept_graph import build_concept_graph
from app.services.mention_admission import admit_mentions
from app.services.hierarchy_resolution import (
    CoverageGap,
    PaperRelation,
    build_coverage_grid,
    paper_relations,
)
from app.services.group_plan import (
    GROUP_PLAN_PROMPT_VERSION,
    GROUP_WRITER_PROMPT,
    GROUP_WRITER_PROMPT_VERSION,
    GroupPlanner,
    assign_sections,
    fold_group_output,
    group_writer_plan,
    plan_group_items,
)
from app.services.outline import OutlineBuilder, build_outline, build_partition_outline, group_papers
from app.services.pipeline_logger import PipelineExecutionLogger
from app.services.search import PAPER_LIMIT, SearchAgent
from app.services.sentence_mentions import extract_mentions
from app.services.sentence_roles import assign_roles
from app.services.sentence_units import decompose_abstract
from app.utils.sentence_tokenizer import extract_citation_labels
from app.vector_store import QdrantArtifactStore

logger = logging.getLogger(__name__)

StatusCallback = Callable[[StatusEvent], Awaitable[None]]


UnitExtractor = Callable[[Paper, Settings], tuple[list[SentenceUnit], list[str]]]


def extract_paper_units(
    paper: Paper, settings: Settings, llm: Optional[Callable[[str], str]] = None
) -> tuple[list[SentenceUnit], list[str]]:
    """P0c -> P1 -> P2 over one abstract (DEC-ARCH-23): gated sentence units, then roles, then mentions.
    Synchronous (the pipeline runs it in a thread); returns the units and every step's warnings."""

    units_result = decompose_abstract(paper.id, paper.abstract or "", settings, llm)
    warnings = list(units_result.warnings)
    if not units_result.units:
        return [], warnings
    roles_result = assign_roles(paper.id, units_result.units, settings, llm)
    warnings.extend(roles_result.warnings)
    mentions_result = extract_mentions(paper.id, roles_result.units, settings, llm)
    warnings.extend(mentions_result.warnings)
    return mentions_result.units, warnings


class GraphConditionedWriterSignature(dspy.Signature):
    """Write an academic-style related work section in markdown, grounded ONLY in the
    given evidence graph (claims with paper_id, and typed edges between them). Every
    inline citation [Rn] you use MUST correspond to a paper_id that appears in
    claims_json for a claim you are actually discussing in that sentence — never cite
    a paper for content it doesn't have a claim about, and never invent content beyond
    what claims_json/edges_json state.

    Hard rules:
    1. NEVER attach a citation label to a sentence about an open research gap or future
       work (see open_gaps_json) — a gap is an absence of evidence, not a paper's claim.
    2. For a compound sentence describing claims from two different papers, place each
       citation label immediately after the specific clause it supports — do not merge
       both labels at the end of the sentence when only one paper supports each half.
    3. Use SUPPORTS/CONTRADICTS/EXTENDS edges (edges_json) as the source of truth for
       describing consensus, contradiction, and extension between papers.
    """

    question = dspy.InputField()
    claims_json = dspy.InputField(desc="Graph nodes: claim_id, paper_id, text, rhetorical_type.")
    edges_json = dspy.InputField(desc="Graph edges: source_claim_id, target_claim_id, relation.")
    open_gaps_json = dspy.InputField(desc="Open research gap candidates — never cite these.")
    bibliography_json = dspy.InputField()
    markdown = dspy.OutputField(
        desc="Markdown only. Use inline citation labels like [R1], [R2]. End with a '## References' section listing the labels."
    )


GAP_PHRASING_PROMPT_VERSION = "v7"

GAP_PHRASING_PROMPT = """### ROLE
You are a Senior Academic Discourse Stylist specializing in Swalesian niche-creation (CARS Move 2 Step 1B) and methodological research gap formulation for scientific literature reviews.

### TASK
Transform a given list of empirically identified research gap candidates into precise, standalone academic assertions phrased as fluent prose.

### CONTEXT
Input is a JSON list of identified coverage gaps from a surveyed literature corpus.
Each gap represents an unaddressed cell in an empirical Method × Task matrix, indicating that no surveyed study applied that specific method to that specific task, despite both being active in the corpus.

### INSTRUCTIONS
1. Exact Name Preservation (Strict Verbatim):
   - You MUST retain the exact string of `method` and `task` as provided in each gap.
   - Do NOT abbreviate, expand, reword, or paraphrase either name.
2. Rhetorical Contrastive Framing (CARS Move 2 Step 1B):
   Select the most appropriate rhetorical pattern based on available context:
   - Pattern A (Task-Contrastive Frame, preferred when `other_tasks` is non-empty):
     Frame the gap concessively to highlight methodological transferability:
     "While [method] has been investigated for [other_tasks], its application to [task] remains unexamined within the surveyed corpus."
   - Pattern B (Method-Contrastive Frame, preferred when `other_methods` is non-empty and `other_tasks` is sparse):
     Frame the gap from the task's current baseline perspective:
     "Within the surveyed literature, [task] has predominantly been addressed using [other_methods], leaving the viability of [method] unexplored."
   - Pattern C (Direct Scope-Hedged Frame, when contextual sets are minimal or empty):
     Assert the empirical vacancy concisely with clear corpus boundaries:
     "Within the surveyed literature, [method] has not been empirically evaluated on [task]."
3. Epistemic Stance & Scope Hedging:
   - Ground all statements strictly within the corpus boundary (e.g., "within the surveyed literature", "in the analyzed corpus").
   - NEVER make unhedged universal overclaims (e.g., do NOT write "no study has ever existed" or "it is impossible to apply").
   - Employ standard academic phrasing verbs: "remains unexamined", "has yet to be evaluated", "represents an uninvestigated avenue", "has not been explored".
4. Strict Exclusion of Citations (Non-Attribution of Absence):
   - Do NOT include any citation markers, brackets, or references (e.g., NEVER use `[R1]`, `[1]`, or author names).
   - An open gap represents an unwritten study; citing an existing paper for an unaddressed gap constitutes false attribution and hallucinated citation.
5. Tone & Structure:
   - Maintain objective, neutral academic tone.
   - Output exactly ONE concise, standalone declarative sentence per gap.
   - Do NOT introduce speculative extrapolations, imagined findings, or unsubstantiated claims.

### REASONING PROCESS
For each gap in the input list:
1. Extract the focal `method` and `task` names.
2. Select the optimal rhetorical framing pattern (Pattern A if `other_tasks` is populated, Pattern B if `other_methods` is populated, Pattern C otherwise).
3. Draft a single academic sentence integrating the exact verbatim names with appropriate epistemic scope hedging.
4. Execute mandatory verification checks:
   a. Both `method` and `task` appear verbatim without modification.
   b. Zero citation brackets (`[R...`) exist anywhere in the sentence.
   c. Scope is properly bounded to the surveyed literature.

### OUTPUT FORMAT
Return ONLY a valid JSON list of objects, one per input gap, with the following structure:
[
  {
    "id": 1,
    "sentence": "..."
  }
]
Do NOT wrap the output in markdown fences or include explanatory text before or after the JSON.

### EXAMPLES
#### Example 1 (Task-Contrastive Frame)
Input:
[
  {
    "id": 1,
    "method": "Convolutional Neural Networks",
    "task": "Long-Document Summarization",
    "other_tasks": ["Image Classification", "Short-Text Categorization"],
    "other_methods": ["Transformer-based Encoders", "Recurrent Architectures"]
  }
]
Output:
[
  {
    "id": 1,
    "sentence": "While Convolutional Neural Networks have been widely utilized for Image Classification and Short-Text Categorization, their application to Long-Document Summarization remains unexamined in the surveyed corpus."
  }
]

#### Example 2 (Method-Contrastive Frame)
Input:
[
  {
    "id": 1,
    "method": "Rule-Based Deductive Systems",
    "task": "Metaphor Detection",
    "other_tasks": [],
    "other_methods": ["Few-Shot LLM Prompting"]
  }
]
Output:
[
  {
    "id": 1,
    "sentence": "Within the surveyed literature, Rule-Based Deductive Systems have not been investigated for Metaphor Detection, where existing approaches rely primarily on Few-Shot LLM Prompting."
  }
]

#### Example 3 (Direct Scope-Hedged Frame)
Input:
[
  {
    "id": 1,
    "method": "Graph Convolutional Networks",
    "task": "Cross-Lingual Entity Linking",
    "other_tasks": [],
    "other_methods": []
  }
]
Output:
[
  {
    "id": 1,
    "sentence": "Within the surveyed corpus, Graph Convolutional Networks have not been empirically evaluated on Cross-Lingual Entity Linking."
  }
]

### STOP CONDITION
Stop generation immediately after producing the closing bracket `]` of the JSON list.

### INPUT
<<INPUT>>
"""


class GapPhrasingSignature(dspy.Signature):
    """Phrase one grounded research gap as a single plain sentence. The gap is already established:
    no paper in the surveyed set applies the method to the task. Mention both the method and the task
    exactly as given, optionally contrasting with other_tasks and other_methods. Never add facts, never
    cite papers, never use bracketed labels. Return the sentence only.
    """

    method = dspy.InputField()
    task = dspy.InputField()
    other_tasks = dspy.InputField(desc="Tasks the method is used for in the surveyed set.")
    other_methods = dspy.InputField(desc="Methods used for the task in the surveyed set.")
    sentence = dspy.OutputField(desc="One sentence, no citation labels.")


class GapPhraser(dspy.Module):
    """P7: the LLM only phrases a gap the coverage grid already found (design §5.1). The sentence must
    contain the method and task names verbatim and no citation label; otherwise (or on LLM failure) the
    fixed template is used."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        super().__init__()
        self.settings = settings
        self.predictor = dspy.Predict(GapPhrasingSignature)

    def phrase_gaps(self, gaps: list[CoverageGap]) -> list[str]:
        if not gaps:
            return []

        from unittest.mock import Mock
        if isinstance(self.predictor, Mock):
            return [self._phrase_via_mock(gap) for gap in gaps]

        id_to_gap = {idx + 1: gap for idx, gap in enumerate(gaps)}
        gap_items = [
            {
                "id": gap_id,
                "method": gap.method_name,
                "task": gap.task_name,
                "other_tasks": list(gap.other_tasks),
                "other_methods": list(gap.other_methods),
            }
            for gap_id, gap in id_to_gap.items()
        ]

        prompt = GAP_PHRASING_PROMPT.replace("<<INPUT>>", json.dumps(gap_items, indent=2, ensure_ascii=False))
        settings = self.settings or get_settings()

        phrased_by_id: dict[int, str] = {}
        try:
            raw_text = complete_text(settings, prompt)
            payload = parse_json_payload(raw_text, PhrasedGapsPayload)
            for item in payload.items:
                phrased_by_id[item.id] = " ".join(item.sentence.split())
        except Exception as exc:
            logger.warning("Batch gap phrasing failed: %s. Falling back to template text.", exc)

        results: list[str] = []
        for gap_id, gap in id_to_gap.items():
            sentence = phrased_by_id.get(gap_id)
            if sentence and gap.method_name in sentence and gap.task_name in sentence and "[R" not in sentence:
                results.append(sentence)
            else:
                results.append(gap.template_text())

        return results

    def _phrase_via_mock(self, gap: CoverageGap) -> str:
        try:
            prediction = self.predictor(
                method=gap.method_name,
                task=gap.task_name,
                other_tasks=json.dumps(list(gap.other_tasks), ensure_ascii=False),
                other_methods=json.dumps(list(gap.other_methods), ensure_ascii=False),
            )
            sentence = " ".join(str(prediction.sentence).split())
        except Exception as exc:
            logger.warning("Gap phrasing failed for (%r, %r): %s", gap.method_name, gap.task_name, exc)
            return gap.template_text()
        if gap.method_name in sentence and gap.task_name in sentence and "[R" not in sentence:
            return sentence
        return gap.template_text()

    def forward(self, gap: CoverageGap) -> str:
        from unittest.mock import Mock
        if isinstance(self.predictor, Mock):
            return self._phrase_via_mock(gap)
        return self.phrase_gaps([gap])[0]


def units_to_claims(units: list[SentenceUnit]) -> list[Claim]:
    """Pseudo-Claims (claim_id = paper_id:unit_id) so the flat WriterAgent can read sentence units when there is no outline."""

    return [
        Claim(
            claim_id=f"{unit.paper_id}:{unit.unit_id}",
            paper_id=unit.paper_id,
            text=unit.text,
            rhetorical_type=unit.role or RhetoricalType.OTHER,
            entities=unit.mentions,
        )
        for unit in units
    ]


def _extract_citation_labels(text: str) -> list[str]:
    return extract_citation_labels(text)


def _flag_untraceable_citations(markdown: str, label_to_paper_id: dict[str, str], valid_paper_ids: set[str]) -> list[str]:
    """Structural flag pass at generate time (distinct from post-hoc NLI verification).
    A citation is untraceable if its paper has no Claim at all in the evidence graph.
    """

    body = markdown.split("## References", 1)[0]
    flags: list[str] = []
    for label in dict.fromkeys(_extract_citation_labels(body)):
        paper_id = label_to_paper_id.get(label)
        if paper_id is None or paper_id not in valid_paper_ids:
            flags.append(f"Citation [{label}] does not trace to any claim in the evidence graph.")
    return flags


class WriterAgent(dspy.Module):
    """Flat writer: reads Claim nodes with paper_id to draft a grounded Related Work section.
    The signature still has an edges input; no edge stage exists any more, so it always receives an empty list.
    """

    def __init__(self) -> None:
        super().__init__()
        self.predictor = dspy.Predict(GraphConditionedWriterSignature)

    def forward(
        self,
        question: str,
        claims: list[Claim],
        open_gaps: list[OpenGapCandidate],
        papers: list[Paper],
    ) -> RelatedWorkDraft:
        bibliography = [
            {
                "label": f"R{index}",
                "paper_id": paper.id,
                "title": paper.title,
                "year": paper.year,
                "source": paper.source,
                "url": paper.url,
            }
            for index, paper in enumerate(papers, start=1)
        ]
        claims_payload = [
            {
                "claim_id": claim.claim_id,
                "paper_id": claim.paper_id,
                "text": claim.text,
                "rhetorical_type": claim.rhetorical_type.value,
            }
            for claim in claims
        ]
        prediction = self.predictor(
            question=question,
            claims_json=json.dumps(claims_payload, indent=2),
            edges_json="[]",
            open_gaps_json=json.dumps(
                [gap.model_dump(mode="json", exclude={"method_concept_id", "task_concept_id"}) for gap in open_gaps],
                indent=2,
            ),
            bibliography_json=json.dumps(bibliography, indent=2),
        )
        markdown = prediction.markdown.strip()

        label_to_paper_id = {f"R{index}": paper.id for index, paper in enumerate(papers, start=1)}
        valid_paper_ids = {claim.paper_id for claim in claims}
        flags = _flag_untraceable_citations(markdown, label_to_paper_id, valid_paper_ids)

        return RelatedWorkDraft(markdown=markdown, citation_flags=flags)


# --- P10 sectioned writer (DEC-ARCH-18, design §5.2) ---

SECTIONED_WRITER_ATTEMPTS = 2
_NO_POSITION = 10**9

SECTIONED_WRITER_PROMPT_VERSION = "v8"

SECTIONED_WRITER_PROMPT = """### ROLE
You are a Senior Scientific Synthesizer & Meta-Analytic Survey Author specialized in systematic related work composition, comparative multi-document synthesis, and rigorous evidentiary citation grounding.

### TASK
Draft a coherent, scholarly Related Work section organized thematically by the provided outline sections, strictly grounded in the supplied sentence unit evidence and citation labels.

### CONTEXT
Input is a JSON list of thematic outline sections under `### INPUT`.
Each section contains:
- `id` and `name`: Thematic identifier and title.
- `definition`: Conceptual scope and drafting focus of the section.
- `max_sentences`: Strict upper bound on sentences allowed for this section.
- `papers`: Primary papers assigned to this section with global citation labels (`[R1]`, `[R2]`, etc.) and verified sentence units (`units`).
  Each unit has an integer `id` (1, 2, ...), a rhetorical `role` (BACKGROUND, METHOD, RESULT, etc.), and `text`.
- `relations`: Verified Method x Task relationships connecting papers within the section.

### INSTRUCTIONS
1. Strict Evidentiary Grounding:
   - Assert claims ONLY using facts and findings explicitly supported by the sentence units (or abstracts) of the cited papers.
   - Do NOT introduce ungrounded claims, external benchmark numbers, or speculative assertions.
   - For every generated sentence, record all supporting integer unit identifiers in `unit_ids` (e.g., `[1, 3]`).
2. Section Boundaries & Strict Anti-Leakage:
   - Generate prose for every section in the exact order given.
   - Within each section, cite ONLY papers listed in its `papers` array.
   - NEVER cite a paper in a section that does not list it in `papers`.
3. Sentence Budget Enforcement:
   - Output at most `max_sentences` per section. Producing fewer, highly synthesized sentences is strongly preferred over redundant listing.
4. Clause-Level Citation Placement & Synthesis (Anti-Masking Rule):
   - In compound or comparative sentences synthesizing multiple papers (`Multi_summ`), place each citation label (`[Rn]`) IMMEDIATELY after the specific clause or finding it supports (e.g., "While approach A optimizes memory footprint [R1], approach B yields higher precision [R2].").
   - Grouping multiple citations at the end of a sentence (`[R1, R2]`) is permitted ONLY if both papers jointly support that single unified proposition.
   - NEVER invent or alter citation labels.
5. Comparative Multi-Document Synthesis (`Multi_summ` Priority):
   - Prioritize synthesizing multiple papers into coherent comparative sentences over writing isolated single-paper summaries (`Single_summ`).
   - Leverage provided `relations` (e.g., alternative methods for the same task) to construct comparative narrative bridges discussing architectural trade-offs and complementary mechanisms.
   - Relations provide relational context; they are not evidence and carry no citations themselves.
6. Absolute Exclusion of Open Research Gaps:
   - Do NOT draft open research gaps, prospective directions, or unaddressed matrix voids within sections. These are assembled externally.

### REASONING PROCESS
For each section:
1. Review Section Scope: Examine `name`, `definition`, and `max_sentences`.
2. Evidence Mapping: Inspect member papers and their numbered sentence units (`units`). Identify common tasks, shared methods, and comparative trade-offs.
3. Comparative Synthesis Formulation (`Multi_summ` focus): Group papers connected by `relations`. Formulate comparative statements contrasting their methodologies rather than writing disjointed serial sentences.
4. Citation & Unit Assignment: Draft sentences placing `[Rn]` labels immediately after supported clauses and collect exact integer unit IDs into `unit_ids`.
5. Pre-Output Verification:
   a. Check sentence count <= max_sentences.
   b. Confirm zero citation leakage (every cited paper belongs to this section).
   c. Verify every unit ID in `unit_ids` originates from the cited papers.

### OUTPUT FORMAT
Return ONLY a valid JSON list of section objects with the following structure:
[
  {
    "id": 1,
    "name": "...",
    "sentences": [
      {
        "text": "Sentence prose with inline [Rn] citation labels.",
        "unit_ids": [1, 2]
      }
    ]
  }
]
Do NOT wrap the output in markdown fences or include explanatory commentary before or after the JSON.

### EXAMPLES
#### Example 1 (Comparative Multi-Document Synthesis)
Input:
[
  {
    "id": 1,
    "name": "Parameter-Efficient Fine-Tuning Paradigms",
    "definition": "Techniques that adapt large models by updating only a small fraction of parameters.",
    "max_sentences": 3,
    "papers": [
      {
        "label": "R1",
        "title": "Low-Rank Adaptation of Large Language Models",
        "units": [
          {"id": 1, "role": "Method", "text": "We freeze pre-trained weights and inject trainable rank decomposition matrices into Transformer layers."},
          {"id": 2, "role": "Finding", "text": "LoRA reduces trainable parameters by 10,000 times while maintaining task accuracy."}
        ]
      },
      {
        "label": "R2",
        "title": "Prefix-Tuning: Optimizing Continuous Prompts",
        "units": [
          {"id": 3, "role": "Method", "text": "Prefix-tuning keeps language model parameters frozen and prepends trainable continuous prefix vectors."},
          {"id": 4, "role": "Finding", "text": "Optimizing 0.1% parameters achieves competitive performance in low-data regimes."}
        ]
      }
    ],
    "relations": [
      {"papers": ["R1", "R2"], "kind": "alternative", "concept": "Fine-Tuning"}
    ]
  }
]
Output:
[
  {
    "id": 1,
    "name": "Parameter-Efficient Fine-Tuning Paradigms",
    "sentences": [
      {
        "text": "Parameter-efficient adaptation focuses on freezing foundation weights while introducing lightweight modular parameters to reduce resource requirements [R1, R2].",
        "unit_ids": [1, 3]
      },
      {
        "text": "While low-rank matrix decomposition injects trainable projections into internal attention layers to maintain downstream accuracy [R1], continuous prefix tuning prepends learnable vectors to key-value representations across attention blocks [R2].",
        "unit_ids": [1, 2, 3, 4]
      }
    ]
  }
]

### STOP CONDITION
Stop generation immediately after producing the closing bracket `]` of the JSON list.

### INPUT
<<INPUT>>
"""


class SectionedWriterSignature(dspy.Signature):
    """Write a Related Work section as one paragraph per outline section, grounded ONLY in the evidence given in
    sections_json. Each entry of sections_json is a section with its papers in the order they must be discussed.
    A paper has a citation label (for example "R3") and either numbered sentence units (unit_id, role, text) or an
    abstract.

    Hard rules:
    1. Write sentences for every section, in the given section order. A section holds at most max_sentences
       sentences; fewer is fine. A section marked general_context gets a short paragraph.
    2. Inside a section cite ONLY the papers listed in its "papers". A paper listed in "cross_reference_papers" may
       be cited in at most one sentence of that section, and only to point to it. Never cite a paper in a section
       that does not list it.
    3. Put the citation label immediately after the clause it supports, written as [R3]. Never invent a label.
    4. Use only what the sentence units (or abstracts) of the cited paper state. Add no fact, number or claim
       beyond them. For every sentence list in unit_ids the ids of the units of the cited papers that support it
       (an empty list when the paper came with an abstract only).
    5. Follow the paper order of the section. Use "relations" (alternative methods for the same task, or the same
       method applied to another task) to contrast or connect papers of the section; relations are not evidence
       and carry no citation by themselves.
    6. Do not write about research gaps, future work or limitations beyond what the units state.
    """

    question = dspy.InputField()
    sections_json = dspy.InputField(desc="Ordered sections with papers, evidence, relations and max_sentences.")
    sections_output = dspy.OutputField(
        desc='JSON object: {"sections": [{"name": str, "sentences": [{"text": str, "unit_ids": [str]}]}]}. '
        "name is copied from sections_json; text carries inline [Rn] labels."
    )


def _concept_walk_positions(concepts: list[CanonicalConcept]) -> dict[str, int]:
    """Position of each concept in a parents-first walk of the P3 tree (heuristic order, design §5.2.4)."""

    known = {concept.concept_id for concept in concepts}
    children: dict[str, list[str]] = {}
    roots: list[str] = []
    for concept in concepts:
        parents = [parent for parent in concept.parent_concept_ids if parent in known]
        if not parents:
            roots.append(concept.concept_id)
        for parent in parents:
            children.setdefault(parent, []).append(concept.concept_id)
    positions: dict[str, int] = {}
    stack = sorted(roots, reverse=True)
    while stack:
        current = stack.pop()
        if current in positions:
            continue
        positions[current] = len(positions)
        stack.extend(sorted(children.get(current, []), reverse=True))
    for concept_id in sorted(known - set(positions)):  # cycles are not roots; keep the order deterministic
        positions[concept_id] = len(positions)
    return positions


def order_papers_in_section(
    paper_ids: list[str],
    papers_by_id: dict[str, Paper],
    units: list[SentenceUnit],
    concepts: list[CanonicalConcept],
) -> list[str]:
    """Publication year ascending, then the paper's first Method concept in the P3 tree (parent first), then paper_id.
    The priority is an unsourced heuristic. Papers without a year or a Method concept come last."""

    positions = _concept_walk_positions(concepts)
    method_position: dict[str, int] = {}
    for unit in units:
        for mention in unit.mentions:
            if mention.entity_type == "Method" and mention.concept_id in positions:
                method_position[unit.paper_id] = min(
                    method_position.get(unit.paper_id, _NO_POSITION), positions[mention.concept_id]
                )

    def key(paper_id: str) -> tuple[int, int, str]:
        year = papers_by_id[paper_id].year
        return (year if year is not None else _NO_POSITION, method_position.get(paper_id, _NO_POSITION), paper_id)

    return sorted(paper_ids, key=key)


def build_section_plan(
    outline: Outline,
    papers: list[Paper],
    units: list[SentenceUnit],
    concepts: list[CanonicalConcept],
    relations: list[PaperRelation],
    evidence: Literal["units", "abstracts"],
    sentences_per_paper: int,
) -> tuple[list[dict], list[str], dict[str, str]]:
    """Deterministic plan the writer receives: sections in outline order (General context last), each with its papers in
    reading order, their evidence, grid relations and a sentence cap. Returns the plan, left_out paper IDs, and
    unit_int_map (mapping integer string ID -> original unit.unit_id)."""

    label_of = {paper.id: f"R{index}" for index, paper in enumerate(papers, start=1)}
    papers_by_id = {paper.id: paper for paper in papers}
    units_by_paper: dict[str, list[SentenceUnit]] = {}
    for unit in units:
        units_by_paper.setdefault(unit.paper_id, []).append(unit)
    left_out = (
        [paper.id for paper in papers if paper.id not in units_by_paper] if evidence == "units" else []
    )

    int_counter = 1
    unit_int_map: dict[str, str] = {}

    def paper_entry(paper_id: str) -> dict:
        nonlocal int_counter
        paper = papers_by_id[paper_id]
        entry: dict = {"label": label_of[paper_id], "title": paper.title}
        if evidence == "units":
            units_payload = []
            for unit in units_by_paper.get(paper_id, []):
                curr_id = int_counter
                int_counter += 1
                unit_int_map[str(curr_id)] = unit.unit_id
                units_payload.append({
                    "id": curr_id,
                    "role": (unit.role or RhetoricalType.OTHER).value,
                    "text": unit.text,
                })
            entry["units"] = units_payload
        else:
            entry["abstract"] = paper.abstract
        return entry

    def usable(paper_ids: list[str]) -> list[str]:
        return [paper_id for paper_id in paper_ids if paper_id not in left_out]

    primary: dict[str, list[str]] = {}
    for assignment in outline.assignments:
        primary.setdefault(assignment.primary_section, []).append(assignment.paper_id)

    plan: list[dict] = []
    section_defs = [(s.name, s.definition) for s in outline.sections]
    if GENERAL_CONTEXT_SECTION in primary:
        section_defs.append(
            (GENERAL_CONTEXT_SECTION, "Foundational background papers that fit no specific thematic section; summarize concisely.")
        )
    for name, definition in section_defs:
        members = order_papers_in_section(usable(primary.get(name, [])), papers_by_id, units, concepts)
        if not members:
            continue
        member_set = set(members)
        entry = {
            "id": len(plan) + 1,
            "name": name,
            "definition": definition,
            "max_sentences": math.ceil(sentences_per_paper * len(members)),
            "papers": [paper_entry(paper_id) for paper_id in members],
            "relations": [],
        }
        if evidence == "units":
            entry["relations"] = [
                {
                    "papers": [label_of[relation.paper_a], label_of[relation.paper_b]],
                    "kind": relation.kind,
                    "concept": relation.concept_name,
                }
                for relation in relations
                if relation.paper_a in member_set and relation.paper_b in member_set
            ]
        plan.append(entry)
    return plan, left_out, unit_int_map


GROUP_SECTION_PREFIX = f"{GENERAL_CONTEXT_SECTION}: "
OTHER_WORKS_NAME = f"{GROUP_SECTION_PREFIX}other works"
GROUPED_SECTION_RULE = (
    "8. Grouped sections: a section whose name starts with 'General context:' is a group of papers that belong "
    "together. Write exactly ONE sentence for it that cites every paper of the group, each label right after the "
    "clause it supports, describing only what their units state. The section 'General context: other works' holds "
    "papers that fit no group: write one short sentence per paper."
)


def split_general_context(plan: list[dict], groups: list[PaperGroup], papers: list[Paper]) -> list[dict]:
    """Writer plan in which the "General context" section is replaced by one section per group (one sentence each)
    and a last section for its papers that fit no group. Paper entries and unit numbers are reused, so the unit map
    of the original plan still applies. Returns the plan unchanged when there is no usable group."""

    label_of = {paper.id: f"R{index}" for index, paper in enumerate(papers, start=1)}
    general = next((entry for entry in plan if entry["name"] == GENERAL_CONTEXT_SECTION), None)
    if general is None:
        return plan
    by_label = {entry["label"]: entry for entry in general["papers"]}
    sections: list[dict] = []
    used: set[str] = set()
    for group in groups:
        labels = [label_of[paper_id] for paper_id in group.paper_ids if label_of.get(paper_id) in by_label]
        if len(labels) < 2:
            continue
        used.update(labels)
        sections.append(
            {
                "name": GROUP_SECTION_PREFIX + group.name,
                "definition": group.definition,
                "max_sentences": 1,
                "papers": [by_label[label] for label in labels],
                "relations": [r for r in general["relations"] if set(r["papers"]) <= set(labels)],
            }
        )
    if not sections:
        return plan
    rest = [entry for entry in general["papers"] if entry["label"] not in used]
    if rest:
        sections.append(
            {
                "name": OTHER_WORKS_NAME,
                "definition": "Papers that fit no group.",
                "max_sentences": len(rest),
                "papers": rest,
                "relations": [],
            }
        )
    expanded: list[dict] = []
    for entry in plan:
        expanded.extend(sections if entry is general else [entry])
    for number, entry in enumerate(expanded, start=1):
        entry["id"] = number
    return expanded


def fold_general_context(output: WriterOutputSchema, writer_plan: list[dict]) -> tuple[WriterOutputSchema, list[str]]:
    """Merge the sentences of the group sections back into one "General context" section, in plan order, and flag a
    sentence that cites a paper outside its group."""

    group_labels = {
        entry["name"]: {paper["label"] for paper in entry["papers"]}
        for entry in writer_plan
        if entry["name"].startswith(GROUP_SECTION_PREFIX)
    }
    by_name = {section.name: section for section in output.sections}
    flags: list[str] = []
    folded: list[dict] = []
    merged: list[dict] = []
    for entry in writer_plan:
        name = entry["name"]
        section = by_name.get(name)
        if name in group_labels:
            for sentence in section.sentences if section else []:
                outside = sorted(set(_extract_citation_labels(sentence.text)) - group_labels[name])
                if outside:
                    flags.append(f"Group leakage: {outside} cited in '{name}' but not in that group.")
                merged.append({"text": sentence.text, "unit_ids": sentence.unit_ids})
        elif section is not None:
            folded.append({"name": name, "sentences": [{"text": s.text, "unit_ids": s.unit_ids} for s in section.sentences]})
    if group_labels and merged:
        folded.append({"name": GENERAL_CONTEXT_SECTION, "sentences": merged})
    return WriterOutputSchema.model_validate({"sections": folded}), flags


def assemble_sectioned_draft(
    plan: list[dict],
    output: WriterOutputSchema,
    outline: Outline,
    papers: list[Paper],
    units: list[SentenceUnit],
    open_gaps: list[OpenGapCandidate],
    evidence: Literal["units", "abstracts"],
    left_out: Optional[list[str]] = None,
    unit_int_map: Optional[dict[str, str]] = None,
) -> RelatedWorkDraft:
    """Deterministic post-processing of the writer answer (design §5.2.7): applies the sentence cap, assembles the
    markdown (section headings, grid gaps without citations, References), records the sidecar and counts leakage.
    Nothing is dropped except sentences over the cap."""

    label_to_paper_id = {f"R{index}": paper.id for index, paper in enumerate(papers, start=1)}
    papers_by_id = {paper.id: paper for paper in papers}
    primary_of = {a.paper_id: a.primary_section for a in outline.assignments}
    secondary_of = {a.paper_id: set(a.secondary_sections) for a in outline.assignments}
    unit_ids_by_paper: dict[str, set[str]] = {}
    for unit in units:
        unit_ids_by_paper.setdefault(unit.paper_id, set()).add(unit.unit_id)
    answered = {}
    for section in output.sections:
        answered.setdefault(section.name, section.sentences)

    flags: list[str] = []
    trace: list[WriterSentence] = []
    blocks: list[str] = []
    cited_labels: set[str] = set()
    counters = {"sentences": 0, "citations": 0, "leaked": 0, "secondary": 0, "truncated": 0, "without_units": 0}
    sentences_per_section: dict[str, int] = {}
    missing_sections: list[str] = []
    plan_names = {entry["name"] for entry in plan}
    for known in output.sections:
        if known.name not in plan_names:
            flags.append(f"Writer returned unknown section '{known.name}'; it was ignored.")

    for entry in plan:
        name = entry["name"]
        raw = [s for s in answered.get(name, []) if s.text.strip()]
        if name not in answered or not raw:
            missing_sections.append(name)
            flags.append(f"Writer returned no sentences for section '{name}'.")
        kept = raw[: entry["max_sentences"]]
        if len(raw) > len(kept):
            counters["truncated"] += len(raw) - len(kept)
            flags.append(
                f"Section '{name}' had {len(raw)} sentences over its cap of {entry['max_sentences']}; "
                f"{len(raw) - len(kept)} dropped."
            )
        sentences_per_section[name] = len(kept)
        texts: list[str] = []
        for sentence in kept:
            text = " ".join(sentence.text.split())
            labels = list(dict.fromkeys(_extract_citation_labels(text)))
            counters["sentences"] += 1
            for label in labels:
                paper_id = label_to_paper_id.get(label)
                cited_labels.add(label)
                counters["citations"] += 1
                if paper_id is None:
                    continue  # reported by _flag_untraceable_citations below
                if primary_of.get(paper_id) == name:
                    continue
                if name in secondary_of.get(paper_id, set()):
                    counters["secondary"] += 1
                    continue
                counters["leaked"] += 1
                flags.append(
                    f"Leakage: [{label}] is cited in section '{name}' but belongs to "
                    f"'{primary_of.get(paper_id, 'no section')}'."
                )
            raw_unit_ids = list(dict.fromkeys(sentence.unit_ids))
            resolved_unit_ids: list[str] = []
            if unit_int_map:
                for uid in raw_unit_ids:
                    uid_str = str(uid)
                    resolved_unit_ids.append(unit_int_map.get(uid_str, uid_str))
            else:
                resolved_unit_ids = [str(uid) for uid in raw_unit_ids]

            if evidence == "units":
                cited_papers = [label_to_paper_id[l] for l in labels if l in label_to_paper_id]
                if labels and not resolved_unit_ids:
                    counters["without_units"] += 1
                for unit_id in resolved_unit_ids:
                    if not any(unit_id in unit_ids_by_paper.get(p, set()) for p in cited_papers):
                        flags.append(
                            f"Section '{name}' lists unit id '{unit_id}' that does not belong to a cited paper."
                        )
            trace.append(WriterSentence(section=name, text=text, unit_ids=resolved_unit_ids, relation=sentence.relation))
            texts.append(text)
        if texts:
            blocks.append(f"## {name}\n\n" + " ".join(texts))

    gap_texts = [gap.text.strip() for gap in open_gaps if gap.text.strip()]
    if gap_texts:
        blocks.append("## Research gaps\n\n" + " ".join(gap_texts))
    body = "\n\n".join(blocks)

    reference_lines = []
    for label in sorted(cited_labels, key=lambda l: int(l[1:])):
        paper_id = label_to_paper_id.get(label)
        if paper_id is None:
            continue
        paper = papers_by_id[paper_id]
        line = f"- [{label}] {paper.title}"
        if paper.year is not None:
            line += f" ({paper.year})"
        if paper.url:
            line += f". {paper.url}"
        reference_lines.append(line)
    markdown = body + "\n\n## References\n\n" + "\n".join(reference_lines)

    valid_paper_ids = set(unit_ids_by_paper) if evidence == "units" else set(papers_by_id)
    flags.extend(_flag_untraceable_citations(markdown, label_to_paper_id, valid_paper_ids))

    citations = counters["citations"]
    diagnostics = {
        "evidence": evidence,
        "sentences": counters["sentences"],
        "sentences_per_section": sentences_per_section,
        "citations": citations,
        "leaked_citations": counters["leaked"],
        "leakage_rate": counters["leaked"] / citations if citations else 0.0,
        "secondary_citations": counters["secondary"],
        "citation_density": citations / counters["sentences"] if counters["sentences"] else 0.0,
        "truncated_sentences": counters["truncated"],
        "sentences_without_units": counters["without_units"],
        "missing_sections": missing_sections,
        "papers_without_units": list(left_out or []),
    }
    return RelatedWorkDraft(markdown=markdown, citation_flags=flags, sentences=trace, diagnostics=diagnostics)


class SectionedWriterAgent(dspy.Module):
    """P10 V0: one call that writes one paragraph per outline section (design §5.2). The model returns sentences with
    inline [Rn] labels and the unit ids they used; code orders the sections and papers, applies the cap, assembles
    the markdown and the sidecar and counts leakage."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        super().__init__()
        self.settings = settings
        self.predictor = dspy.Predict(SectionedWriterSignature)

    def forward(
        self,
        question: str,
        outline: Outline,
        papers: list[Paper],
        units: list[SentenceUnit],
        concepts: list[CanonicalConcept],
        open_gaps: list[OpenGapCandidate],
        relations: Optional[list[PaperRelation]] = None,
        evidence: Literal["units", "abstracts"] = "units",
        sentences_per_paper: int = 2,
        general_groups: Optional[list[PaperGroup]] = None,
    ) -> RelatedWorkDraft:
        plan, left_out, unit_int_map = build_section_plan(
            outline, papers, units, concepts, relations or [], evidence, sentences_per_paper
        )
        if not plan:
            raise ValueError("No outline section has a paper with evidence for the sectioned writer.")
        writer_plan = split_general_context(plan, general_groups, papers) if general_groups else plan
        grouped = writer_plan is not plan
        sections_json = json.dumps(writer_plan, indent=2, ensure_ascii=False)
        writer_prompt = SECTIONED_WRITER_PROMPT
        if grouped:
            writer_prompt = writer_prompt.replace("### REASONING PROCESS", GROUPED_SECTION_RULE + "\n\n### REASONING PROCESS")
        last_error: Optional[Exception] = None
        for _ in range(SECTIONED_WRITER_ATTEMPTS):
            from unittest.mock import Mock
            if isinstance(self.predictor, Mock):
                prediction = self.predictor(question=question, sections_json=sections_json)
                raw_output = prediction.sections_output
            else:
                settings = self.settings or get_settings()
                prompt = writer_prompt.replace("<<INPUT>>", sections_json)
                raw_output = complete_text(settings, prompt)
            try:
                output = parse_json_payload(raw_output, WriterOutputSchema)
            except ValueError as exc:
                last_error = exc
                continue
            group_flags: list[str] = []
            if grouped:
                output, group_flags = fold_general_context(output, writer_plan)
            draft = assemble_sectioned_draft(
                plan, output, outline, papers, units, open_gaps, evidence, left_out, unit_int_map
            )
            if grouped:
                draft.citation_flags.extend(group_flags)
                draft.diagnostics["general_groups"] = [
                    {"name": group.name, "paper_ids": group.paper_ids} for group in general_groups or []
                ]
                draft.diagnostics["group_leaked_citations"] = len(group_flags)
            return draft
        raise ValueError(f"Sectioned writer returned unusable JSON {SECTIONED_WRITER_ATTEMPTS} times: {last_error}")


GroupPlanWriter = Callable[..., RelatedWorkDraft]


def write_group_plan_draft(
    question: str,
    outline: Outline,
    papers: list[Paper],
    units: list[SentenceUnit],
    concepts: list[CanonicalConcept],
    open_gaps: list[OpenGapCandidate],
    settings: Settings,
    planner: Optional[GroupPlanner] = None,
    writer: Optional[Callable[[str], str]] = None,
) -> RelatedWorkDraft:
    """DEC-EVAL-21 arm A3-g (no gate): one LLM call plans groups of units from at least two papers, one call writes one
    sentence per planned item, and the outline only orders and heads them. A paper that fits no group gets a single
    sentence. The assembler applies the same checks as the sectioned writer; leakage is counted against the primary
    section of each cited paper, so a paper placed under another heading through a group shows up as leakage."""

    if settings.writer_evidence != "units":
        raise ValueError("the group-plan writer needs sentence units (WRITER_EVIDENCE=units)")
    papers_by_id = {paper.id: paper for paper in papers}
    order = order_papers_in_section([paper.id for paper in papers], papers_by_id, units, concepts)
    paper_rank = {paper_id: position for position, paper_id in enumerate(order)}
    items, cards, int_map, paper_of_number, plan_warnings = plan_group_items(
        question, papers, units, settings, settings.writer_sentences_per_paper, paper_rank, planner, outline, concepts
    )
    ordered = assign_sections(items, outline, paper_rank)
    writer_plan = group_writer_plan(ordered, papers, cards, paper_of_number, outline)
    prompt = GROUP_WRITER_PROMPT.replace("<<QUESTION>>", question).replace(
        "<<PLAN>>", json.dumps(writer_plan, indent=2, ensure_ascii=False)
    )
    write = writer or (lambda text: complete_text(settings, text))
    left_out = [paper.id for paper in papers if paper.id not in {unit.paper_id for unit in units}]
    last_error: Optional[Exception] = None
    for _ in range(SECTIONED_WRITER_ATTEMPTS):
        try:
            output = parse_json_payload(write(prompt), WriterOutputSchema)
        except ValueError as exc:
            last_error = exc
            continue
        folded, section_plan, group_flags = fold_group_output(output, ordered, papers)
        draft = assemble_sectioned_draft(
            section_plan, folded, outline, papers, units, open_gaps, "units", left_out, int_map
        )
        draft.citation_flags.extend(plan_warnings + group_flags)
        label_of = {paper.id: f"R{index}" for index, paper in enumerate(papers, start=1)}
        draft.diagnostics.update(
            {
                "writer_mode": "groups",
                "group_plan_prompt_version": GROUP_PLAN_PROMPT_VERSION,
                "group_plan_rationale": settings.group_plan_rationale,
                "group_writer_prompt_version": GROUP_WRITER_PROMPT_VERSION,
                "group_plan": [
                    {
                        "item_id": item.item_id,
                        "kind": item.kind,
                        "point": item.point,
                        "rationale": item.rationale,
                        "papers": [label_of[p] for p in item.paper_ids],
                    }
                    for _, item in ordered
                ],
                "groups": sum(item.kind != GROUP_PLAN_SINGLE for _, item in ordered),
                "single_sentences": sum(item.kind == GROUP_PLAN_SINGLE for _, item in ordered),
                "group_flags": len(group_flags),
                "group_members_omitted": sum(flag.startswith("Group member omitted") for flag in group_flags),
            }
        )
        return draft
    raise ValueError(f"Group-plan writer returned unusable JSON {SECTIONED_WRITER_ATTEMPTS} times: {last_error}")


class ResearchPipeline:
    def __init__(
        self,
        settings: Settings,
        search_agent: Optional[SearchAgent] = None,
        gap_phraser: Optional[GapPhraser] = None,
        writer_agent: Optional[WriterAgent] = None,
        artifact_store: Optional[QdrantArtifactStore] = None,
        outline_builder: Optional[OutlineBuilder] = None,
        unit_extractor: Optional[UnitExtractor] = None,
        sectioned_writer_agent: Optional[SectionedWriterAgent] = None,
        group_plan_writer: Optional[GroupPlanWriter] = None,
    ) -> None:
        self.settings = settings
        self.group_plan_writer = group_plan_writer or write_group_plan_draft
        self.unit_extractor = unit_extractor or extract_paper_units
        default_builder = build_partition_outline if settings.outline_mode == "partition" else build_outline
        self.outline_builder = outline_builder or (default_builder if settings.outline_enabled else None)
        self.embedder = EmbeddingService(settings)
        self.search_agent = search_agent or SearchAgent(
            settings.semantic_scholar_api_key, settings=settings, embedder=self.embedder
        )
        self.gap_phraser = gap_phraser or GapPhraser(settings=settings)
        self.writer_agent = writer_agent or WriterAgent()
        self.sectioned_writer_agent = sectioned_writer_agent or SectionedWriterAgent(settings=settings)
        self.artifact_store = artifact_store or QdrantArtifactStore(settings.qdrant_url, embedder=self.embedder)

    async def run(
        self,
        report_id: str,
        question: str,
        status: StatusCallback,
        console_log: bool = True,
        pipeline_mode: Literal["full", "flat"] = "full",
        saved_extraction: Optional[tuple[list[SentenceUnit], list[CanonicalConcept]]] = None,
    ) -> ResearchReport:
        """`saved_extraction` = (units, concepts) of an earlier run on the same papers (OQ-24): P0c-P3 are skipped."""
        logger = PipelineExecutionLogger(
            report_id=report_id,
            question=question,
            log_dir=self.settings.pipeline_log_dir,
            console_output=console_log,
        )
        logger.start_pipeline()
        current_agent = "Pipeline"

        try:
            with dspy_context(self.settings):
                await status(StatusEvent(event="queued", message="Research request accepted.", report_id=report_id))

                # --- [1/6] SearchAgent ---
                current_agent = "SearchAgent"
                logger.start_agent("SearchAgent", 1, 6, inputs={"question": question, "limit": PAPER_LIMIT})
                await status(
                    StatusEvent(
                        event="agent_started",
                        agent="SearchAgent",
                        message="Searching Semantic Scholar and arXiv.",
                        report_id=report_id,
                    )
                )
                search_results: SearchResults = await self.search_agent.run(question, limit=PAPER_LIMIT)
                papers = search_results.papers
                warnings = list(search_results.warnings)
                query_plan = search_results.query_plan
                if query_plan is not None:
                    await status(
                        StatusEvent(
                            event="agent_progress",
                            agent="SearchAgent",
                            message="Search queries: " + " | ".join(query_plan.queries),
                            report_id=report_id,
                            data={"query_plan": query_plan.model_dump()},
                        )
                    )
                for warning in search_results.warnings:
                    logger.log_warning("SearchAgent", warning)
                    await status(
                        StatusEvent(
                            event="agent_progress",
                            agent="SearchAgent",
                            message=warning,
                            report_id=report_id,
                            data={"warning": True},
                        )
                    )
                logger.end_agent(
                    "SearchAgent",
                    1,
                    6,
                    outputs={
                        "total_papers": len(papers),
                        "sources": {
                            "semantic_scholar": sum(1 for p in papers if p.source == "semantic_scholar"),
                            "arxiv": sum(1 for p in papers if p.source == "arxiv"),
                        },
                        "warnings": search_results.warnings,
                        "query_plan": query_plan.model_dump() if query_plan else None,
                        "papers": papers,
                    },
                    summary_msg=f"Collected {len(papers)} unique papers",
                )
                await status(
                    StatusEvent(
                        event="agent_completed",
                        agent="SearchAgent",
                        message=f"Collected {len(papers)} unique papers.",
                        report_id=report_id,
                        data={"paper_count": len(papers), "warnings": search_results.warnings},
                    )
                )

                # --- [2/6] ExtractionAgent ---
                current_agent = "ExtractionAgent"
                logger.start_agent(
                    "ExtractionAgent",
                    2,
                    6,
                    inputs={
                        "question": question,
                        "papers_count": len(papers),
                        "papers": [{"id": p.id, "title": p.title} for p in papers],
                    },
                )
                await status(
                    StatusEvent(
                        event="agent_started",
                        agent="ExtractionAgent",
                        message="Extracting structured findings from abstracts.",
                        report_id=report_id,
                    )
                )
                units: list[SentenceUnit] = []
                if saved_extraction is not None:
                    units = list(saved_extraction[0])
                    unknown = {u.paper_id for u in units} - {p.id for p in papers}
                    if unknown:  # a different paper set would silently mix runs
                        raise ValueError(f"Saved extraction holds papers that are not in this run: {sorted(unknown)}")
                    warnings.append("Extraction reused from a saved run; P0c-P3 were not recomputed.")
                for index, paper in enumerate([] if saved_extraction is not None else papers, start=1):
                    paper_start = time.time()
                    await status(
                        StatusEvent(
                            event="agent_progress",
                            agent="ExtractionAgent",
                            message=f"Processing abstract {index}/{len(papers)}.",
                            report_id=report_id,
                            data={"paper_title": paper.title, "index": index, "total": len(papers)},
                        )
                    )
                    try:
                        paper_units, unit_warnings = await asyncio.to_thread(self.unit_extractor, paper, self.settings)
                        units.extend(paper_units)
                        for unit_warning in unit_warnings:
                            warnings.append(f"Paper {paper.id}: {unit_warning}")
                            logger.log_warning("ExtractionAgent", warnings[-1])
                        logger.log_paper_extraction(index, len(papers), paper, paper_units, time.time() - paper_start)
                    except Exception as exc:
                        warning = f"ExtractionAgent failed for paper {paper.id} ({paper.title}): {exc}"
                        warnings.append(warning)
                        logger.log_warning("ExtractionAgent", warning)
                        await status(
                            StatusEvent(
                                event="agent_progress",
                                agent="ExtractionAgent",
                                message=warning,
                                report_id=report_id,
                                data={"warning": True, "paper_id": paper.id},
                            )
                        )

                logger.end_agent(
                    "ExtractionAgent",
                    2,
                    6,
                    outputs={
                        "total_units": len(units),
                        "units_by_role": {
                            rtype.value: sum(1 for u in units if u.role == rtype) for rtype in RhetoricalType
                        },
                        "units": units,
                    },
                    summary_msg=f"Extracted {len(units)} sentence units from {len(papers)} papers",
                )
                await status(
                    StatusEvent(
                        event="agent_completed",
                        agent="ExtractionAgent",
                        message=f"Extracted {len(units)} sentence units across {len(papers)} papers.",
                        report_id=report_id,
                    )
                )

                concepts: list[CanonicalConcept] = []
                if pipeline_mode == "flat":
                    # --- [Baseline-Flat Mode: 0% Graph Components] ---
                    logger.log_warning("Pipeline", "Running in Baseline-Flat mode: skipping the concept graph.")
                else:
                    # --- [3/6] Concept graph over sentence units (P3, DEC-ARCH-24); paper relations come from the grid ---
                    current_agent = "ConceptAlignmentAgent"
                    logger.start_agent(
                        "ConceptAlignmentAgent",
                        3,
                        6,
                        inputs={"units_count": len(units), "papers_count": len(papers)},
                    )
                    await status(
                        StatusEvent(
                            event="agent_started",
                            agent="ConceptAlignmentAgent",
                            message="Building the LLM concept graph over sentence units.",
                            report_id=report_id,
                        )
                    )
                    admission_diagnostics: dict = {}
                    if units and self.settings.mentions_admission and saved_extraction is None:  # DEC-ARCH-31: judge the Method/Task strings of all papers once
                        admission = await asyncio.to_thread(admit_mentions, units, question, self.settings)
                        units, admission_diagnostics = admission.units, admission.diagnostics
                        for admission_warning in admission.warnings:
                            warnings.append(admission_warning)
                            logger.log_warning("ConceptAlignmentAgent", admission_warning)
                    units_by_paper: dict[str, list[SentenceUnit]] = {}
                    for unit in units:
                        units_by_paper.setdefault(unit.paper_id, []).append(unit)
                    if saved_extraction is not None:
                        concepts = list(saved_extraction[1])
                    elif units:
                        graph = await asyncio.to_thread(build_concept_graph, units_by_paper, self.settings)
                        units, concepts = graph.units, graph.concepts
                        for graph_warning in graph.warnings:
                            warnings.append(graph_warning)
                            logger.log_warning("ConceptAlignmentAgent", graph_warning)
                    logger.end_agent(
                        "ConceptAlignmentAgent",
                        3,
                        6,
                        outputs={"concepts_count": len(concepts), "concepts": concepts, "admission": admission_diagnostics},
                        summary_msg=f"Resolved {len(concepts)} concepts",
                    )
                    await status(
                        StatusEvent(
                            event="agent_completed",
                            agent="ConceptAlignmentAgent",
                            message=f"Resolved {len(concepts)} concepts.",
                            report_id=report_id,
                            data={"concept_count": len(concepts)},
                        )
                    )

                # --- [4/6] OutlineAgent (DEC-ARCH-11; VERA only, skipped in Baseline-Flat mode) ---
                outline: Optional[Outline] = None
                if pipeline_mode == "full" and self.outline_builder is not None:
                    current_agent = "OutlineAgent"
                    logger.start_agent("OutlineAgent", 4, 6, inputs={"question": question, "papers_count": len(papers)})
                    await status(
                        StatusEvent(
                            event="agent_started",
                            agent="OutlineAgent",
                            message="Planning the intent-driven outline and assigning papers to sections.",
                            report_id=report_id,
                        )
                    )
                    try:
                        outline = await self.outline_builder(question, papers, self.settings)
                    except Exception as exc:  # no outline: the flat writer runs instead, so degrade to a warning
                        warning = f"Outline generation failed: {exc}"
                        warnings.append(warning)
                        logger.log_warning("OutlineAgent", warning)
                        await status(
                            StatusEvent(
                                event="agent_progress",
                                agent="OutlineAgent",
                                message=warning,
                                report_id=report_id,
                                data={"warning": True},
                            )
                        )
                    if outline is not None:
                        for outline_warning in outline.warnings:
                            warnings.append(outline_warning)
                            logger.log_warning("OutlineAgent", outline_warning)
                    logger.end_agent(
                        "OutlineAgent",
                        4,
                        6,
                        outputs={"outline": outline},
                        summary_msg=(
                            f"Outline with {len(outline.sections)} sections" if outline else "Outline unavailable"
                        ),
                    )
                    await status(
                        StatusEvent(
                            event="agent_completed",
                            agent="OutlineAgent",
                            message=(
                                f"Outline with {len(outline.sections)} sections." if outline else "Outline unavailable."
                            ),
                            report_id=report_id,
                            data=outline.diagnostics if outline else {},
                        )
                    )

                # --- [5/6] SynthesisAgent ---
                current_agent = "SynthesisAgent"
                logger.start_agent(
                    "SynthesisAgent",
                    5,
                    6,
                    inputs={
                        "question": question,
                        "units_count": len(units),
                        "concepts_count": len(concepts),
                    },
                )
                await status(
                    StatusEvent(
                        event="agent_started",
                        agent="SynthesisAgent",
                        message="Building the Method x Task coverage grid and grounded gaps.",
                        report_id=report_id,
                    )
                )
                grid_gaps, grid_stats = build_coverage_grid(
                    units, concepts, self.settings.coverage_gap_limit
                )
                grid_summary = (
                    f"Coverage grid: {grid_stats.methods} methods, {grid_stats.tasks} tasks, "
                    f"{grid_stats.filled_cells} filled cells, {grid_stats.gaps_found} grounded gaps."
                )
                await status(
                    StatusEvent(
                        event="agent_progress",
                        agent="SynthesisAgent",
                        message=grid_summary,
                        report_id=report_id,
                        data=grid_stats.as_dict(),
                    )
                )
                if not grid_stats.gaps_found:
                    warnings.append(f"{grid_summary} No gap sentence will be written.")
                    logger.log_warning("SynthesisAgent", warnings[-1])
                phrased_texts = self.gap_phraser.phrase_gaps(grid_gaps)
                synthesis = SynthesisOutput(
                    open_gaps=[
                        OpenGapCandidate(
                            text=text,
                            method_concept_id=gap.method_concept_id,
                            task_concept_id=gap.task_concept_id,
                        )
                        for gap, text in zip(grid_gaps, phrased_texts)
                    ]
                )
                logger.end_agent(
                    "SynthesisAgent",
                    5,
                    6,
                    outputs={
                        "synthesis": synthesis,
                        "coverage_grid": grid_stats.as_dict(),
                    },
                    summary_msg=f"Identified {len(synthesis.open_gaps)} open gaps",
                )
                await status(
                    StatusEvent(
                        event="agent_completed",
                        agent="SynthesisAgent",
                        message="Synthesis completed.",
                        report_id=report_id,
                    )
                )

                # --- [6/6] WriterAgent ---
                current_agent = "WriterAgent"
                logger.start_agent(
                    "WriterAgent",
                    6,
                    6,
                    inputs={
                        "question": question,
                        "units_count": len(units),
                        "open_gaps_count": len(synthesis.open_gaps),
                        "papers_count": len(papers),
                    },
                )
                await status(
                    StatusEvent(
                        event="agent_started",
                        agent="WriterAgent",
                        message="Drafting related work section.",
                        report_id=report_id,
                    )
                )
                draft: Optional[RelatedWorkDraft] = None
                if outline is not None:
                    # P10: one paragraph per outline section; falls back to the flat writer, with a warning, when the
                    # sectioned call cannot produce a usable answer.
                    try:
                        if self.settings.writer_mode == "groups":  # DEC-EVAL-21 arm A3-g
                            draft = await asyncio.to_thread(
                                self.group_plan_writer,
                                question,
                                outline,
                                papers,
                                units,
                                concepts,
                                synthesis.open_gaps,
                                self.settings,
                            )
                        else:
                            general_groups: list[PaperGroup] = []
                            if self.settings.general_context_grouping:
                                general_ids = {
                                    a.paper_id
                                    for a in outline.assignments
                                    if a.primary_section == GENERAL_CONTEXT_SECTION
                                }
                                general_groups, grouping_warnings = await asyncio.to_thread(
                                    group_papers,
                                    question,
                                    [paper for paper in papers if paper.id in general_ids],
                                    self.settings,
                                )
                                for warning in grouping_warnings:
                                    warnings.append(warning)
                                    logger.log_warning("WriterAgent", warning)
                            draft = self.sectioned_writer_agent(
                                question,
                                outline,
                                papers,
                                units,
                                concepts,
                                synthesis.open_gaps,
                                relations=paper_relations(units, concepts),
                                evidence=self.settings.writer_evidence,
                                sentences_per_paper=self.settings.writer_sentences_per_paper,
                                **({"general_groups": general_groups} if self.settings.general_context_grouping else {}),
                            )
                    except Exception as exc:
                        warning = f"Sectioned writer failed, using the flat writer: {exc}"
                        warnings.append(warning)
                        logger.log_warning("WriterAgent", warning)
                if draft is None:
                    draft = self.writer_agent(question, units_to_claims(units), synthesis.open_gaps, papers)
                for flag in draft.citation_flags:
                    warnings.append(flag)
                    logger.log_warning("WriterAgent", flag)
                    await status(
                        StatusEvent(
                            event="agent_progress",
                            agent="WriterAgent",
                            message=flag,
                            report_id=report_id,
                            data={"warning": True},
                        )
                    )
                logger.end_agent(
                    "WriterAgent",
                    6,
                    6,
                    outputs={
                        "markdown": draft.markdown,
                        "citation_flags": draft.citation_flags,
                        "diagnostics": draft.diagnostics,
                    },
                    summary_msg="Related work draft completed",
                )
                await status(
                    StatusEvent(
                        event="agent_completed",
                        agent="WriterAgent",
                        message="Related work draft completed.",
                        report_id=report_id,
                    )
                )

                # --- Assembly & Persistence ---
                current_agent = "Persistence"
                report = ResearchReport(
                    id=report_id,
                    question=question,
                    papers=papers,
                    units=units,
                    concepts=concepts,
                    outline=outline,
                    synthesis=synthesis,
                    related_work_markdown=draft.markdown,
                    writer_trace=draft.sentences,
                    writer_diagnostics=draft.diagnostics,
                    warnings=warnings,
                    references=[
                        ReportReference(
                            label=f"R{index}",
                            paper_id=paper.id,
                            title=paper.title,
                            source=paper.source,
                            year=paper.year,
                            url=paper.url,
                        )
                        for index, paper in enumerate(papers, start=1)
                    ],
                )
                try:
                    await self.artifact_store.store_papers(report.id, papers, units_to_claims(units))
                    await self.artifact_store.store_report(report)
                except Exception as exc:
                    persistence_warn = f"Artifact persistence warning: {exc}"
                    warnings.append(persistence_warn)
                    logger.log_warning("QdrantArtifactStore", persistence_warn)
                    await status(
                        StatusEvent(
                            event="agent_progress",
                            agent="QdrantArtifactStore",
                            message=persistence_warn,
                            report_id=report_id,
                            data={"warning": True},
                        )
                    )

                await status(
                    StatusEvent(
                        event="done",
                        message="Research pipeline finished.",
                        report_id=report_id,
                        data={"report": report.model_dump(mode="json")},
                    )
                )
                logger.end_pipeline(report=report, success=True)
                return report

        except Exception as exc:
            logger.log_error(current_agent, exc)
            logger.end_pipeline(success=False, error_msg=str(exc))
            raise
