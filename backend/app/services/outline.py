from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Awaitable, Callable, Optional

from app.config import Settings
from app.llm import complete_text, parse_json_payload
from app.models import (
    GENERAL_CONTEXT_SECTION,
    AssignmentDraft,
    Outline,
    OutlinePlan,
    OutlineSection,
    Paper,
    PaperAssignment,
    PaperGroup,
    PaperGroupingDraft,
    PartitionDraft,
)

# Bump when either prompt below changes: it invalidates cached outlines (DEC-ARCH-11, DEC-ARCH-25).
OUTLINE_PROMPT_VERSION = "v7"
OUTLINE_ATTEMPTS = 2
MIN_PAPERS_PER_SECTION = 2

# (question, papers, max_sections) -> OutlinePlan, and (question, ordered sections, paper) -> AssignmentDraft.
# Both are synchronous and run in worker threads; tests inject fakes.
Planner = Callable[[str, list[Paper], int], OutlinePlan]
Assigner = Callable[[str, list[OutlineSection], Paper], AssignmentDraft]

OUTLINE_PLANNER_PROMPT = """### 1. ROLE
You are a Senior Academic Literature Editor and Taxonomy Induction Specialist specializing in thematic outline construction for scientific literature reviews.

### 2. TASK
Given a research question, candidate papers metadata (title and abstract), and the maximum allowed sections `max_sections`, synthesize a flat outline of distinct, peer thematic sections.
- The sections must capture the primary comparative axes or methodological paradigms demanded by the research question.
- Each section must be substantiated by multiple papers in the candidate pool to facilitate cross-document synthesis.

### 3. CONTEXT
- Input: A research question, an integer `max_sections`, and a sequence of candidate scientific papers provided as a JSON list under INPUT.
- Input Structure: Each paper in the JSON list contains an integer identifier "id" (1 to N), a "title", and an "abstract".
- Scope: Synthesize a coherent flat taxonomy of thematic sections. Every section must group at least 2 candidate papers to avoid single-paper silos and ensure meaningful comparative coverage.

### 4. INSTRUCTIONS (Do's & Don'ts)
DO'S:
1. [Uniform Conceptual Granularity]: Ensure all proposed sections exist at the same level of conceptual abstraction (e.g., all high-level methodological paradigms or all architectural families). Frame categories at the paradigm or family level (e.g., "Low-Rank Decomposition" or "Bottleneck Adapters") rather than isolated narrow techniques.
2. [Taxonomic Facet Purity]: Partition the outline along a single coherent comparative axis demanded by the research question (e.g., algorithmic mechanisms, architectural paradigms, or learning objectives).
3. [Minimum Cluster Cardinality]: Propose sections between 2 and max_sections such that each section can realistically group at least 2 papers.
4. [Rigorous Section Triplet]:
   - `name`: Concise academic title (2 to 6 words).
   - `definition`: Exactly one sentence defining the exact technical scope of the section.
   - `criteria`: Exactly one sentence stating the testable operational rule used to verify whether a paper belongs to this section. Formulate with active operational verbs (e.g., "The paper proposes/formulates/benchmarks...", never vague terms like "explores" or "discusses").
5. [Mutual Distinction]: Formulate criteria with sharp decision boundaries to prevent thematic overlap and over-generalization across peer sections.

DON'TS:
1. [NO Granularity Mixing]: NEVER make a specific variant or algorithm a sibling to a broad category family (e.g., do not place "LoRA" as a sibling to "Parameter-Efficient Fine-Tuning" or "ResNet-50" as a sibling to "Convolutional Architectures").
2. [NO Orthogonal Conflation]: NEVER classify by auxiliary attributes such as dataset names, application domains (e.g., healthcare, finance), model parameter scales, or evaluation metrics unless explicitly demanded by the research question.
3. [NO Single-Paper Sections]: NEVER create a section intended for only one paper, and NEVER name a section after a paper title or author.
4. [NO Hierarchy]: The outline must remain strictly flat (no subsections).
5. [NO Catch-All Names]: NEVER name a section "General context", "Background", "Introduction", "Related Work", or "Miscellaneous".

### 5. CHAIN OF THOUGHT (CoT Reasoning)
Conduct a 5-step analysis before outputting JSON:
1. Question Decomposition: Identify the primary comparative axis, technical dilemmas, or methodological facets required by the research question.
2. Candidate Mapping & Clustering: Scan candidate abstracts and map candidate paper IDs (1 to N) to technical clusters along the chosen comparative axis.
3. Granularity & Cardinality Audit: Verify that candidate clusters are at the same abstraction level and each is supported by >= 2 papers. Merge sub-granular clusters or singleton candidates into their closest parent paradigm.
4. Bound & Overlap Check: If valid clusters exceed max_sections, merge the closest thematic peers.
5. Operational Criteria Formulation: Draft unambiguous, testable inclusion criteria with active operational verbs for each section to serve as downstream classification filters.

### 6. OUTPUT FORMAT
Provide the brief analysis first, followed by exactly ONE valid JSON list conforming to this schema:
[
  {
    "name": "<concise academic title>",
    "definition": "<one-sentence technical scope>",
    "criteria": "<one-sentence operational rule>"
  }
]

### 7. EXAMPLES
Example 1: Canonical Thematic Partitioning (Two Methodological Paradigms)
Question: How do parameter-efficient adaptation methods modify transformer representations?
Papers:
1. Title: Low-Rank Adaptation for Large Language Models
   Abstract: We propose LoRA, freezing pre-trained weights and injecting trainable rank decomposition matrices into Transformer attention layers.
2. Title: Parameter-Efficient Fine-Tuning via Subspace Factorization
   Abstract: This work formulates parameter updates as low-rank matrix products across linear projections to minimize trainable parameters.
3. Title: Parameter-Efficient Transfer Learning with Bottleneck Modules
   Abstract: We insert lightweight residual bottleneck adapter layers into Transformer sublayers while keeping all base parameters frozen.
4. Title: Modular Residual Adapters for Cross-Task Generalization
   Abstract: We introduce modular bottleneck adapter blocks inserted between self-attention and feed-forward layers for efficient adaptation.
Answer:
[
  {
    "name": "Low-Rank Weight Parameterization",
    "definition": "Methods that parameterize weight updates via low-rank matrix decomposition during adaptation.",
    "criteria": "The paper parameterizes or factorizes parameter updates as low-rank matrix products.",
    "ids": [1, 2]
  },
  {
    "name": "Residual Bottleneck Adapters",
    "definition": "Techniques that insert lightweight trainable bottleneck feed-forward layers into frozen model architectures.",
    "criteria": "The paper introduces, modifies, or benchmarks additive residual bottleneck adapter layers.",
    "ids": [3, 4]
  }
]

Example 2: Contrastive Pair & Baseline De-biasing (Proposing Mechanism vs Evaluating Baselines)
Question: How do dense retrieval models optimize representation learning for passage retrieval?
Papers:
1. Title: Contrastive Representation Learning for Dense Passage Retrieval
   Abstract: We propose a contrastive dual-encoder framework trained with iterative hard negative mining to align query and passage vector representations.
2. Title: Evaluating Dense Dual-Encoder Baselines on Multi-Domain Passage Datasets
   Abstract: We benchmark existing dense dual-encoder retrieval baselines, including hard-negative dual encoders, across five new multi-domain retrieval datasets.
3. Title: Cross-Batch Negative Memory for Dense Retrieval Optimization
   Abstract: We introduce a dynamic cross-batch memory queue to scale negative sample contrast in dual-encoder passage representation learning.
Answer:
[
  {
    "name": "Contrastive Dual-Encoder Optimization",
    "definition": "Dense retrieval frameworks that optimize dual-encoder representations using hard negative contrast or memory queues.",
    "criteria": "The paper formulates contrastive learning objectives, negative mining, or memory queues for dual encoders.",
    "ids": [1, 3]
  }
]
Note: Paper 2 is omitted despite mentioning dual-encoder baselines because its core contribution is a benchmark evaluation dataset.

Example 3: Sibling Granularity & Singleton Resolution (Paradigms vs Micro-Heuristic Leaf)
Question: How do neural summarization methods encode long scientific articles?
Papers:
1. Title: Hierarchical Block-Sparse Attention for Long Document Encoding
   Abstract: We formulate a two-level hierarchical self-attention mechanism that splits long inputs into blocks and combines block representations with sparse attention.
2. Title: Segment-Level Recursive Encoding with Global Latent Memory
   Abstract: This paper proposes a segment-by-segment recursive encoder that propagates global latent state vectors across long document sections.
3. Title: Sentence-Length Threshold Filtering for Document Preprocessing
   Abstract: We investigate an empirical heuristic that filters out sentences shorter than five tokens during data preprocessing for summarization.
4. Title: Recurrent Chunk-Wise Encoders for Extended Text Representations
   Abstract: We design a chunked recurrent transformer architecture that encodes successive text chunks and pools their latent vectors.
Answer:
[
  {
    "name": "Hierarchical and Segmented Encoders",
    "definition": "Architectures that divide long documents into blocks or chunks and recursively combine their segment representations.",
    "criteria": "The paper encodes long texts using hierarchical blocks, recursive segments, or chunked recurrent representations.",
    "ids": [1, 2, 4]
  }
]
Note: Paper 3 is omitted because a pre-processing heuristic violates uniform conceptual granularity with architectural paradigms and cannot form a singleton group.

Example 4: Ambiguous / Multi-Faceted Resolution (Prioritizing the Question's Comparative Axis)
Question: How do vision-language models formulate cross-modal alignment objectives?
Papers:
1. Title: Fine-Grained Optimal Transport for Vision-Language Alignment
   Abstract: We formulate a token-patch optimal transport loss to compute bidirectional semantic alignment between image patches and text tokens.
2. Title: Asymmetric Contrastive Objectives and GPU Memory Caching for Vision-Language Models
   Abstract: We propose an asymmetric contrastive alignment objective between image and text features, and introduce an engineering GPU cache to reduce training memory.
3. Title: Mutual Information Maximization across Vision and Language Representations
   Abstract: This paper optimizes a soft mutual information bound between visual and textual embeddings to align multimodal representations.
Answer:
[
  {
    "name": "Cross-Modal Alignment Objectives",
    "definition": "Formulations that optimize bidirectional alignment losses or mutual information bounds between visual and textual tokens.",
    "criteria": "The paper formulates or optimizes token-level or embedding-level cross-modal alignment objectives.",
    "ids": [1, 2, 3]
  }
]
Note: Paper 2 belongs to the group because its primary technical innovation satisfies the alignment loss criteria, while its incidental GPU memory caching trick is ignored.

Example 5: Out-of-Scope Corpus & Missing Information (Honest Omission of Non-Fitting Papers)
Question: How do graph neural networks propagate relational evidence for multi-hop question answering?
Papers:
1. Title: Relational Graph Convolutions for Multi-Hop Evidence Propagation
   Abstract: We construct multi-document entity graphs and formulate relational convolutions to propagate multi-hop reasoning paths.
2. Title: A Comprehensive Survey of Artificial Intelligence in Clinical Diagnostics
   Abstract: This survey reviews deep learning applications and deployment challenges in hospital clinical diagnostic systems.
3. Title: Dynamic Path Traversal and Attention over Multi-Hop Knowledge Subgraphs
   Abstract: We propose an attention-guided path traversal mechanism over evidence graphs to score connected answer candidates.
4. Title: Empirical Study of Learning Rate Decay Schedules in Neural Language Models
   Abstract: We measure the impact of cosine versus linear learning rate decay on transformer perplexity across reading comprehension tasks.
5. Title: Adaptive Edge-Filtered Message Passing for Multi-Hop Graph Reasoning
   Abstract: We introduce adaptive edge filtering during graph message passing to eliminate spurious reasoning chains connecting entity mentions.
Answer:
[
  {
    "name": "Relational Graph Neural Propagation",
    "definition": "Methods that propagate evidence over entity graphs using relational convolutions, path traversal, or message passing.",
    "criteria": "The paper formulates graph convolutions, path traversal, or message passing over multi-hop evidence graphs.",
    "ids": [1, 3, 5]
  }
]
Note: Papers 2 (a domain survey) and 4 (a hyperparameter study) have no methodological mechanism matching the question and are left out of all groups.

### 8. STOP CONDITION
After the brief analysis, output only the single JSON list starting with "[" and ending with "]". Stop immediately after the closing bracket. Do not include markdown commentary, notes, or explanations outside the JSON list.

### INPUT
Question: <<QUESTION>>
Max sections: <<MAX_SECTIONS>>
Papers:
<<PAPERS>>
"""

PAPER_ASSIGNMENT_PROMPT = """### 1. ROLE
You are a Senior Academic Literature Classifier and Bibliographic Specialist specializing in paper-to-taxonomy evidence assignment for scientific literature reviews.

### 2. TASK
Given a research question, an outline (sections with definitions and operational criteria), and ONE research paper (title and abstract), assign the paper to its exact `primary_section` and, only if strictly justified, its `secondary_sections`.

### 3. CONTEXT
- Input: A research question, a list of candidate thematic sections, and a single research paper (title and abstract) provided under INPUT.
- Input Structure: Sections are presented as a JSON list of objects with "name", "definition", and "criteria". The paper is presented as a JSON object with "title" and "abstract".
- Scope: Assign the paper to exactly one primary section based on explicit evidence meeting its operational criteria. Sections are presented in arbitrary order carrying zero priority.
- High-Fidelity Standard: Strict compliance with operational criteria prevents citation leakage and topic drift across thematic sections.

### 4. INSTRUCTIONS (Do's & Don'ts)
DO'S:
1. [Core Contribution Matching]: Evaluate the paper strictly on its primary proposed method and central claim as stated in the title and abstract. Completely ignore incidental keywords, baseline comparison systems, dataset names, and general application context mentioned in the introduction.
2. [Operational Criteria Compliance]: A paper belongs to a section if and only if its abstract provides explicit evidence satisfying that section's `criteria`. Match against operational mechanisms, not superficial domain overlap.
3. [Exact Primary Assignment]: `primary_section` must be one verbatim section name copied exactly from the outline, or exactly "General context" if the paper does not meet any section's criteria.
4. [Conservative Secondary Assignment]: Assign `secondary_sections` only when the abstract makes an explicit, substantial secondary technical contribution that independently fulfills another section's criteria. Most papers (over 80%) should have an empty list [].
5. [Position Invariance]: Treat all sections with equal weight regardless of presentation order. Sections are listed in arbitrary order.

DON'TS:
1. [NO Superficial Keyword Matching]: NEVER assign a paper based on background mentions, cited baseline references, or benchmark datasets; match only against what THIS paper introduces, modifies, or benchmarks.
2. [NO Hallucinated Names]: NEVER alter, abbreviate, or invent section names. Copy verbatim from the outline.
3. [NO Redundant Assignment]: NEVER repeat the `primary_section` inside `secondary_sections`.
4. [NO General Context in Secondary]: NEVER use "General context" as a secondary section.
5. [NO Position Bias]: Do NOT favor sections based on their order of appearance in the prompt (ignore primacy or recency ordering).

### 5. CHAIN OF THOUGHT (CoT Reasoning)
Conduct a 4-step analysis before outputting JSON:
1. Core Contribution Extraction: State in 1-2 lines the primary technical innovation and empirical focus, explicitly filtering out mentioned baselines and background datasets.
2. Systematic Criteria Audit: Test the extracted core contribution against each candidate section's operational criteria one by one.
3. Primary Assignment Resolution: Identify the single strongest operational match. If no section criteria are satisfied, designate "General context".
4. Secondary Evidence Verification: Check if the abstract contains separate, substantive evidence satisfying another section's criteria. If doubtful, minor, or incidental, leave empty [].

### 6. OUTPUT FORMAT
Provide the brief analysis first, followed by exactly ONE valid JSON list conforming to this schema:
[
  {
    "primary_section": "<verbatim section name or 'General context'>",
    "secondary_sections": ["<verbatim section name>", ...]
  }
]

### 7. EXAMPLES
Example 1: Single Primary Match
Analysis:
1. Paper proposes QLoRA, quantizing base models to 4-bit while learning low-rank adapters. Baselines (LoRA, standard fine-tuning) and benchmark datasets are ignored.
2. Explicitly fulfills criteria for "Low-Rank Reparameterization". Does not propose soft prompt prefixes.
3. Primary section: "Low-Rank Reparameterization".
4. No secondary section warranted.
JSON:
[
  {"primary_section": "Low-Rank Reparameterization", "secondary_sections": []}
]

Example 2: Justified Secondary Match (Multi-faceted Contribution)
Analysis:
1. Paper proposes a hybrid vision-language framework combining residual adapter layers with soft prefix tuning.
2. Substantially fulfills both "Additive Adapter Modules" (primary contribution) and "Prompt and Prefix Tuning" (extensive secondary component).
3. Primary section: "Additive Adapter Modules".
4. Secondary section: ["Prompt and Prefix Tuning"].
JSON:
[
  {"primary_section": "Additive Adapter Modules", "secondary_sections": ["Prompt and Prefix Tuning"]}
]

Example 3: Out-of-Scope Fallback
Analysis:
1. Paper presents a legal and societal study on data governance in AI datasets.
2. Fulfills none of the technical PEFT section criteria.
3. Best fit: "General context".
4. Secondary sections empty.
JSON:
[
  {"primary_section": "General context", "secondary_sections": []}
]

### 8. STOP CONDITION
After the brief analysis, output only the single JSON list starting with "[" and ending with "]". Stop immediately after the closing bracket. Do not include markdown commentary, notes, or explanations outside the JSON list.

### INPUT
Question: <<QUESTION>>
Available Sections:
<<SECTIONS>>
Paper:
<<PAPER>>
"""


def _paper_payload(paper: Paper) -> dict:
    return {"title": paper.title, "abstract": paper.abstract or ""}


def _section_payload(section: OutlineSection) -> dict:
    return {"name": section.name, "definition": section.definition, "criteria": section.criteria}


def _build_planner_prompt(question: str, papers: list[Paper], max_sections: int) -> str:
    input_papers = [
        {"id": idx, "title": p.title, "abstract": p.abstract or ""}
        for idx, p in enumerate(papers, start=1)
    ]
    papers_json = json.dumps(input_papers, ensure_ascii=False, indent=2)
    return (
        OUTLINE_PLANNER_PROMPT
        .replace("<<QUESTION>>", question)
        .replace("<<MAX_SECTIONS>>", str(max_sections))
        .replace("<<PAPERS>>", papers_json)
    )


def _build_assigner_prompt(question: str, sections: list[OutlineSection], paper: Paper) -> str:
    sections_json = json.dumps([_section_payload(s) for s in sections], ensure_ascii=False, indent=2)
    paper_json = json.dumps(_paper_payload(paper), ensure_ascii=False, indent=2)
    return (
        PAPER_ASSIGNMENT_PROMPT
        .replace("<<QUESTION>>", question)
        .replace("<<SECTIONS>>", sections_json)
        .replace("<<PAPER>>", paper_json)
    )


def _outline_settings(settings: Settings) -> Settings:
    return settings.model_copy(
        update={"llm_model": settings.outline_model or settings.llm_model, "llm_temperature": 0.0}
    )


def _llm_planner(settings: Settings, raw_log: Optional[list[dict]] = None) -> Planner:
    outline_settings = _outline_settings(settings)

    def plan(question: str, papers: list[Paper], max_sections: int) -> OutlinePlan:
        prompt = _build_planner_prompt(question, papers, max_sections)
        raw = complete_text(outline_settings, prompt)
        if raw_log is not None:
            raw_log.append({"step": "planner", "raw": raw})
        return parse_json_payload(raw, OutlinePlan)

    return plan


def _llm_assigner(settings: Settings, raw_log: Optional[list[dict]] = None) -> Assigner:
    outline_settings = _outline_settings(settings)

    def assign(question: str, sections: list[OutlineSection], paper: Paper) -> AssignmentDraft:
        prompt = _build_assigner_prompt(question, sections, paper)
        raw = complete_text(outline_settings, prompt)
        if raw_log is not None:  # list.append is thread-safe: papers are assigned in parallel threads
            raw_log.append({"step": "assign", "paper_id": paper.id, "raw": raw})
        return parse_json_payload(raw, AssignmentDraft)

    return assign


def _plan_sections(question: str, papers: list[Paper], max_sections: int, planner: Planner) -> list[OutlineSection]:
    """Ask the planner; retry once on a bad answer or a section count outside [2, max_sections], then raise."""
    last_error: Optional[Exception] = None
    for _ in range(OUTLINE_ATTEMPTS):
        try:
            sections = planner(question, papers, max_sections).sections
            if not 2 <= len(sections) <= max_sections:
                raise ValueError(f"expected 2 to {max_sections} sections, got {len(sections)}")
            names = [section.name.lower() for section in sections]
            if len(set(names)) != len(names):
                raise ValueError("section names must be unique")
            return sections
        except Exception as exc:  # bad JSON / schema / bounds / transient LLM error: retry, then raise
            last_error = exc
    assert last_error is not None
    raise last_error


def _assign_one(
    question: str, sections: list[OutlineSection], paper: Paper, assigner: Assigner
) -> AssignmentDraft:
    """Assign one paper; the answer must use real section names. Retries once, then raises."""
    names = {section.name for section in sections}
    last_error: Optional[Exception] = None
    for _ in range(OUTLINE_ATTEMPTS):
        try:
            draft = assigner(question, sections, paper)
            if draft.primary_section != GENERAL_CONTEXT_SECTION and draft.primary_section not in names:
                raise ValueError(f"unknown primary section: {draft.primary_section}")
            unknown = [n for n in draft.secondary_sections if n not in names and n != GENERAL_CONTEXT_SECTION]
            if unknown:
                raise ValueError(f"unknown secondary sections: {unknown}")
            secondary: list[str] = []
            for name in draft.secondary_sections:
                if name != GENERAL_CONTEXT_SECTION and name != draft.primary_section and name not in secondary:
                    secondary.append(name)
            return AssignmentDraft(primary_section=draft.primary_section, secondary_sections=secondary)
        except Exception as exc:
            last_error = exc
    assert last_error is not None
    raise last_error


async def _assign_pass(
    question: str,
    sections: list[OutlineSection],
    papers: list[Paper],
    assigner: Assigner,
) -> tuple[dict[str, AssignmentDraft], dict[str, str]]:
    """Assign every paper; a paper whose answer stays invalid after the retries is reported in the second dict.

    One bad answer must not discard the other papers' assignments (per-paper fault isolation), but when every paper
    fails the assigner or prompt is broken and the first error is raised.
    """
    results = await asyncio.gather(
        *(asyncio.to_thread(_assign_one, question, sections, paper, assigner) for paper in papers),
        return_exceptions=True,
    )
    drafts: dict[str, AssignmentDraft] = {}
    errors: dict[str, str] = {}
    for paper, result in zip(papers, results):
        if isinstance(result, Exception):
            errors[paper.id] = str(result)[:200]
        elif isinstance(result, BaseException):
            raise result
        else:
            drafts[paper.id] = result
    if papers and not drafts:
        raise next(r for r in results if isinstance(r, Exception))
    return drafts, errors


def _outline_cache_key(question: str, model: str, paper_ids: list[str]) -> str:
    raw = f"{OUTLINE_PROMPT_VERSION}|{model}|{question}|{'|'.join(sorted(paper_ids))}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _load_cached_outline(path: Optional[str], key: str) -> Optional[Outline]:
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        record = json.load(handle).get(key)
    return Outline.model_validate(record["outline"]) if record else None


def _store_cached_outline(path: Optional[str], key: str, question: str, outline: Outline) -> None:
    if not path:
        return
    target = Path(path)
    cache: dict = {}
    if target.exists():
        try:
            cache = json.loads(target.read_text(encoding="utf-8"))
        except ValueError:  # corrupt cache file (already reported as a warning on load): start a fresh one
            cache = {}
    cache[key] = {
        "question": question,
        "model": outline.model,
        "prompt_version": outline.prompt_version,
        "outline": outline.model_dump(),
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)


def _rate(count: int, total: int) -> float:
    return round(count / total, 3) if total else 0.0


# Grouping of the "General context" papers (design: the writer covers each group in one sentence).
GENERAL_GROUPING_PROMPT_VERSION = "v1"
MIN_PAPERS_TO_GROUP = 4  # heuristic: two groups of MIN_PAPERS_PER_SECTION papers

GENERAL_GROUPING_PROMPT = """### TASK
Partition the papers below into groups of papers that discuss the same topic or technique, so that a related-work paragraph can discuss each group together. Use only the titles and abstracts.

### RULES
1. Each group has at least 2 papers, a short name and a one-sentence definition of what its papers share.
2. A paper that fits no group is left out of every group. Do not force a paper into a group.
3. Each paper number appears in at most one group. Use only the numbers given.
4. Output only JSON: {"groups": [{"name": "...", "definition": "...", "ids": [1, 2]}]}

### CONTEXT
The related-work section is for this paper: <<QUESTION>>

### PAPERS
<<PAPERS>>
"""

Grouper = Callable[[str, list[Paper]], PaperGroupingDraft]


def _llm_grouper(settings: Settings) -> Grouper:
    outline_settings = _outline_settings(settings)

    def group(question: str, papers: list[Paper]) -> PaperGroupingDraft:
        papers_json = json.dumps(
            [{"id": index, "title": p.title, "abstract": p.abstract or ""} for index, p in enumerate(papers, start=1)],
            ensure_ascii=False,
            indent=2,
        )
        prompt = GENERAL_GROUPING_PROMPT.replace("<<QUESTION>>", question).replace("<<PAPERS>>", papers_json)
        return parse_json_payload(complete_text(outline_settings, prompt), PaperGroupingDraft)

    return group


def repair_groups(draft: PaperGroupingDraft, papers: list[Paper]) -> tuple[list[PaperGroup], list[str]]:
    """Make the model's partition valid by code: numbers outside 1..N are dropped, a number used twice stays in its
    first group, a group left with fewer than MIN_PAPERS_PER_SECTION papers is dissolved and its papers stay
    ungrouped, and duplicate group names get a numeric suffix. Returns the groups and a warning per repair."""

    warnings: list[str] = []
    seen: set[int] = set()
    names: set[str] = set()
    groups: list[PaperGroup] = []
    for raw in draft.groups:
        ids: list[int] = []
        for number in raw.ids:
            if not 1 <= number <= len(papers):
                warnings.append(f"General-context grouping: unknown paper number {number} dropped.")
            elif number in seen:
                warnings.append(f"General-context grouping: paper number {number} was in two groups; kept the first.")
            elif number not in ids:
                ids.append(number)
        if len(ids) < MIN_PAPERS_PER_SECTION:
            warnings.append(f"General-context grouping: group '{raw.name}' has fewer than {MIN_PAPERS_PER_SECTION} valid papers; dissolved.")
            continue
        seen.update(ids)
        name = " ".join(raw.name.split()) or "Group"
        base, suffix = name, 2
        while name.lower() in names:
            name, suffix = f"{base} ({suffix})", suffix + 1
        names.add(name.lower())
        groups.append(
            PaperGroup(name=name, definition=" ".join(raw.definition.split()), paper_ids=[papers[n - 1].id for n in ids])
        )
    return groups, warnings


def group_papers(
    question: str, papers: list[Paper], settings: Settings, grouper: Optional[Grouper] = None
) -> tuple[list[PaperGroup], list[str]]:
    """Group the "General context" papers by shared topic or technique (one LLM call, retried once). Returns the
    groups and warnings; when the call stays unusable or there are fewer than MIN_PAPERS_TO_GROUP papers it returns
    no groups, and the writer covers the papers one by one as before."""

    if len(papers) < MIN_PAPERS_TO_GROUP:
        return [], []
    grouper = grouper or _llm_grouper(settings)
    last_error: Optional[Exception] = None
    for _ in range(OUTLINE_ATTEMPTS):
        try:
            return repair_groups(grouper(question, papers), papers)
        except Exception as exc:  # bad JSON / schema / transient LLM error: retry, then fall back to no groups
            last_error = exc
    return [], [f"General-context grouping failed, papers are covered one by one: {last_error}"]


async def build_outline(
    question: str,
    papers: list[Paper],
    settings: Settings,
    planner: Optional[Planner] = None,
    assigner: Optional[Assigner] = None,
) -> Outline:
    """Generate (or load from cache) the intent-driven outline and assign every paper to it (DEC-ARCH-11).

    Steps: plan 2..N//2 sections -> assign each paper with the sections in forward order and in reversed order ->
    re-ask the papers whose primary section differs, in a rotated order, and take the majority -> move sections
    with fewer than 2 primary papers into "General context". Papers are matched by paper_id; `papers` is not reordered.
    """
    paper_ids = [paper.id for paper in papers]
    if len(set(paper_ids)) != len(paper_ids):
        raise ValueError("paper ids must be unique")
    max_sections = len(papers) // 2
    if max_sections < MIN_PAPERS_PER_SECTION:
        raise ValueError(f"an outline needs at least {2 * MIN_PAPERS_PER_SECTION} papers, got {len(papers)}")

    model = settings.outline_model or settings.llm_model
    warnings: list[str] = []
    key = _outline_cache_key(question, model, paper_ids)
    try:
        cached = _load_cached_outline(settings.outline_cache_path, key)
    except (OSError, ValueError) as exc:  # unreadable or corrupt cache: treat as a miss
        cached = None
        warnings.append(f"Outline cache unreadable, regenerating: {exc}")
    if cached is not None:
        return cached

    raw_log: list[dict] = []  # the raw answers of the default LLM calls (kept in diagnostics to audit the parsing)
    planner = planner or _llm_planner(settings, raw_log)
    assigner = assigner or _llm_assigner(settings, raw_log)

    sections = await asyncio.to_thread(_plan_sections, question, papers, max_sections, planner)
    forward, forward_errors = await _assign_pass(question, sections, papers, assigner)
    reverse, reverse_errors = await _assign_pass(question, list(reversed(sections)), papers, assigner)
    failed = {**reverse_errors, **forward_errors}  # papers without both of the first two passes

    disagreeing = [
        p for p in papers if p.id not in failed and forward[p.id].primary_section != reverse[p.id].primary_section
    ]
    rotated = sections[1:] + sections[:1]
    third, third_errors = await _assign_pass(question, rotated, disagreeing, assigner) if disagreeing else ({}, {})

    chosen: dict[str, PaperAssignment] = {}
    for paper in papers:
        if paper.id in failed:
            warnings.append(f"Paper {paper.id}: assignment failed ({failed[paper.id]}); placed in '{GENERAL_CONTEXT_SECTION}'.")
            chosen[paper.id] = PaperAssignment(
                paper_id=paper.id,
                primary_section=GENERAL_CONTEXT_SECTION,
                order_agreement=False,
                low_confidence=True,
            )
            continue
        passes = [forward[paper.id], reverse[paper.id]]
        agree = passes[0].primary_section == passes[1].primary_section
        low_confidence = False
        if agree:
            primary = passes[0].primary_section
        else:
            if paper.id in third:
                passes.append(third[paper.id])
            else:
                warnings.append(f"Paper {paper.id}: third pass failed ({third_errors.get(paper.id)}); forward pass kept.")
            votes = [d.primary_section for d in passes]
            primary = next((v for v in votes if votes.count(v) >= 2), forward[paper.id].primary_section)
            low_confidence = votes.count(primary) < 2
        source = next(d for d in passes if d.primary_section == primary)
        chosen[paper.id] = PaperAssignment(
            paper_id=paper.id,
            primary_section=primary,
            secondary_sections=list(source.secondary_sections),
            order_agreement=agree,
            low_confidence=low_confidence,
        )

    primary_papers = {section.name: 0 for section in sections}
    for assignment in chosen.values():
        if assignment.primary_section in primary_papers:
            primary_papers[assignment.primary_section] += 1
    removed = [name for name, count in primary_papers.items() if count < MIN_PAPERS_PER_SECTION]
    for name in removed:
        warnings.append(
            f"Section '{name}' had {primary_papers[name]} primary paper(s) (< {MIN_PAPERS_PER_SECTION}); "
            f"moved to '{GENERAL_CONTEXT_SECTION}'."
        )
    kept = [section for section in sections if section.name not in removed]
    for assignment in chosen.values():
        if assignment.primary_section in removed:
            assignment.primary_section = GENERAL_CONTEXT_SECTION
        assignment.secondary_sections = [n for n in assignment.secondary_sections if n not in removed]
    for assignment in chosen.values():
        if assignment.low_confidence and assignment.paper_id not in failed:
            warnings.append(f"Paper {assignment.paper_id}: three passes gave three different sections.")

    assignments = [chosen[paper.id] for paper in papers]
    total = len(assignments)
    outline = Outline(
        sections=kept,
        assignments=assignments,
        diagnostics={
            "paper_count": total,
            "sections_planned": len(sections),
            "sections_final": len(kept),
            "sections_removed": removed,
            "order_agreement_rate": _rate(sum(a.order_agreement for a in assignments), total),
            "secondary_rate": _rate(sum(bool(a.secondary_sections) for a in assignments), total),
            "general_context_rate": _rate(
                sum(a.primary_section == GENERAL_CONTEXT_SECTION for a in assignments), total
            ),
            "low_confidence_count": sum(a.low_confidence for a in assignments),
            "assignment_failed_count": len(failed),
            **({"raw_answers": raw_log} if raw_log else {}),
        },
        warnings=warnings,
        prompt_version=OUTLINE_PROMPT_VERSION,
        model=model,
    )
    try:
        _store_cached_outline(settings.outline_cache_path, key, question, outline)
    except OSError as exc:
        outline.warnings.append(f"Outline cache not written: {exc}")
    return outline


# --- Global partition outline (DEC-EVAL-21, arm A2) ---
# One call sees all papers and returns the groups; a paper that fits no group stays in "General context". There is no
# planner/assigner pair, no second order and no secondary section. Bump the version when the prompt changes.
PARTITION_PROMPT_VERSION = "v2"

Partitioner = Callable[[str, list[Paper], int], PartitionDraft]

OUTLINE_PARTITION_PROMPT = """### 1. ROLE
You are a Senior Academic Literature Editor and Corpus Partitioning Specialist who organizes a set of scientific papers into thematic groups for a related-work text.

### 2. TASK
Given a research question and N candidate papers (title and abstract), partition the papers into distinct peer thematic groups in ONE pass, looking at all papers together. Each group becomes one comparative section of the related-work text, facilitating multi-document synthesis (citing multiple papers per sentence or comparative proposition). A paper whose core technical contribution fits no group stays out of every group.

### 3. CONTEXT
- Input: A research question, an integer `max_groups`, and the candidate scientific papers as a JSON list under INPUT; each paper has an integer "id" (1 to N), a "title" and an "abstract".
- Downstream use: Each group is written as a synthesized comparative paragraph comparing its papers side by side. A group is useful only if its papers share a technical dilemma, paradigm, or mechanism that can be meaningfully contrasted.
- Honest Leave-Out Standard: A paper left out of all groups is covered separately in a short background paragraph ('General context'). Leaving a paper out is completely acceptable and strictly superior to forcing an unrelated paper into a group.

### 4. INSTRUCTIONS (Do's & Don'ts)
DO'S:
1. [Single Comparative Axis]: Partition along one unified comparative axis demanded by the research question (e.g., algorithmic mechanisms, architectural paradigms, or learning formulations).
2. [Core Contribution De-biasing]: Evaluate each paper strictly on its primary proposed method and novel technical claim. Completely ignore mentioned baselines, background motivations, and evaluation datasets.
3. [Uniform Conceptual Granularity]: Ensure all groups sit at the same level of conceptual abstraction (methodological families or paradigms, e.g., 'Low-Rank Parameterization' or 'Residual Bottleneck Adapters', never an isolated algorithm variant).
4. [Minimum Cardinality (>= 2 Papers)]: Every group must contain at least 2 paper ids to enable cross-document synthesis.
5. [Operational Verification Criteria]: `criteria` must be exactly one sentence with an active operational verb stating what a member paper introduces, modifies, or benchmarks (e.g., 'The paper formulates/proposes/optimizes...'), never passive or vague verbs ('explores', 'discusses').
6. [Leave Out Honestly]: Omit a paper from all groups whenever its core contribution does not satisfy any group's operational criteria.

DON'TS:
1. [NO Forcing]: NEVER assign a paper to a group merely to avoid leaving it out.
2. [NO Baseline or Dataset Matching]: NEVER cluster papers based on shared evaluation benchmarks (e.g., GLUE, ImageNet), application domains (e.g., healthcare, finance), model parameter scales, or cited baseline methods.
3. [NO Granularity Mixing]: NEVER make a specific variant or algorithm a sibling to a broad category family.
4. [NO Double Membership]: NEVER list a paper id in more than one group.
5. [NO Single-Paper Groups]: NEVER create a group for only one paper, and NEVER name a group after a paper title or author.
6. [NO Catch-All Names]: NEVER name a group 'General context', 'Background', 'Introduction', 'Related Work', or 'Miscellaneous'.
7. [NO Invented Ids]: Use only ids from 1 to N verbatim.

### 5. CHAIN OF THOUGHT (CoT Reasoning)
Conduct a 5-step analysis silently before outputting JSON (do not include the reasoning in the output):
1. Primary Axis Identification: Determine the single comparative axis demanded by the research question (e.g., technical mechanism, architectural structure, or optimization objective).
2. Contribution De-noising: For each paper, extract its core proposed innovation while stripping away cited baselines, benchmark datasets, and peripheral application domains.
3. Consensus Clustering: Group papers that share a core technical premise or dilemma that can be contrasted side by side.
4. Granularity & Cardinality Audit: Verify that candidate groups are at uniform abstraction levels (families/paradigms) and each contains >= 2 papers. If doubtful or solitary, leave the paper out. If groups exceed `max_groups`, merge closest thematic peers.
5. Operational Criteria Formulation & Verification: Formulate sharp, testable inclusion criteria with active operational verbs. Verify that each paper id appears at most once and falls within 1 to N.

### 6. OUTPUT FORMAT
Output exactly ONE valid JSON list with this schema:
[
  {
    "name": "<concise academic title, 2 to 6 words>",
    "definition": "<one sentence stating the technical scope of the group>",
    "criteria": "<one sentence operational rule with an active verb>",
    "ids": [<paper ids>]
  }
]

### 7. EXAMPLES
Example:
Question: How do extractive summarization methods handle long documents?
Papers (titles only, for illustration): 1 "Graph-based sentence ranking for long reports", 2 "A hierarchical encoder for long inputs", 3 "A corpus of long scientific articles", 4 "Centrality scoring over sentence graphs", 5 "Segment-level encoders with global attention", 6 "Block-wise encoding of long documents", 7 "Evaluating summaries with a new metric".
Answer:
[
  {
    "name": "Graph-Based Sentence Ranking",
    "definition": "Methods that score sentences by their position in a similarity graph over the document.",
    "criteria": "The paper ranks or selects sentences using graph centrality or graph propagation.",
    "ids": [1, 4]
  },
  {
    "name": "Hierarchical Long-Input Encoders",
    "definition": "Neural encoders that split a long document into segments and combine segment representations.",
    "criteria": "The paper encodes a long document with a segment-level or block-level hierarchy before selecting sentences.",
    "ids": [2, 5, 6]
  }
]
Papers 3 (a dataset) and 7 (an evaluation metric) are left out of both groups.

### 8. STOP CONDITION
Output only the single JSON list starting with "[" and ending with "]". Stop immediately after the closing bracket. Do not include markdown commentary, notes, or explanations outside the JSON list.

### INPUT
Question: <<QUESTION>>
Max groups: <<MAX_GROUPS>>
Papers:
<<PAPERS>>
"""


def _build_partition_prompt(question: str, papers: list[Paper], max_groups: int) -> str:
    papers_json = json.dumps(
        [{"id": index, "title": p.title, "abstract": p.abstract or ""} for index, p in enumerate(papers, start=1)],
        ensure_ascii=False,
        indent=2,
    )
    return (
        OUTLINE_PARTITION_PROMPT
        .replace("<<QUESTION>>", question)
        .replace("<<MAX_GROUPS>>", str(max_groups))
        .replace("<<PAPERS>>", papers_json)
    )


def _llm_partitioner(settings: Settings) -> Partitioner:
    outline_settings = _outline_settings(settings)

    def partition(question: str, papers: list[Paper], max_groups: int) -> PartitionDraft:
        raw = complete_text(outline_settings, _build_partition_prompt(question, papers, max_groups))
        return parse_json_payload(raw, PartitionDraft)

    return partition


def repair_partition(
    draft: PartitionDraft, papers: list[Paper]
) -> tuple[list[tuple[OutlineSection, list[str]]], list[str], list[str]]:
    """Make the model's partition valid by code: numbers outside 1..N are dropped, a number used twice stays in its
    first group, a group left with fewer than MIN_PAPERS_PER_SECTION papers or without a definition is dissolved and
    its papers stay ungrouped, a reserved or repeated name gets a safe name, and an empty `criteria` reuses the
    definition. Returns (section, paper ids) pairs, the names of the dissolved groups and a warning per repair."""

    warnings: list[str] = []
    dissolved: list[str] = []
    seen: set[int] = set()
    names: set[str] = set()
    kept: list[tuple[OutlineSection, list[str]]] = []
    for raw in draft.groups:
        ids: list[int] = []
        for number in raw.ids:
            if not 1 <= number <= len(papers):
                warnings.append(f"Partition: unknown paper number {number} dropped.")
            elif number in seen:
                warnings.append(f"Partition: paper number {number} was in two groups; kept the first.")
            elif number not in ids:
                ids.append(number)
        definition = " ".join(raw.definition.split())
        if len(ids) < MIN_PAPERS_PER_SECTION or not definition:
            dissolved.append(raw.name)
            warnings.append(f"Partition: group '{raw.name}' has fewer than {MIN_PAPERS_PER_SECTION} valid papers or no definition; dissolved.")
            continue
        seen.update(ids)
        name = " ".join(raw.name.split()) or "Group"
        if name.lower() == GENERAL_CONTEXT_SECTION.lower():
            warnings.append(f"Partition: group name '{name}' is reserved; renamed 'Group'.")
            name = "Group"
        base, suffix = name, 2
        while name.lower() in names:
            name, suffix = f"{base} ({suffix})", suffix + 1
        names.add(name.lower())
        criteria = " ".join(raw.criteria.split()) or definition
        kept.append((OutlineSection(name=name, definition=definition, criteria=criteria), [papers[n - 1].id for n in ids]))
    return kept, dissolved, warnings


def _partition_cache_key(question: str, model: str, paper_ids: list[str]) -> str:
    raw = f"partition-{PARTITION_PROMPT_VERSION}|{model}|{question}|{'|'.join(sorted(paper_ids))}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


async def build_partition_outline(
    question: str,
    papers: list[Paper],
    settings: Settings,
    partitioner: Optional[Partitioner] = None,
) -> Outline:
    """Global partition outline (DEC-EVAL-21, arm A2): one LLM call (retried once) groups all papers; groups of fewer
    than 2 papers are dissolved and their papers, like any paper left out by the model, go to "General context". Same
    cache file as `build_outline`, different key. Raises when no usable group is left after the attempts."""
    paper_ids = [paper.id for paper in papers]
    if len(set(paper_ids)) != len(paper_ids):
        raise ValueError("paper ids must be unique")
    max_groups = len(papers) // 2
    if max_groups < MIN_PAPERS_PER_SECTION:
        raise ValueError(f"an outline needs at least {2 * MIN_PAPERS_PER_SECTION} papers, got {len(papers)}")

    model = settings.outline_model or settings.llm_model
    warnings: list[str] = []
    key = _partition_cache_key(question, model, paper_ids)
    try:
        cached = _load_cached_outline(settings.outline_cache_path, key)
    except (OSError, ValueError) as exc:  # unreadable or corrupt cache: treat as a miss
        cached = None
        warnings.append(f"Outline cache unreadable, regenerating: {exc}")
    if cached is not None:
        return cached

    partitioner = partitioner or _llm_partitioner(settings)
    last_error: Optional[Exception] = None
    for _ in range(OUTLINE_ATTEMPTS):
        try:
            draft = await asyncio.to_thread(partitioner, question, papers, max_groups)
            kept, dissolved, repair_warnings = repair_partition(draft, papers)
            if not kept:
                raise ValueError("the partition has no group of at least 2 papers")
            break
        except Exception as exc:  # bad JSON / schema / empty partition / transient LLM error: retry, then raise
            last_error = exc
    else:
        assert last_error is not None
        raise last_error

    warnings.extend(repair_warnings)
    if len(draft.groups) > max_groups:
        warnings.append(f"Partition proposed {len(draft.groups)} groups, above the bound of {max_groups}.")
    group_of = {paper_id: section.name for section, ids in kept for paper_id in ids}
    assignments = [
        PaperAssignment(paper_id=paper.id, primary_section=group_of.get(paper.id, GENERAL_CONTEXT_SECTION))
        for paper in papers
    ]
    outline = Outline(
        sections=[section for section, _ in kept],
        assignments=assignments,
        diagnostics={
            "mode": "partition",
            "paper_count": len(papers),
            "sections_planned": len(draft.groups),
            "sections_final": len(kept),
            "sections_removed": dissolved,
            "general_context_rate": _rate(sum(a.primary_section == GENERAL_CONTEXT_SECTION for a in assignments), len(papers)),
        },
        warnings=warnings,
        prompt_version=f"partition-{PARTITION_PROMPT_VERSION}",
        model=model,
    )
    try:
        _store_cached_outline(settings.outline_cache_path, key, question, outline)
    except OSError as exc:
        outline.warnings.append(f"Outline cache not written: {exc}")
    return outline


OutlineBuilder = Callable[[str, list[Paper], Settings], Awaitable[Outline]]
