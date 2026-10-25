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
)

# Bump when either prompt below changes: it invalidates cached outlines (DEC-ARCH-11, DEC-ARCH-25).
OUTLINE_PROMPT_VERSION = "v3"
OUTLINE_ATTEMPTS = 2
MIN_PAPERS_PER_SECTION = 2

# (question, papers, max_sections) -> OutlinePlan, and (question, ordered sections, paper) -> AssignmentDraft.
# Both are synchronous and run in worker threads; tests inject fakes.
Planner = Callable[[str, list[Paper], int], OutlinePlan]
Assigner = Callable[[str, list[OutlineSection], Paper], AssignmentDraft]

OUTLINE_PLANNER_PROMPT = """### 1. ROLE (Persona)
You are a senior academic editor and scientific literature synthesis architect in Computer Science specializing in thematic decomposition, taxonomy induction, and comparative literature review structuring (grounded in CHIME, TaxoBench, and CORWA frameworks).

### 2. TASK
Given a research question, candidate paper metadata (title and abstract), and the maximum allowed sections `max_sections`, synthesize a flat outline of distinct, peer thematic sections.
- The sections must capture the primary comparative axes or methodological paradigms demanded by the research question.
- Each section must be substantiated by multiple papers in the retrieved pool to facilitate cross-document synthesis.

### 3. CONTEXT
You serve as the outline planning engine for VERA, an evidence-grounded scientific literature synthesis system.
- Downstream, each paper is assigned to exactly one primary section and written as a dedicated paragraph featuring multi-document comparative synthesis (CORWA Multi_summ and Narrative_cite patterns).
- Sections with fewer than 2 supporting papers violate the Minimum Cluster Cardinality principle (TaxoBench) and are pruned into "General context".
- A well-designed outline strictly avoids single-paper silos and thematic leakage.

### 4. INSTRUCTIONS (Do's & Don'ts - Grounded in Scientific Taxonomy Literature)
DO'S:
1. [Uniform Conceptual Granularity (CHIME Sibling Coherence)]: Ensure all proposed sections exist at the same level of conceptual abstraction. Do not mix fine-grained algorithm variants with broad overarching technical paradigms.
2. [Taxonomic Facet Purity (CHIME Category Purity)]: Partition the outline along a single coherent comparative axis demanded by the QUESTION (e.g., algorithmic mechanisms, architectural paradigms, or learning objectives).
3. [Minimum Cluster Cardinality (TaxoBench)]: Propose sections between 2 and max_sections such that each section can realistically group at least 2 papers.
4. [Rigorous Section Triplet]:
   - `name`: Concise academic title (2 to 6 words).
   - `definition`: Exactly one sentence defining the exact technical scope of the section.
   - `criteria`: Exactly one sentence stating the testable operational rule used to verify whether a paper belongs to this section.
5. [Mutual Distinction]: Formulate criteria with sharp decision boundaries to prevent thematic overlap and over-generalization (AutoSurvey).

DON'TS:
1. [NO Granularity Mixing]: NEVER make a specific variant/technique a sibling to a broad category family (e.g., do not place "LoRA" as a sibling to "Parameter-Efficient Fine-Tuning").
2. [NO Orthogonal Conflation]: NEVER classify by auxiliary attributes such as dataset names, application domains, or evaluation metrics unless explicitly demanded by the research question.
3. [NO Single-Paper Sections]: NEVER create a section intended for only one paper, and NEVER name a section after a paper title or author.
4. [NO Hierarchy]: The outline must remain strictly flat (no subsections).
5. [NO Catch-All Names]: NEVER name a section "General context", "Background", "Introduction", "Related Work", or "Miscellaneous".

### 5. CHAIN OF THOUGHT (CoT Reasoning)
Conduct a 5-step analysis before outputting JSON:
1. Question Decomposition: Identify the core comparative axes, technical dilemmas, or methodological facets required by the research question.
2. Candidate Mapping & Clustering: Scan candidate abstracts and map them to technical clusters.
3. Granularity & Cardinality Audit: Verify that candidate clusters are at the same abstraction level and each is supported by >= 2 papers. Merge sub-granular clusters into their parent paradigm.
4. Bound & Overlap Check: If valid clusters exceed max_sections, merge the closest thematic peers.
5. Operational Criteria Formulation: Draft unambiguous inclusion criteria for each section to serve as downstream classification filters.

### 6. OUTPUT FORMAT
Provide the brief analysis first, followed by exactly ONE valid JSON object conforming to this schema:
{"sections": [{"name": "<string>", "definition": "<string>", "criteria": "<string>"}]}

### 7. EXAMPLES
Example:
Question: How do parameter-efficient fine-tuning (PEFT) methods compare in adaptation of large vision-language models?
Analysis:
1. Question asks for comparative axes among PEFT paradigms for vision-language models.
2. Retrieved papers cluster into: additive adapter modules, low-rank reparameterization, and prompt/prefix tuning.
3. Each cluster contains multiple papers (>= 2). Sibling granularities are uniform.
4. Three sections fit well within max_sections (e.g., 5).
5. Criteria define distinct mathematical mechanisms (inserting bottleneck layers vs rank decomposition vs soft prompt prefixes).
JSON:
{"sections": [
  {"name": "Additive Adapter Modules",
   "definition": "Techniques that insert lightweight trainable bottleneck feed-forward layers into frozen model architectures.",
   "criteria": "The paper introduces, modifies, or benchmarks additive residual adapter layers within vision or language backbones."},
  {"name": "Low-Rank Reparameterization",
   "definition": "Methods that parameterize weight updates via low-rank matrix decomposition during adaptation.",
   "criteria": "The paper formulates weight updates as low-rank matrix products (e.g., LoRA, QLoRA) for parameter reduction."},
  {"name": "Prompt and Prefix Tuning",
   "definition": "Approaches that optimize continuous prepended virtual tokens while keeping all model parameters frozen.",
   "criteria": "The paper prepends learnable continuous prompts or prefix vectors to sequence representations."}
]}

### 8. STOP CONDITION
After the brief analysis, output only the single JSON object starting with "{" and ending with "}". Stop immediately after the closing brace. Do not include markdown commentary, notes, or explanations outside the JSON object.

### INPUT DATA
Question: <<QUESTION>>
Max sections: <<MAX_SECTIONS>>
Papers:
<<PAPERS>>
"""

PAPER_ASSIGNMENT_PROMPT = """### 1. ROLE (Persona)
You are an expert scientific bibliographer and literature classification specialist (grounded in CHIME claim assignment and CORWA multi-document discourse frameworks).

### 2. TASK
Given a research question, an outline (sections with definitions and operational criteria), and ONE research paper (title and abstract), assign the paper to its exact `primary_section` and, only if strictly justified, its `secondary_sections`.

### 3. CONTEXT
You serve as the evidence-to-section assignment engine for VERA, an evidence-grounded scientific literature synthesis system.
- Sections are presented in arbitrary order carrying zero priority.
- Downstream, each paper is synthesized into the narrative paragraph of its primary section. 
- High-fidelity assignment prevents citation leakage and factual over-generalization (AutoSurvey).

### 4. INSTRUCTIONS (Do's & Don'ts - Grounded in Literature Review Science)
DO'S:
1. [Core Contribution Matching (CHIME)]: Evaluate the paper strictly on its primary proposed method and central claim as stated in the title and abstract, not incidental keywords.
2. [Operational Criteria Compliance]: A paper belongs to a section if and only if its abstract provides explicit evidence satisfying that section's `criteria`.
3. [Exact Primary Assignment]: `primary_section` must be one verbatim section name copied exactly from the outline, or exactly "General context" if the paper does not meet any section's criteria.
4. [Conservative Secondary Assignment (GRASP Overlap Protocol)]: Assign `secondary_sections` only when the abstract makes an explicit, substantial secondary technical contribution that independently fulfills another section's criteria. Most papers should have an empty list.

DON'TS:
1. [NO Superficial Keyword Matching]: NEVER assign a paper based on background mentions or cited baseline references; match only against what THIS paper develops or benchmarks.
2. [NO Hallucinated Names]: NEVER alter, abbreviate, or invent section names.
3. [NO Redundant Assignment]: NEVER repeat the `primary_section` inside `secondary_sections`.
4. [NO General Context in Secondary]: NEVER use "General context" as a secondary section.
5. [NO Position Bias]: Do NOT favor sections based on their order of appearance in the prompt.

### 5. CHAIN OF THOUGHT (CoT Reasoning)
Conduct a 4-step analysis before outputting JSON:
1. Core Contribution Extraction: In 1-2 lines, state the primary technical innovation and the empirical focus of the paper.
2. Systematic Criteria Audit: Test the core contribution against each section's operational criteria one by one.
3. Primary Assignment Resolution: Identify the single strongest match. If no section criteria are satisfied, designate "General context".
4. Secondary Evidence Verification: Check if the abstract contains separate, substantive evidence satisfying another section's criteria. If doubtful or minor, leave empty.

### 6. OUTPUT FORMAT
Provide the brief analysis first, followed by exactly ONE valid JSON object conforming to this schema:
{"primary_section": "<string>", "secondary_sections": ["<string>", ...]}

### 7. EXAMPLES
Example 1: Single Primary Match
Analysis:
1. Paper proposes QLoRA, quantizing base models to 4-bit while learning low-rank adapters.
2. Explicitly fulfills criteria for "Low-Rank Reparameterization". Does not propose soft prompt prefixes.
3. Primary section: "Low-Rank Reparameterization".
4. No secondary section warranted.
JSON:
{"primary_section": "Low-Rank Reparameterization", "secondary_sections": []}

Example 2: Justified Secondary Match (Multi-faceted Contribution)
Analysis:
1. Paper proposes a hybrid vision-language framework combining residual adapter layers with soft prefix tuning.
2. Substantially fulfills both "Additive Adapter Modules" (primary contribution) and "Prompt and Prefix Tuning" (extensive secondary component).
3. Primary section: "Additive Adapter Modules".
4. Secondary section: ["Prompt and Prefix Tuning"].
JSON:
{"primary_section": "Additive Adapter Modules", "secondary_sections": ["Prompt and Prefix Tuning"]}

Example 3: Out-of-Scope Fallback
Analysis:
1. Paper presents a legal and societal study on data governance in AI datasets.
2. Fulfills none of the technical PEFT section criteria.
3. Best fit: "General context".
4. Secondary sections empty.
JSON:
{"primary_section": "General context", "secondary_sections": []}

### 8. STOP CONDITION
After the brief analysis, output only the single JSON object starting with "{" and ending with "}". Stop immediately after the closing brace. Do not include markdown commentary, notes, or explanations outside the JSON object.

### INPUT DATA
Question: <<QUESTION>>
Available Sections:
<<SECTIONS>>
Paper:
<<PAPER>>
"""


def _paper_payload(paper: Paper) -> dict:
    return {"paper_id": paper.id, "title": paper.title, "abstract": paper.abstract or ""}


def _section_payload(section: OutlineSection) -> dict:
    return {"name": section.name, "definition": section.definition, "criteria": section.criteria}


def _build_planner_prompt(question: str, papers: list[Paper], max_sections: int) -> str:
    papers_json = json.dumps([_paper_payload(p) for p in papers], ensure_ascii=False, indent=2)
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


def _llm_planner(settings: Settings) -> Planner:
    outline_settings = _outline_settings(settings)

    def plan(question: str, papers: list[Paper], max_sections: int) -> OutlinePlan:
        prompt = _build_planner_prompt(question, papers, max_sections)
        raw = complete_text(outline_settings, prompt)
        return parse_json_payload(raw, OutlinePlan)

    return plan


def _llm_assigner(settings: Settings) -> Assigner:
    outline_settings = _outline_settings(settings)

    def assign(question: str, sections: list[OutlineSection], paper: Paper) -> AssignmentDraft:
        prompt = _build_assigner_prompt(question, sections, paper)
        raw = complete_text(outline_settings, prompt)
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
) -> dict[str, AssignmentDraft]:
    drafts = await asyncio.gather(
        *(asyncio.to_thread(_assign_one, question, sections, paper, assigner) for paper in papers)
    )
    return {paper.id: draft for paper, draft in zip(papers, drafts)}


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

    planner = planner or _llm_planner(settings)
    assigner = assigner or _llm_assigner(settings)

    sections = await asyncio.to_thread(_plan_sections, question, papers, max_sections, planner)
    forward = await _assign_pass(question, sections, papers, assigner)
    reverse = await _assign_pass(question, list(reversed(sections)), papers, assigner)

    disagreeing = [p for p in papers if forward[p.id].primary_section != reverse[p.id].primary_section]
    rotated = sections[1:] + sections[:1]
    third = await _assign_pass(question, rotated, disagreeing, assigner) if disagreeing else {}

    chosen: dict[str, PaperAssignment] = {}
    for paper in papers:
        passes = [forward[paper.id], reverse[paper.id]]
        agree = passes[0].primary_section == passes[1].primary_section
        low_confidence = False
        if agree:
            primary = passes[0].primary_section
        else:
            passes.append(third[paper.id])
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
        if assignment.low_confidence:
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


OutlineBuilder = Callable[[str, list[Paper], Settings], Awaitable[Outline]]
