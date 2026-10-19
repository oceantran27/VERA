from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Awaitable, Callable, Optional

from app.config import Settings
from app.llm import dspy, dspy_context, parse_json_payload
from app.models import (
    GENERAL_CONTEXT_SECTION,
    AssignmentDraft,
    Outline,
    OutlinePlan,
    OutlineSection,
    Paper,
    PaperAssignment,
)

# Bump when either prompt below changes: it invalidates cached outlines (DEC-ARCH-11).
OUTLINE_PROMPT_VERSION = "v1"
OUTLINE_ATTEMPTS = 2
MIN_PAPERS_PER_SECTION = 2

# (question, papers, max_sections) -> OutlinePlan, and (question, ordered sections, paper) -> AssignmentDraft.
# Both are synchronous and run in worker threads; tests inject fakes.
Planner = Callable[[str, list[Paper], int], OutlinePlan]
Assigner = Callable[[str, list[OutlineSection], Paper], AssignmentDraft]

if dspy is not None:

    class OutlinePlannerSignature(dspy.Signature):
        """ROLE
        You are a senior researcher who plans the structure of the Related Work section of a paper.

        TASK
        Given one research question and the title and abstract of each retrieved paper, propose the
        sections of a flat outline. Each section is one aspect of the question that a reader needs, and
        should be answerable by several of the given papers together.

        CONTEXT
        - The outline is built once and fixed. Later, each paper is assigned to exactly one primary section
          (optionally one or more secondary sections), and the text of a section is written only from the
          papers assigned to it.
        - A section that fewer than 2 papers can support is useless: the system deletes it and moves its
          papers to a catch-all section. Papers that fit no section are put in that catch-all
          automatically; do NOT create a section for general background or for leftovers.
        - max_sections is the largest number of sections allowed. The smallest is 2.

        INSTRUCTIONS
        MUST:
        - Choose the number of sections yourself, between 2 and max_sections. Do not aim for a fixed number.
        - Derive sections from what the QUESTION asks (its aspects, the axes it compares or asks to evaluate)
          and check that the given papers can fill them. Prefer axes that split the papers into groups of at
          least 2.
        - Give each section: name (2 to 6 words), definition (one sentence: what the section covers) and
          criteria (one sentence: how to decide that a paper belongs in it).
        - Keep sections distinct: a paper should clearly belong to one section more than to the others.
        MUST NOT:
        - Do not make a section per paper, and do not use a paper title as a section name.
        - Do not add topics that are neither in the question nor in the given papers.
        - Do not nest sections and do not name a section "General context".

        REASONING STEPS (analysis only)
        1. State the aspects the question asks for.
        2. For each aspect, list which of the given papers (by paper_id) address it.
        3. Keep aspects supported by at least 2 papers; merge or drop the others.
        4. If more than max_sections remain, merge the closest ones.
        5. Check the names are distinct and the criteria separate the sections.

        OUTPUT FORMAT
        Only one JSON object:
        {"sections": [{"name": "<string>", "definition": "<string>", "criteria": "<string>"}]}

        EXAMPLE
        Question: How do Adam, RMSprop and SGD with momentum differ in convergence of deep neural network training?
        {"sections": [
          {"name": "Adaptive learning-rate methods",
           "definition": "Optimizers that scale the step size per parameter, such as Adam and RMSprop.",
           "criteria": "The paper proposes, analyses or evaluates a per-parameter adaptive optimizer."},
          {"name": "Momentum-based SGD",
           "definition": "Stochastic gradient descent with momentum and its convergence behaviour.",
           "criteria": "The paper studies SGD with momentum or Nesterov acceleration."}]}

        STOP
        Stop right after the closing brace of the JSON. Write nothing else.
        """

        question = dspy.InputField()
        papers_json = dspy.InputField(desc="JSON list of {paper_id, title, abstract}")
        max_sections = dspy.InputField(desc="largest number of sections allowed")
        outline_json = dspy.OutputField(
            desc='JSON object: {"sections": [{"name": str, "definition": str, "criteria": str}]}'
        )

    class PaperAssignmentSignature(dspy.Signature):
        """ROLE
        You are a careful research librarian who files one paper under the section of an outline that fits it best.

        TASK
        Given a research question, an outline (sections with definition and criteria) and ONE paper
        (title and abstract), name its primary section and, only if clearly justified, its secondary sections.

        CONTEXT
        - The sections are listed in an arbitrary order. The order carries no priority and no importance;
          do not prefer the first or the last section.
        - The paper's text is used later to write the primary section. Most papers belong to exactly one section.

        INSTRUCTIONS
        MUST:
        - Decide from the title and abstract only, using each section's definition and criteria.
        - primary_section must be one section name copied exactly, or exactly "General context" when
          the paper fits no section.
        - secondary_sections must be a (usually empty) list of other section names copied exactly. Add one
          only when the abstract contains separate, explicit content that satisfies that section's criteria.
        MUST NOT:
        - Do not invent section names, and do not list the primary section again as a secondary one.
        - Do not use "General context" as a secondary section.
        - Do not judge the quality of the paper.

        REASONING STEPS (analysis only)
        1. Summarize in one line what the paper does.
        2. Compare it with the criteria of every section, one by one.
        3. Choose the best match, or "General context" if none matches.
        4. Check each secondary section against explicit abstract content; drop it if unsure.

        OUTPUT FORMAT
        Only one JSON object:
        {"primary_section": "<string>", "secondary_sections": ["<string>", ...]}

        EXAMPLE
        {"primary_section": "Adaptive learning-rate methods", "secondary_sections": []}

        STOP
        Stop right after the closing brace of the JSON. Write nothing else.
        """

        question = dspy.InputField()
        sections_json = dspy.InputField(desc="JSON list of {name, definition, criteria}")
        paper_json = dspy.InputField(desc="JSON object {paper_id, title, abstract}")
        assignment_json = dspy.OutputField(
            desc='JSON object: {"primary_section": str, "secondary_sections": [str, ...]}'
        )


def _paper_payload(paper: Paper) -> dict:
    return {"paper_id": paper.id, "title": paper.title, "abstract": paper.abstract or ""}


def _section_payload(section: OutlineSection) -> dict:
    return {"name": section.name, "definition": section.definition, "criteria": section.criteria}


def _outline_settings(settings: Settings) -> Settings:
    return settings.model_copy(
        update={"llm_model": settings.outline_model or settings.llm_model, "llm_temperature": 0.0}
    )


def _llm_planner(settings: Settings) -> Planner:
    if dspy is None:
        raise RuntimeError("dspy is not installed. Install dspy-ai to use the outline planner.")
    outline_settings = _outline_settings(settings)

    def plan(question: str, papers: list[Paper], max_sections: int) -> OutlinePlan:
        with dspy_context(outline_settings):
            # ChainOfThought keeps the analysis in a separate `reasoning` field; only `outline_json` is parsed.
            prediction = dspy.ChainOfThought(OutlinePlannerSignature)(
                question=question,
                papers_json=json.dumps([_paper_payload(p) for p in papers], ensure_ascii=False),
                max_sections=str(max_sections),
            )
        return parse_json_payload(prediction.outline_json, OutlinePlan)

    return plan


def _llm_assigner(settings: Settings) -> Assigner:
    if dspy is None:
        raise RuntimeError("dspy is not installed. Install dspy-ai to use the outline assigner.")
    outline_settings = _outline_settings(settings)

    def assign(question: str, sections: list[OutlineSection], paper: Paper) -> AssignmentDraft:
        with dspy_context(outline_settings):
            prediction = dspy.ChainOfThought(PaperAssignmentSignature)(
                question=question,
                sections_json=json.dumps([_section_payload(s) for s in sections], ensure_ascii=False),
                paper_json=json.dumps(_paper_payload(paper), ensure_ascii=False),
            )
        return parse_json_payload(prediction.assignment_json, AssignmentDraft)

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
