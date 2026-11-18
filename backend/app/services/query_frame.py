"""Query frame `Q`, aspect matrix `A` and the presentation layer (DEC-ARCH-37, design.md §7).

Functions only. The model steps (prompts and calls) are not here yet: this module holds what code does with a model
answer (checks, the matrix) and the part that needs no model (the presentation layer built from a saved report).
Nothing here trusts model text as evidence: an aspect points to unit numbers, and every sentence of the presentation
layer is an original abstract sentence.
"""
from __future__ import annotations

from app.models import (
    Aspect,
    AspectEvidence,
    AspectMatrixDraft,
    OutlineSection,
    Presentation,
    PresentationEvidence,
    PresentationItem,
    QueryFrame,
    QueryFrameDraft,
    ResearchReport,
    SentenceUnit,
    UnitRef,
)

K_MAX_ASPECTS = 4  # heuristic cap on aspects (DEC-ARCH-37), to be revisited from the aspects of the 50 targets (OQ-34)


# --- Q: aspects of the query ---


def frame_faults(draft: QueryFrameDraft, query: str) -> list[str]:
    """Faults of a raw `Q` answer. The count above the cap is not a fault here: see `over_cap`."""
    faults: list[str] = []
    if not draft.aspects:
        faults.append("no aspect")
    labels = [" ".join(a.label.split()).lower() for a in draft.aspects]
    if any(not label for label in labels):
        faults.append("an aspect has an empty label")
    if len(set(labels)) != len(labels):
        faults.append("aspect labels are not distinct")
    for aspect in draft.aspects:
        if aspect.span and aspect.span not in query:
            faults.append(f"span of '{aspect.label}' is not in the query")
    return faults


def over_cap(draft: QueryFrameDraft) -> bool:
    """True when the answer has more aspects than the cap: the caller asks the model once to merge, never cuts."""
    return len(draft.aspects) > K_MAX_ASPECTS


def build_frame(draft: QueryFrameDraft, query: str, prompt_version: str = "", model: str = "") -> QueryFrame:
    """The frame of a checked answer. An answer still above the cap keeps every aspect and carries a warning."""
    faults = frame_faults(draft, query)
    if faults:
        raise ValueError("; ".join(faults))
    aspects = [
        Aspect(
            label=" ".join(a.label.split()),
            display=" ".join((a.display or a.label).split()),
            span=a.span or None,
            inferred=not a.span,
        )
        for a in draft.aspects
    ]
    warnings = [f"{len(aspects)} aspects exceed the cap of {K_MAX_ASPECTS}"] if len(aspects) > K_MAX_ASPECTS else []
    return QueryFrame(aspects=aspects, warnings=warnings, prompt_version=prompt_version, model=model)


# --- A: aspect–evidence matrix ---


def matrix_faults(draft: AspectMatrixDraft, frame: QueryFrame, unit_count: int) -> list[str]:
    """Faults of a raw `A` answer: aspects that are not the frame's (each once), unit numbers outside 1..M, repeats."""
    faults: list[str] = []
    wanted = [a.label for a in frame.aspects]
    seen = [row.aspect for row in draft.matrix]
    for label in wanted:
        if seen.count(label) != 1:
            faults.append(f"aspect '{label}' appears {seen.count(label)} times")
    for label in seen:
        if label not in wanted:
            faults.append(f"unknown aspect '{label}'")
    for row in draft.matrix:
        for number in row.units:
            if not 1 <= number <= unit_count:
                faults.append(f"unit number {number} of '{row.aspect}' does not exist")
        if len(set(row.units)) != len(row.units):
            faults.append(f"unit numbers of '{row.aspect}' repeat")
    return faults


def build_matrix(draft: AspectMatrixDraft, frame: QueryFrame, units: list[SentenceUnit]) -> list[AspectEvidence]:
    """Rows in the frame's order; the number n of the answer is `units[n - 1]` (the numbering the prompt shows)."""
    faults = matrix_faults(draft, frame, len(units))
    if faults:
        raise ValueError("; ".join(faults))
    by_label = {row.aspect: row.units for row in draft.matrix}
    rows = []
    for aspect in frame.aspects:
        refs = [UnitRef(paper_id=units[n - 1].paper_id, unit_id=units[n - 1].unit_id) for n in by_label[aspect.label]]
        rows.append(AspectEvidence(aspect=aspect.label, found=bool(refs), units=refs))
    return rows


def aspects_of_section(matrix: list[AspectEvidence], section: OutlineSection) -> list[str]:
    """Aspects with a unit in a paper of the section, computed by code from the matrix."""
    papers = set(section.paper_ids)
    return [row.aspect for row in matrix if any(ref.paper_id in papers for ref in row.units)]


def aspects_of_item(matrix: list[AspectEvidence], paper_ids: list[str]) -> list[str]:
    """Aspects stated by every paper of a planned item (a single-paper item: by its paper), computed by code."""
    papers = set(paper_ids)
    if not papers:
        return []
    return [row.aspect for row in matrix if papers <= {ref.paper_id for ref in row.units}]


# --- Presentation layer built from a saved report (no model call) ---


def _label_of(report: ResearchReport) -> dict[str, str]:
    return {ref.paper_id: ref.label for ref in report.references}


def _unit_of(report: ResearchReport) -> dict[tuple[str, str], SentenceUnit]:
    return {(u.paper_id, u.unit_id): u for u in report.units}


def _evidence(report: ResearchReport, refs: list[tuple[str, str]]) -> list[PresentationEvidence]:
    labels, units = _label_of(report), _unit_of(report)
    seen: set[tuple[str, str]] = set()
    out: list[PresentationEvidence] = []
    for key in refs:
        if key in seen or key not in units or key[0] not in labels:
            continue
        seen.add(key)
        out.append(PresentationEvidence(label=labels[key[0]], paper_id=key[0], unit_id=key[1], text=units[key].text))
    return out


def _components(pairs: list[tuple[str, str]]) -> list[list[str]]:
    """Connected papers of edge pairs, in order of first appearance."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        parent[find(a)] = find(b)
    groups: dict[str, list[str]] = {}
    for paper in list(parent):
        groups.setdefault(find(paper), []).append(paper)
    return list(groups.values())


def build_presentation(report: ResearchReport) -> Presentation:
    """The presentation layer of one report: every sentence is an original abstract sentence, every lead a template."""
    labels = _label_of(report)
    presentation = Presentation()

    if report.query_frame:
        for aspect in report.query_frame.aspects:
            note = " (inferred)" if aspect.inferred else ""
            presentation.understood.append(PresentationItem(lead=f"{aspect.display}{note}"))
    for row in report.aspect_matrix:
        refs = _evidence(report, [(r.paper_id, r.unit_id) for r in row.units])
        lead = row.aspect if row.found else f"{row.aspect}: not stated in the abstracts of the given papers (unverified)"
        presentation.coverage.append(PresentationItem(lead=lead, evidence=refs))

    for section in (report.outline.sections if report.outline else []):
        edges = [e for e in report.edges if e.section == section.name]
        order = {pid: i for i, pid in enumerate(section.paper_ids)}

        alt = [e for e in edges if e.relation == "alternative"]
        branches: list[list[PresentationEvidence]] = []
        for component in _components([(e.a_paper_id, e.b_paper_id) for e in alt]):
            members = set(component)
            refs = [(e.a_paper_id, e.a_unit_id) for e in alt if e.a_paper_id in members]
            refs += [(e.b_paper_id, e.b_unit_id) for e in alt if e.b_paper_id in members]
            refs.sort(key=lambda r: (order.get(r[0], len(order)), r[1]))
            evidence = _evidence(report, refs)
            if evidence:
                branches.append(evidence)
        if branches:  # one entry per section; separate connected groups are its branches
            presentation.approaches.append(PresentationItem(lead=f"Different approaches in '{section.name}'", section=section.name, branches=branches))

        for relation, target, lead in (("support", presentation.common, "Shared by {a} and {b}"), ("conflict", presentation.tradeoffs, "Opposed in {a} and {b}")):
            for e in (x for x in edges if x.relation == relation):
                if e.a_paper_id not in labels or e.b_paper_id not in labels:
                    continue
                target.append(
                    PresentationItem(
                        lead=lead.format(a=f"[{labels[e.a_paper_id]}]", b=f"[{labels[e.b_paper_id]}]"),
                        section=section.name,
                        evidence=_evidence(report, [(e.a_paper_id, e.a_unit_id), (e.b_paper_id, e.b_unit_id)]),
                    )
                )

        members = [f"[{labels[p]}]" for p in section.paper_ids if p in labels]
        presentation.section_questions.append(
            PresentationItem(lead=f"{section.name}: {section.definition} ({', '.join(members)})", section=section.name)
        )
    return presentation


def presentation_faults(report: ResearchReport, presentation: Presentation) -> list[str]:
    """Faults of a presentation layer: a sentence that is not the original unit text, a wrong label, or an edge of a
    shown relation whose units the report does not hold."""
    faults: list[str] = []
    labels, units = _label_of(report), _unit_of(report)
    items = [
        item
        for part in (presentation.understood, presentation.coverage, presentation.approaches, presentation.common, presentation.tradeoffs, presentation.section_questions)
        for item in part
    ]
    for item in items:
        for ev in [*item.evidence, *(ev for branch in item.branches for ev in branch)]:
            unit = units.get((ev.paper_id, ev.unit_id))
            if unit is None:
                faults.append(f"unit {ev.paper_id}/{ev.unit_id} does not exist")
            elif unit.text != ev.text:
                faults.append(f"text of {ev.paper_id}/{ev.unit_id} is not the original sentence")
            if labels.get(ev.paper_id) != ev.label:
                faults.append(f"label {ev.label} does not belong to {ev.paper_id}")
    for e in report.edges:
        if e.relation in ("alternative", "support", "conflict") and ((e.a_paper_id, e.a_unit_id) not in units or (e.b_paper_id, e.b_unit_id) not in units):
            faults.append(f"edge {e.a_paper_id}-{e.b_paper_id} holds a unit the report does not have")
    return faults
