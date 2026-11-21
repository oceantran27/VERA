"""P4 WriterAgent steps (DEC-EVAL-21): the groups of sentence units from at least two papers that share one point come
from the P3 edges (`edge_plan.py`); code repairs the plan, adds a single-paper sentence for every paper left out, orders
the planned sentences under the outline sections and folds the writer's answer back into sections. The writer call and
the assembly of the markdown live in `pipeline.py` (`write_group_plan_draft`)."""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Optional

from app.config import Settings
from app.models import (
    GROUP_PLAN_KINDS,
    GROUP_PLAN_SINGLE,
    GroupPlanDraft,
    GroupPlanItem,
    Outline,
    Paper,
    SentenceUnit,
    WriterOutputSchema,
)
from app.services.query_frame_prompts import ASPECT_WRITER_HINT
from app.utils.sentence_tokenizer import extract_citation_labels

GROUP_WRITER_PROMPT_VERSION = "v9"  # v9: no sentence templates, no ban on contrastive connectives, four examples (support, alternative, split, single)
GENERAL_CONTEXT_HEADING = "General context"  # heading of a planned sentence whose papers belong to no outline section
GENERAL_CONTEXT_DEFINITION = "Papers that fit no thematic section."
MAX_PAPERS_PER_GROUP = 5  # DEC-EVAL-21: 90th percentile of papers per multi-cited sentence in the human text (dev targets)

GroupPlanner = Callable[[str, list[dict]], GroupPlanDraft]

GROUP_WRITER_PROMPT = """### 1. ROLE
You are a Senior Scientific Synthesizer & Meta-Analytic Survey Author specialized in systematic related work composition, comparative multi-document synthesis, and rigorous clause-level evidentiary citation grounding.

### 2. TASK
Write exactly one coherent, scholarly Related Work sentence for each item of the plan provided under INPUT. Each item specifies candidate papers with sentence units that must be synthesized and cited, and the section heading under which the sentence will appear.

### 3. CONTEXT
- Input structure under `### INPUT`:
  1. `Question`: The central research question governing the literature review.
  2. `Plan`: A JSON list of planned items. Each item represents either a multi-paper synthesis group (name like "G1") or a single-paper fallback (name like "S1"), containing:
     - `item`: Position of the item in the plan (1, 2, ...); it is NOT a unit number.
     - `name`: Identifier of the planned item (e.g., "G1", "S1").
     - `kind`: The relationship governing the item ("support", "conflict", "builds_on", "alternative", "other", or "single").
     - `point`: (For groups) A concise summary hint of the shared conceptual or methodological proposition across the papers.
     - `section`: The heading under which the sentence will appear; sentences of one section are read one after another in plan order.
     - `section_definition`: (optional) What the section covers.
     - `papers`: Candidate papers assigned to this item, oldest first when years are known. Each paper includes:
       - `label`: Citation identifier (e.g., "R1", "R2").
       - `title`: Paper title.
       - `year`: (optional) Publication year.
       - `units`: List of sentence units from the paper's abstract. Each unit is one original abstract sentence of the paper, verbatim, so it can be anaphoric or incomplete; what a paper asserts is only what its unit `text` says. Each unit has:
         - `id`: Global unit number assigned by code (e.g., 1, 2, ...); these are the numbers to list in `unit_ids`.
         - `role`: Always "OTHER" (no rhetorical role is assigned).
         - `text`: Proposition statement.

### 4. INSTRUCTIONS (Do's & Don'ts)
DO:
1. [One Sentence Per Item, Unless Split]: Return one sentence per item, under the item's `name`, in the exact order given, except when rule 9 tells you to split the item. Keep it readable: about 40 words, and up to about 60 words for a group of 4 or 5 papers; if it grows longer, shorten the clauses instead of adding sentences.
2. [Mandatory & Complete In-Group Citation]:
   - For an item whose `kind` is not "single" (a group, which has a `point`): The generated sentence MUST cite EVERY paper listed in that item's `papers` array, except the papers you list in `omitted` (see rule 8), and MUST NOT cite any paper outside that item.
   - For an item whose `kind` is "single" (one paper, no `point`): The generated sentence MUST cite ONLY that paper.
3. [Clause-Level Citation Placement & Anti-Masking]:
   - Place each citation label (`[Rn]`) IMMEDIATELY after the specific clause or proposition that paper's units support (e.g., "While approach A optimizes memory footprint [R1], approach B yields higher precision [R2].").
   - Grouping multiple citations together (e.g., "[R1, R2]") is permitted ONLY for a `support` item, and only when the sentence states nothing beyond what every cited paper's units assert in the same terms. In every other case, place each label right after its own clause.
4. [Relation Semantics]: Write the sentence so that it states the relation of `kind`, only as far as the units themselves say so; the wording and the sentence structure are yours. In every clause, name the method and the task or scope of the paper that the clause cites, as its own units state them; never carry a task, setting or learning paradigm of one paper over to another.
   - `support`: State the idea, finding or limitation that the units of every cited paper state in the same terms.
   - `conflict`: State the opposing claims on one axis, each label right after its own clause; say "challenges", "contradicts" or "reports the opposite" only as far as the units do.
   - `builds_on`: State that the later work builds upon or extends the earlier one, only as far as the units themselves say so.
   - `alternative`: State the approaches as parallel options, each in its own clause with its own label. A connective such as "while", "whereas" or "in contrast" may mark where one paper's method or scope ends and the next begins. Open with one shared problem or goal only when the units of EVERY cited paper state it; otherwise let each clause carry its own task.
   - `other`: State the authentic technical complementarity connecting the papers, with clause-level labels.
   - `single`: Summarize the core contribution of the one paper.
5. [Valid Unit IDs]: List in `unit_ids` the exact integer unit `id`s of all units directly used to construct the sentence.
6. [Section Fit]: Choose which supported propositions to emphasize so the sentence fits the item's `section` and its definition. The section is only the context of the paragraph in which the sentence will stand: never use its name or definition as the subject of the sentence or as the shared problem of the papers, and never add a fact that appears only in the section name or definition. Name a shared problem only if the units of every cited paper state it.
7. [Chronology]: Use words such as "later" or "subsequent" only when the `year` values show the order or a unit says that one paper builds on another.
8. [Omitting a Member]: If the units of a group member cannot support any clause of the sentence, do not cite that paper: list its label in the item's `omitted` list instead. Use this only when the units truly do not support the paper, never to avoid a hard clause; list only labels of this item, and keep at least one paper cited. Leave `omitted` empty or absent otherwise.
9. [Split When the Units State No Relation]: A group is a suggestion from planning. Before you write it as one sentence, check the unit `text` of its papers: does at least one pair of cited papers assert the relationship that `kind` names, in the units themselves (`support`: the same method idea, finding or limitation; `conflict`: opposing claims on the same axis; `builds_on`: one extends the other; `alternative`: the same named problem with a different approach each)? If not, do NOT join the papers. Return one separate sentence per paper in `sentences`, in the order of the `papers` list, each citing ONLY its own paper, as for a `single` item. If only some papers are related, write one joint sentence for those and one separate sentence for each of the others. A split is a correct answer, not a failure: never write a connective ("while", "whereas", "although", "both", "similarly", "also") between papers whose units do not state a relationship. Every paper that is not in `omitted` must still be cited exactly once across the sentences of the item.

DON'T:
1. [NO Citation Masking]: NEVER place citations at the end of a multi-clause sentence (e.g. "... does X, whereas ... does Y [R1, R2]") when the clauses describe different papers. Placing `[R1, R2]` together is permitted ONLY for a `support` statement that every cited paper's units assert in the same terms.
2. [NO Over-Attribution (Feature Universalization)]: NEVER ascribe a capability, mechanism, or finding from one paper's units to another paper in the group. Any shared property asserted for the group must strictly belong to the deductive intersection of all member papers' units.
3. [NO Connective-Only Pseudo-Synthesis]: NEVER join two independent papers solely by a grammatical connective ("and", "while", "whereas") without articulating a substantive conceptual or methodological relationship that the unit texts state. When the units do not state one, split the item (rule 9). Exceptions: for a `conflict` item, the opposing templates ("While [R1] ... [R1], [R2] ... [R2]") are allowed only when both units address the same axis and state opposing claims on it; for an `alternative` item, a shared problem named in the sentence must itself appear in the units of every cited paper, and "while", "whereas" or "in contrast" may mark where one paper's method or scope ends and the next begins.
4. [NO Unsubstantiated Hallucination (Evidence Primacy)]: State ONLY what the listed units assert. The item's `point` is strictly a thematic hint from planning; truth resides solely in the `text` of the `units`. If a detail in `point` is not asserted in the units, omit it completely. Never extrapolate or add external ungrounded facts.
5. [NO Citation Leakage]: NEVER cite a paper that is not explicitly listed in the current item's `papers` array, and never cite a paper you listed in `omitted`.
6. [NO Speculative Additions]: Do NOT invent research gaps, future directions, limitations, subjective evaluations, or benchmark numbers that are absent from the units.
7. [NO Invented Improvement Claims]: NEVER state that one paper resolves a limitation of, or improves on, another paper unless that paper's own units say so.

### 5. CHAIN OF THOUGHT (Internal Verification)
Execute the following 5-step verification process internally for each planned item before producing the output:
1. Scope & Member Audit: Inspect `name`, `kind`, `section` and `papers`. Confirm whether this is a multi-paper group or a single-paper item (`kind` is "single"), and note all required citation labels (`[Rn]`).
2. Evidence Mapping & Deductive Intersection: Read the `text` of the units for each paper. Reconcile the thematic hint `point` against the units, discarding any unasserted details. Identify the exact deductive intersection or comparative contrast supported by the units, decide whether any member must be listed in `omitted`, and decide whether the units state the relationship of `kind`; if they do not, plan a split (rule 9) instead of a joint sentence.
3. Sentence Drafting: Formulate a single concise, academically rigorous sentence that states the relation of `kind` as far as the units say so.
4. Anti-Masking & Unit Grounding Audit:
   - Check that all member papers except the omitted ones are cited (zero under-citation).
   - Check that no external or omitted papers are cited (zero leakage).
   - Ensure citations are placed immediately after their respective supporting clauses (anti-masking).
   - Verify that every integer ID in `unit_ids` corresponds to an actual unit used from the input papers, and that the sentence stays within the length guidance.
5. Format Verification: Ensure the result conforms strictly to the symmetric JSON list schema without markdown code fences or conversational commentary.
(Perform this verification silently; do NOT emit the reasoning steps or scratchpad in the output).

### 6. OUTPUT FORMAT
Output ONLY a valid JSON list without markdown code fences (` ``` `), commentary, or trailing text. Adhere strictly to this schema (`omitted` is optional). `sentences` holds one entry for a joint sentence, or one entry per paper (or per related subset) for a split item:
[
  {
    "name": "G1",
    "sentences": [
      {
        "text": "Sentence with inline [Rn] labels.",
        "unit_ids": [1, 3]
      }
    ],
    "omitted": []
  }
]

### 7. EXAMPLES
Example 1: Canonical Convergence (support with a proposition both units state, joint citation)
Input:
[
  {
    "item": 1,
    "name": "G1",
    "kind": "support",
    "point": "Both methods represent the weight updates of transformer attention layers as low-rank matrices.",
    "section": "Adaptation by weight updates",
    "section_definition": "Methods that adapt a pretrained model by training a small set of reparameterized weights.",
    "papers": [
      {
        "label": "R1",
        "title": "Low-Rank Adaptation for Large Language Models",
        "units": [{"id": 1, "role": "OTHER", "text": "We freeze the pre-trained weights and represent the weight updates of transformer attention layers as trainable low-rank matrices."}]
      },
      {
        "label": "R2",
        "title": "Factorized Parameter Updates for Efficient Tuning",
        "units": [{"id": 4, "role": "OTHER", "text": "We decompose the weight updates of transformer attention layers into products of low-rank matrices."}]
      }
    ]
  }
]
Output:
[
  {
    "name": "G1",
    "sentences": [
      {
        "text": "Both approaches represent the weight updates of transformer attention layers as low-rank matrices [R1, R2].",
        "unit_ids": [1, 4]
      }
    ]
  }
]

Example 2: Two Methods for One Task with Different Scopes (alternative, each clause names its own paper's method)
Input:
[
  {
    "item": 1,
    "name": "G1",
    "kind": "alternative",
    "point": "The papers take different approaches to the same problem.",
    "section": "Summarization methods",
    "section_definition": "Methods that condense a document into a short summary.",
    "papers": [
      {
        "label": "R3",
        "title": "Graph-Based Sentence Ranking",
        "units": [{"id": 7, "role": "OTHER", "text": "We build an extractive summarization system that selects the most informative source sentences with a graph-based ranking model."}]
      },
      {
        "label": "R4",
        "title": "Encoder-Decoder Summary Generation",
        "units": [{"id": 11, "role": "OTHER", "text": "We present an abstractive summarization model that generates new summary sentences with an encoder-decoder network."}]
      }
    ]
  }
]
Output:
[
  {
    "name": "G1",
    "sentences": [
      {
        "text": "While one system performs extractive summarization by selecting the most informative source sentences with a graph-based ranking model [R3], another performs abstractive summarization by generating new sentences with an encoder-decoder network [R4].",
        "unit_ids": [7, 11]
      }
    ]
  }
]
Note: Both units state the same task (summarization), so the item is one sentence; each clause names the method and scope of its own paper, and "while" marks the boundary between them without carrying one paper's property over to the other.

Example 3: Split When the Units State No Relation (conflict item whose units address different things)
Input:
[
  {
    "item": 1,
    "name": "G1",
    "kind": "conflict",
    "point": "One paper challenges or contradicts the other.",
    "section": "Retrieval and ranking",
    "section_definition": "Methods that retrieve and rank documents.",
    "papers": [
      {
        "label": "R15",
        "title": "Cross-Encoder Re-ranking at Scale",
        "year": 2021,
        "units": [{"id": 40, "role": "OTHER", "text": "Ranking models based on large language models greatly increase computational cost."}]
      },
      {
        "label": "R16",
        "title": "Contrastive Pre-training for Dense Retrieval",
        "year": 2022,
        "units": [{"id": 41, "role": "OTHER", "text": "Contrastive learning trains unsupervised dense retrievers that perform strongly in many retrieval settings."}]
      }
    ]
  }
]
Output:
[
  {
    "name": "G1",
    "sentences": [
      {
        "text": "Ranking with large language models is reported to raise computational cost considerably [R15].",
        "unit_ids": [40]
      },
      {
        "text": "Contrastive learning is used to train unsupervised dense retrievers that perform strongly across retrieval settings [R16].",
        "unit_ids": [41]
      }
    ]
  }
]
Note: The two units address different things (the cost of ranking, the quality of dense retrieval); neither states a claim that the other contradicts, so the item is split instead of joined with "while".

Example 4: Single-Paper Fallbacks with No Point Hint (two single items in one plan, answered in plan order)
Input:
[
  {
    "item": 1,
    "name": "S1",
    "kind": "single",
    "section": "General context",
    "section_definition": "Papers that fit no thematic section.",
    "papers": [
      {
        "label": "R10",
        "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "units": [{"id": 32, "role": "OTHER", "text": "We combine pre-trained parametric sequence-to-sequence models with non-parametric dense vector retrieval over Wikipedia."}]
      }
    ]
  },
  {
    "item": 2,
    "name": "S2",
    "kind": "single",
    "section": "General context",
    "section_definition": "Papers that fit no thematic section.",
    "papers": [
      {
        "label": "R11",
        "title": "Dense Passage Retrieval for Open-Domain Question Answering",
        "units": [{"id": 35, "role": "OTHER", "text": "We train a dual-encoder that embeds questions and passages into a shared dense vector space for open-domain question answering."}]
      }
    ]
  }
]
Output:
[
  {
    "name": "S1",
    "sentences": [
      {
        "text": "One approach combines pre-trained parametric sequence-to-sequence models with non-parametric dense vector retrieval over Wikipedia [R10].",
        "unit_ids": [32]
      }
    ]
  },
  {
    "name": "S2",
    "sentences": [
      {
        "text": "Another trains a dual-encoder that embeds questions and passages into a shared dense vector space for open-domain question answering [R11].",
        "unit_ids": [35]
      }
    ]
  }
]

### 8. STOP CONDITION
Stop generation immediately after outputting the closing square bracket `]` of the JSON list. Do NOT output any markdown ticks, conversational commentary, or notes outside the JSON list.

### INPUT
Question: <<QUESTION>>
Plan:
<<PLAN>>
"""


GROUP_WRITER_PROMPT_ASPECT_VERSION = "v9-aspect"  # v9 plus the aspect rule of DEC-ARCH-37; `GROUP_WRITER_PROMPT` itself is not edited
_STOP_CONDITION = "### 8. STOP CONDITION"
assert _STOP_CONDITION in GROUP_WRITER_PROMPT, "the aspect rule is inserted before this heading"
GROUP_WRITER_PROMPT_ASPECT = GROUP_WRITER_PROMPT.replace(_STOP_CONDITION, ASPECT_WRITER_HINT + _STOP_CONDITION, 1)

# --- Writer variants for the arms without edges (DEC-EVAL-35, DEC-EVAL-36) ---------------------------------------------------
# `v9` states the relation of every kind except "other", which has no relation and so no rule that fits it: the arms without
# edges (vera-noedges, vera-nograph) give every group the kind "other". Variant "other-a" gives "other" its own meaning
# (the writer finds a relation inline, with the semantics of the four edge kinds) and fixes the rules that assume an edge;
# "other-b" adds one worked example of a partly related "other" item. `GROUP_WRITER_PROMPT` is not edited (its text is part of
# the cache key of every saved arm); the variants are built from it by exact replacement, each anchor must occur once.
WRITER_VARIANTS = ("v9", "other-a", "other-b")
_OTHER_A_REPLACEMENTS = (
    (
        '"alternative", "other", or "single").',
        '"alternative", "other", or "single"). "other" means the papers were grouped by code and no relation between them is given.',
    ),
    (
        "ONLY for a `support` item, and only when the sentence states nothing beyond",
        "ONLY for a `support` item (or for the related subset of an `other` item that you write as for `support`), and only when the sentence states nothing beyond",
    ),
    (
        "   - `other`: State the authentic technical complementarity connecting the papers, with clause-level labels.",
        "   - `other`: No relation is given for this item. Read the units and write about the papers only as far as the units state a relation: the same idea, finding or limitation (write it as for `support`), opposing claims on one axis (as for `conflict`), one paper extending another (as for `builds_on`), or different approaches to one named problem (as for `alternative`). The fact that the papers were grouped is not a relation; never use it as a reason to join them.",
    ),
    (
        "Every paper that is not in `omitted` must still be cited exactly once across the sentences of the item.",
        "Every paper that is not in `omitted` must still be cited exactly once across the sentences of the item. For an item whose kind is \"other\", apply this check to every pair of papers: write one joint sentence for each set of papers whose units state one of the four relations, and one separate sentence for each paper that is related to none. Splitting every paper is correct when no pair is related.",
    ),
)
OTHER_EXAMPLE = '''Example 5: A Group With No Given Relation (kind "other": one related pair, one unrelated paper)
Input:
[
  {
    "item": 1,
    "name": "G1",
    "kind": "other",
    "point": "The papers were grouped by the similarity of their abstracts; no relation between them is given.",
    "section": "Text classification",
    "section_definition": "Methods that assign labels to documents.",
    "papers": [
      {
        "label": "R5",
        "title": "Pre-trained Encoders for Document Classification",
        "units": [{"id": 20, "role": "OTHER", "text": "We fine-tune a pre-trained transformer encoder for document classification."}]
      },
      {
        "label": "R6",
        "title": "Fine-tuning Language Models for Topic Labelling",
        "units": [{"id": 23, "role": "OTHER", "text": "We fine-tune a pre-trained transformer encoder to label documents by topic."}]
      },
      {
        "label": "R7",
        "title": "A Corpus of Annotated Legal Documents",
        "units": [{"id": 27, "role": "OTHER", "text": "We release a corpus of legal documents annotated by domain experts."}]
      }
    ]
  }
]
Output:
[
  {
    "name": "G1",
    "sentences": [
      {
        "text": "Both approaches fine-tune a pre-trained transformer encoder to assign labels to documents [R5, R6].",
        "unit_ids": [20, 23]
      },
      {
        "text": "A corpus of legal documents annotated by domain experts is released [R7].",
        "unit_ids": [27]
      }
    ]
  }
]
Note: R5 and R6 state the same method on the same kind of task, so they share one joint sentence; R7 states no relation to them, so it has its own sentence. Being in the same group is not a relation.

'''


def writer_prompt(variant: str = "v9", aspect: bool = False) -> tuple[str, str]:
    """The writer prompt text (with the `<<QUESTION>>` and `<<PLAN>>` slots) and its version for a variant and for the arms with
    the aspect hint (`aspect`)."""
    if variant not in WRITER_VARIANTS:
        raise ValueError(f"unknown writer variant '{variant}'; expected one of {WRITER_VARIANTS}")
    text = GROUP_WRITER_PROMPT
    if variant != "v9":
        for old, new in _OTHER_A_REPLACEMENTS:
            assert text.count(old) == 1, f"writer variant anchor not found once: {old[:50]}"
            text = text.replace(old, new, 1)
    if variant == "other-b":
        text = text.replace(_STOP_CONDITION, OTHER_EXAMPLE + _STOP_CONDITION, 1)
    version = GROUP_WRITER_PROMPT_VERSION if variant == "v9" else f"{GROUP_WRITER_PROMPT_VERSION}-{variant}"
    if aspect:
        text = text.replace(_STOP_CONDITION, ASPECT_WRITER_HINT + _STOP_CONDITION, 1)
        version += "-aspect"
    return text, version


def build_unit_cards(
    papers: list[Paper],
    units: list[SentenceUnit],
    outline: Optional[Outline] = None,
) -> tuple[list[dict], dict[str, str], dict[int, str]]:
    """Per-paper cards the planner and the writer both read. Unit numbers 1..M are global; they map back to the unit
    id (`int_map`, ids repeat across papers) and to the paper (`paper_of_number`). A paper without units has no card."""

    by_paper: dict[str, list[SentenceUnit]] = {}
    for unit in units:
        by_paper.setdefault(unit.paper_id, []).append(unit)
    first_section: dict[str, str] = {}
    for section in outline.sections if outline else []:
        for paper_id in section.paper_ids:
            first_section.setdefault(paper_id, section.name)
    label_of = {paper.id: f"R{index}" for index, paper in enumerate(papers, start=1)}
    cards: list[dict] = []
    int_map: dict[str, str] = {}
    paper_of_number: dict[int, str] = {}
    number = 0
    for paper in papers:
        entries = []
        for unit in by_paper.get(paper.id, []):
            number += 1
            int_map[str(number)] = unit.unit_id
            paper_of_number[number] = paper.id
            entries.append({"id": number, "role": "OTHER", "text": unit.text})
        if not entries:
            continue
        card: dict = {"label": label_of[paper.id], "title": paper.title}
        if paper.year is not None:
            card["year"] = paper.year
        if outline:
            card["section"] = first_section.get(paper.id, GENERAL_CONTEXT_HEADING)
        card["units"] = entries
        cards.append(card)
    return cards, int_map, paper_of_number


def _group_plan_settings(settings: Settings) -> Settings:
    return settings.model_copy(update={"llm_model": settings.group_plan_model or settings.llm_model, "llm_temperature": 0.0})


def repair_group_plan(
    draft: GroupPlanDraft,
    paper_of_number: dict[int, str],
    paper_rank: dict[str, int],
    groups_per_paper: int,
) -> tuple[list[GroupPlanItem], list[str]]:
    """Make the planner's answer valid by code. Unknown unit numbers are dropped; a unit already used by an earlier
    group stays there; a paper keeps its units in at most
    `groups_per_paper` groups (the earlier ones); a group without
    a point or with fewer than 2 papers is dissolved; an unknown kind becomes "other"; a group above
    MAX_PAPERS_PER_GROUP papers is kept with a warning. Papers inside an item follow `paper_rank`."""

    warnings: list[str] = []
    used_units: set[int] = set()
    groups_of_paper: Counter = Counter()
    items: list[GroupPlanItem] = []
    for position, raw in enumerate(draft.groups, start=1):
        kept: list[int] = []
        for number in raw.unit_ids:
            if number not in paper_of_number:
                warnings.append(f"Group plan: unknown unit number {number} dropped.")
            elif number in used_units:
                warnings.append(f"Group plan: unit {number} was in two groups; kept the first.")
            elif number not in kept:
                kept.append(number)
        paper_ids = list(dict.fromkeys(paper_of_number[number] for number in kept))
        full = {paper_id for paper_id in paper_ids if groups_of_paper[paper_id] >= groups_per_paper}
        if full:
            warnings.append(f"Group plan: group {position} dropped the units of {len(full)} paper(s) already in {groups_per_paper} groups.")
            kept = [number for number in kept if paper_of_number[number] not in full]
            paper_ids = [paper_id for paper_id in paper_ids if paper_id not in full]
        point = " ".join(raw.point.split())
        if not point or len(paper_ids) < 2:
            warnings.append(f"Group plan: group {position} has no point or fewer than 2 papers; dissolved.")
            continue
        if len(paper_ids) > MAX_PAPERS_PER_GROUP:
            warnings.append(f"Group plan: group {position} has {len(paper_ids)} papers, above {MAX_PAPERS_PER_GROUP}.")
        kind = raw.kind.strip().lower().replace(" ", "_")
        used_units.update(kept)
        groups_of_paper.update(paper_ids)
        items.append(
            GroupPlanItem(
                item_id=f"G{len(items) + 1}",
                kind=kind if kind in GROUP_PLAN_KINDS else "other",
                point=point,
                paper_ids=sorted(paper_ids, key=lambda paper_id: paper_rank[paper_id]),
                unit_numbers=kept,
            )
        )
    return items, warnings


def add_single_items(
    items: list[GroupPlanItem], paper_of_number: dict[int, str], paper_rank: dict[str, int]
) -> list[GroupPlanItem]:
    """One single-paper sentence for every paper with units that no group covers, with all of its units."""

    covered = {paper_id for item in items for paper_id in item.paper_ids}
    singles: list[GroupPlanItem] = []
    for paper_id in sorted(paper_rank, key=paper_rank.__getitem__):
        paper_units = [number for number, owner in paper_of_number.items() if owner == paper_id]
        if paper_id not in covered and paper_units:
            singles.append(
                GroupPlanItem(
                    item_id=f"S{len(singles) + 1}", kind=GROUP_PLAN_SINGLE, paper_ids=[paper_id], unit_numbers=paper_units
                )
            )
    return items + singles


def plan_group_items(
    question: str,
    papers: list[Paper],
    units: list[SentenceUnit],
    settings: Settings,
    groups_per_paper: int,
    paper_rank: dict[str, int],
    planner: Optional[GroupPlanner] = None,
    outline: Optional[Outline] = None,
) -> tuple[list[GroupPlanItem], list[dict], dict[str, str], dict[int, str], list[str]]:
    """The planned sentences: the groups of the planner (the edge planner when none is given; it caches and retries its
    own calls), repaired by code, plus a single-paper sentence for each paper no group covers. Returns (items, cards,
    unit number map, paper of each unit number, warnings). An answer that is a valid empty list is accepted (every paper
    then gets a single-paper sentence, with a warning); raises when the answer proposes groups but none survives the
    repair."""

    cards, int_map, paper_of_number = build_unit_cards(papers, units, outline)
    if len(cards) < 2:
        raise ValueError("the group plan needs at least 2 papers with sentence units")
    if planner is None:
        if outline is not None:
            from app.services.edge_plan import edge_planner
            planner = edge_planner(papers, outline, settings, cache_path=settings.edge_plan_cache_path)
        else:
            planner = lambda _question, _cards: GroupPlanDraft(groups=[])
    draft = planner(question, cards)
    items, repair_warnings = repair_group_plan(draft, paper_of_number, paper_rank, groups_per_paper)
    if not items and draft.groups:
        raise ValueError("the group plan has no group of at least 2 papers")
    warnings: list[str] = []
    if not items:
        warnings.append("Group plan: the planner proposed no group; every paper gets a single-paper sentence.")
    warnings.extend(repair_warnings)
    return add_single_items(items, paper_of_number, paper_rank), cards, int_map, paper_of_number, warnings


def assign_sections(
    items: list[GroupPlanItem], outline: Optional[Outline], paper_rank: dict[str, int]
) -> list[tuple[str, GroupPlanItem]]:
    """Heading of each planned sentence: the outline section that holds most of its papers (a paper counts for every
    section it belongs to; ties go to the earlier section; papers in no section count for "General context", which
    comes last). Items follow the section order, then the reading order of their first paper."""

    sections = outline.sections if outline else []
    section_index = {section.name: index for index, section in enumerate(sections)}
    section_index[GENERAL_CONTEXT_HEADING] = len(sections)
    homes: dict[str, list[str]] = {}
    for section in sections:
        for paper_id in section.paper_ids:
            homes.setdefault(paper_id, []).append(section.name)

    def heading(item: GroupPlanItem) -> str:
        counts = Counter(name for paper_id in item.paper_ids for name in homes.get(paper_id, [GENERAL_CONTEXT_HEADING]))
        return min(counts, key=lambda name: (-counts[name], section_index.get(name, len(section_index))))

    placed = [(heading(item), item) for item in items]
    placed.sort(
        key=lambda pair: (section_index.get(pair[0], len(section_index)), min(paper_rank[p] for p in pair[1].paper_ids))
    )
    return placed


def group_writer_plan(
    ordered: list[tuple[str, GroupPlanItem]],
    papers: list[Paper],
    cards: list[dict],
    paper_of_number: dict[int, str],
    outline: Optional[Outline] = None,
    item_aspects: Optional[dict[str, list[str]]] = None,
) -> list[dict]:
    """The plan the writer receives: one entry per planned sentence with the heading it will appear under (and that
    section's definition when the outline is given), each paper with its year and only the units chosen for it."""

    label_of = {paper.id: f"R{index}" for index, paper in enumerate(papers, start=1)}
    paper_of = {paper.id: paper for paper in papers}
    entry_of = {entry["id"]: entry for card in cards for entry in card["units"]}
    definition_of = {section.name: section.definition for section in outline.sections} if outline else {}
    definition_of[GENERAL_CONTEXT_HEADING] = GENERAL_CONTEXT_DEFINITION
    plan: list[dict] = []
    for number, (heading, item) in enumerate(ordered, start=1):
        entry: dict = {"item": number, "name": item.item_id, "kind": item.kind}
        if item.point:
            entry["point"] = item.point
        entry["section"] = heading
        if item_aspects and item_aspects.get(item.item_id):
            entry["aspects"] = item_aspects[item.item_id]  # DEC-ARCH-37: aspects every paper of the item states (code, from the matrix)
        if heading in definition_of:
            entry["section_definition"] = definition_of[heading]
        entry["papers"] = []
        for paper_id in item.paper_ids:
            paper_entry: dict = {"label": label_of[paper_id], "title": paper_of[paper_id].title}
            if paper_of[paper_id].year is not None:
                paper_entry["year"] = paper_of[paper_id].year
            paper_entry["units"] = [entry_of[n] for n in item.unit_numbers if paper_of_number[n] == paper_id]
            entry["papers"].append(paper_entry)
        plan.append(entry)
    return plan


def fold_group_output(
    output: WriterOutputSchema, ordered: list[tuple[str, GroupPlanItem]], papers: list[Paper]
) -> tuple[WriterOutputSchema, list[dict], list[str]]:
    """Fold the writer's sentences into the outline sections. Keeps every sentence of an item (more than one only when
    the writer split an item whose units state no relation, prompt rule 9), tags each with the item's relation kind and
    flags a sentence set that cites a paper outside its item or leaves one of its papers uncited. A member the writer declares `omitted` (its units could not support the sentence) is flagged
    separately and is no longer expected to be cited, so citing it counts as leakage; omitting every member, or a label
    outside the item, is ignored with a flag. Returns the folded output, the section plan for the assembler and the
    flags."""

    label_of = {paper.id: f"R{index}" for index, paper in enumerate(papers, start=1)}
    answered: dict[str, list] = {}
    omitted_of: dict[str, list[str]] = {}
    for section in output.sections:
        answered.setdefault(section.name, section.sentences)
        omitted_of.setdefault(section.name, section.omitted)
    flags: list[str] = []
    sections: dict[str, list[dict]] = {}
    for heading, item in ordered:
        sentences = [sentence for sentence in answered.get(item.item_id, []) if sentence.text.strip()]
        if not sentences:
            flags.append(f"Writer returned no sentence for planned sentence '{item.item_id}'.")
            continue
        if len(sentences) > 1:
            flags.append(f"Group split by the writer: {len(sentences)} sentences for '{item.item_id}'.")
        cited = {label for sentence in sentences for label in extract_citation_labels(sentence.text)}
        expected = {label_of[paper_id] for paper_id in item.paper_ids}
        declared = set(omitted_of.get(item.item_id, []))
        if declared - expected:
            flags.append(f"Group omitted label outside the group ignored: {sorted(declared - expected)} in '{item.item_id}'.")
        omitted = declared & expected
        if omitted and omitted == expected:
            flags.append(f"Group omitted every member of '{item.item_id}'; ignored.")
            omitted = set()
        if omitted:
            flags.append(f"Group member omitted by the writer: {sorted(omitted)} in '{item.item_id}'.")
            expected -= omitted
        if cited - expected:
            flags.append(f"Group leakage: {sorted(cited - expected)} cited in '{item.item_id}' but not in that group.")
        if expected - cited:
            flags.append(f"Group member not cited: {sorted(expected - cited)} missing in '{item.item_id}'.")
        for sentence in sentences:
            sections.setdefault(heading, []).append(
                {"text": sentence.text, "unit_ids": sentence.unit_ids, "relation": item.kind}
            )
    folded = WriterOutputSchema.model_validate(
        {"sections": [{"name": name, "sentences": sentences} for name, sentences in sections.items()]}
    )
    section_plan = [{"name": name} for name in sections]
    return folded, section_plan, flags

