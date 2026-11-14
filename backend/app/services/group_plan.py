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
from app.utils.sentence_tokenizer import extract_citation_labels

GROUP_WRITER_PROMPT_VERSION = "v7"  # v7 (DEC-ARCH-36): the kinds are the P3 relations, one sentence pattern each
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
4. [Syntactic Framing Templates by Relation Kind]:
   Formulate sentences adhering to established academic synthesis conventions (CoRWA Multi_summ / Single_summ):
   - `support`: Use unified convergent phrasing articulating the idea, finding or limitation that the units of both papers state:
     * Template: "To address [Problem/Objective], both [R1] and [R2] formulate [Mechanism] via [Technique] [R1, R2]."
     * Or: "Approaches in [R1, R2] converge on parameterizing [Mechanism] through [Technique] to achieve [Goal] [R1, R2]."
   - `conflict`: Use clauses of opposing claims on one axis, each label right after its own clause; say "challenges", "contradicts" or "reports the opposite" only as far as the units do:
     * Template: "While [R1] reports [Claim] [R1], [R2] finds [Opposing Claim] [R2]."
     * Or: "[R2] challenges [Claim of R1] [R1] by showing [Limitation or Opposing Finding] [R2]."
   - `builds_on`: Use evolutionary phrasing indicating that the later work builds upon or extends an earlier foundation, only as far as the units themselves say so:
     * Template: "Building upon [Foundational Mechanism] [R1], [R2] adds [Enhancement] [R2]."
     * Or: "Extending [Concept] [R1], [R2] incorporates [Addition] [R2]."
   - `alternative`: State the shared problem or goal once, then list the approaches, each in its own clause with its own label, joined as parallel options and never as opposites:
     * Template: "[Problem] is approached by [Mechanism 1] [R1], by [Mechanism 2] [R2], and by [Mechanism 3] [R3]."
     * Or: "To address [Problem], [R1] [does X] [R1], and [R2] [does Y] [R2]."
   - `other`: Articulate the authentic technical complementarity connecting the papers with clause-level labels.
   - `single`: Formulate an authoritative single-work summary capturing the core contribution:
     * Template: "[R1] introduces [Method], coupling [Component A] with [Component B] to perform [Task] [R1]."
5. [Valid Unit IDs]: List in `unit_ids` the exact integer unit `id`s of all units directly used to construct the sentence.
6. [Section Fit]: Choose which supported propositions to emphasize so the sentence fits the item's `section` and its definition. Do not restate the heading, and do not add facts that appear only in the section definition.
7. [Chronology]: Use words such as "later" or "subsequent" only when the `year` values show the order or a unit says that one paper builds on another.
8. [Omitting a Member]: If the units of a group member cannot support any clause of the sentence, do not cite that paper: list its label in the item's `omitted` list instead. Use this only when the units truly do not support the paper, never to avoid a hard clause; list only labels of this item, and keep at least one paper cited. Leave `omitted` empty or absent otherwise.
9. [Split When the Units State No Relation]: A group is a suggestion from planning. Before you write it as one sentence, check the unit `text` of its papers: does at least one pair of cited papers assert the relationship that `kind` names, in the units themselves (`support`: the same method idea, finding or limitation; `conflict`: opposing claims on the same axis; `builds_on`: one extends the other; `alternative`: the same named problem with a different approach each)? If not, do NOT join the papers. Return one separate sentence per paper in `sentences`, in the order of the `papers` list, each citing ONLY its own paper, as for a `single` item. If only some papers are related, write one joint sentence for those and one separate sentence for each of the others. A split is a correct answer, not a failure: never write a connective ("while", "whereas", "although", "both", "similarly", "also") between papers whose units do not state a relationship. Every paper that is not in `omitted` must still be cited exactly once across the sentences of the item.

DON'T:
1. [NO Citation Masking]: NEVER place citations at the end of a multi-clause sentence (e.g. "... does X, whereas ... does Y [R1, R2]") when the clauses describe different papers. Placing `[R1, R2]` together is permitted ONLY for a `support` statement that every cited paper's units assert in the same terms.
2. [NO Over-Attribution (Feature Universalization)]: NEVER ascribe a capability, mechanism, or finding from one paper's units to another paper in the group. Any shared property asserted for the group must strictly belong to the deductive intersection of all member papers' units.
3. [NO Connective-Only Pseudo-Synthesis]: NEVER join two independent papers solely by a grammatical connective ("and", "while", "whereas") without articulating a substantive conceptual or methodological relationship that the unit texts state. When the units do not state one, split the item (rule 9). Exceptions: for a `conflict` item, the opposing templates ("While [R1] ... [R1], [R2] ... [R2]") are allowed only when both units address the same axis and state opposing claims on it; for an `alternative` item, the shared problem named in the sentence must itself appear in the units of every cited paper, and the approaches are listed without a connective of opposition ("whereas", "in contrast").
4. [NO Unsubstantiated Hallucination (Evidence Primacy)]: State ONLY what the listed units assert. The item's `point` is strictly a thematic hint from planning; truth resides solely in the `text` of the `units`. If a detail in `point` is not asserted in the units, omit it completely. Never extrapolate or add external ungrounded facts.
5. [NO Citation Leakage]: NEVER cite a paper that is not explicitly listed in the current item's `papers` array, and never cite a paper you listed in `omitted`.
6. [NO Speculative Additions]: Do NOT invent research gaps, future directions, limitations, subjective evaluations, or benchmark numbers that are absent from the units.
7. [NO Invented Improvement Claims]: NEVER state that one paper resolves a limitation of, or improves on, another paper unless that paper's own units say so.

### 5. CHAIN OF THOUGHT (Internal Verification)
Execute the following 5-step verification process internally for each planned item before producing the output:
1. Scope & Member Audit: Inspect `name`, `kind`, `section` and `papers`. Confirm whether this is a multi-paper group or a single-paper item (`kind` is "single"), and note all required citation labels (`[Rn]`).
2. Evidence Mapping & Deductive Intersection: Read the `text` of the units for each paper. Reconcile the thematic hint `point` against the units, discarding any unasserted details. Identify the exact deductive intersection or comparative contrast supported by the units, decide whether any member must be listed in `omitted`, and decide whether the units state the relationship of `kind`; if they do not, plan a split (rule 9) instead of a joint sentence.
3. Sentence Drafting with Syntactic Framing: Select the appropriate syntactic template for `kind`. Formulate a single concise, academically rigorous sentence embodying the specified relation.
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

Example 2: Two Approaches to One Problem (alternative with separate clause-level citations)
Input:
[
  {
    "item": 1,
    "name": "G1",
    "kind": "alternative",
    "point": "Two methods lower attention complexity by different mechanisms: a fixed-size local context block and a continuous recurrent state-space ODE.",
    "section": "Attention complexity",
    "section_definition": "Mechanisms that reduce the cost of self-attention on long inputs.",
    "papers": [
      {
        "label": "R3",
        "title": "Block-Sparse Local Attention",
        "units": [{"id": 7, "role": "OTHER", "text": "We restrict self-attention computation to fixed-size local context blocks to achieve sub-quadratic memory complexity."}]
      },
      {
        "label": "R4",
        "title": "Linear Recurrent State-Space Models",
        "units": [{"id": 11, "role": "OTHER", "text": "Rather than modifying self-attention, we replace attention matrices entirely with continuous recurrent state-space ODEs to achieve linear scaling."}]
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
        "text": "To lower attention complexity, one approach restricts self-attention to fixed-size local context blocks [R3], and another replaces attention matrices entirely with continuous recurrent state-space ODEs [R4].",
        "unit_ids": [7, 11]
      }
    ]
  }
]

Example 3: Evidence Primacy over a Flawed Hint (alternative whose `point` over-claims)
Input:
[
  {
    "item": 1,
    "name": "G1",
    "kind": "alternative",
    "point": "Both methods shrink translation models without needing additional training data.",
    "section": "Model compression",
    "section_definition": "Ways to obtain smaller translation models.",
    "papers": [
      {
        "label": "R5",
        "title": "Structured Pruning for Compact Translation Models",
        "units": [{"id": 14, "role": "OTHER", "text": "We prune redundant attention heads offline to obtain a smaller translation model, needing no extra trainable parameters or additional training data."}]
      },
      {
        "label": "R6",
        "title": "Distilling Translation Models with Synthetic Data",
        "units": [{"id": 18, "role": "OTHER", "text": "We distill a large translation model into a smaller one using synthetic parallel sentences generated by the large model."}]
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
        "text": "To obtain smaller translation models, one approach prunes redundant attention heads offline without extra trainable parameters or additional training data [R5], and another distills a large model using synthetic parallel sentences generated by that model [R6].",
        "unit_ids": [14, 18]
      }
    ]
  }
]
Note: The hint claims neither method needs additional training data, but R6's unit says it uses synthetic parallel sentences. The sentence keeps the "no additional training data" property with R5 only and does not universalize it.

Example 4: Sequential Extension Across Three Papers (builds_on, relation stated in the units themselves)
Input:
[
  {
    "item": 1,
    "name": "G1",
    "kind": "builds_on",
    "point": "Windowed attention is extended with global tokens, which are in turn extended with a learned choice of the global tokens.",
    "section": "Windowed attention",
    "section_definition": "Attention restricted to windows of the input sequence and its refinements.",
    "papers": [
      {
        "label": "R7",
        "title": "Windowed Attention for Long Inputs",
        "year": 2020,
        "units": [{"id": 21, "role": "OTHER", "text": "We compute self-attention only within fixed-size windows of the input sequence to reduce memory use."}]
      },
      {
        "label": "R8",
        "title": "Global Tokens for Windowed Attention",
        "year": 2021,
        "units": [{"id": 25, "role": "OTHER", "text": "We build upon windowed attention by adding a few global tokens that attend to the entire sequence."}]
      },
      {
        "label": "R9",
        "title": "Learned Global Token Selection",
        "year": 2022,
        "units": [{"id": 29, "role": "OTHER", "text": "We extend global-token attention by learning which input tokens to promote to global tokens."}]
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
        "text": "Building upon self-attention computed only within fixed-size windows [R7], one method adds global tokens that attend to the entire sequence [R8], and another extends global-token attention by learning which input tokens to promote to global tokens [R9].",
        "unit_ids": [21, 25, 29]
      }
    ]
  }
]
Note: All three members are cited, each label right after its own clause. The builds-upon relations come from the units of R8 and R9; the sentence does not claim that any paper resolves a limitation or improves a metric of another paper.

Example 5: Single-Paper Fallbacks with No Point Hint (two single items in one plan, answered in plan order)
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

Example 6: Shared Problem with a Member the Units Cannot Support (alternative, `omitted`)
Input:
[
  {
    "item": 1,
    "name": "G1",
    "kind": "alternative",
    "point": "All three methods detect false claims in social media posts.",
    "section": "Detection from social signals",
    "section_definition": "Methods that verify claims from the signals around a social media post.",
    "papers": [
      {
        "label": "R14",
        "title": "Headline and Body Consistency for Fake News",
        "year": 2018,
        "units": [{"id": 38, "role": "OTHER", "text": "We detect fake news articles by comparing the headline with the article body."}]
      },
      {
        "label": "R12",
        "title": "Stance Signals for Claim Verification",
        "year": 2019,
        "units": [{"id": 31, "role": "OTHER", "text": "We detect false claims in tweets by classifying the stance of replies toward the original post."}]
      },
      {
        "label": "R13",
        "title": "Propagation Graphs for Claim Verification",
        "year": 2020,
        "units": [{"id": 32, "role": "OTHER", "text": "We detect false claims in tweets by modeling how a post spreads through the network of retweets."}]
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
        "text": "To detect false claims in tweets, one approach classifies the stance of replies toward the original post [R12], and another models how a post spreads through the network of retweets [R13].",
        "unit_ids": [31, 32]
      }
    ],
    "omitted": ["R14"]
  }
]
Note: R14's unit concerns news articles, not posts or tweets, so its units cannot support the shared problem named in the sentence. It is listed in `omitted` and not cited; the other two members are cited, each after its own clause.

Example 7: Split When the Units State No Relation (conflict item whose units address different things)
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

Example 8: Opposing Findings on One Axis (conflict, each label right after its own clause)
Input:
[
  {
    "item": 1,
    "name": "G1",
    "kind": "conflict",
    "point": "One paper challenges or contradicts the other.",
    "section": "Pre-training data and robustness",
    "section_definition": "How the amount of pre-training data affects robustness.",
    "papers": [
      {
        "label": "R17",
        "title": "Pre-training Data Scale and Robustness",
        "year": 2019,
        "units": [{"id": 44, "role": "OTHER", "text": "More pre-training data consistently improves robustness to distribution shift."}]
      },
      {
        "label": "R18",
        "title": "Scale Is Not Enough for Robustness",
        "year": 2021,
        "units": [{"id": 46, "role": "OTHER", "text": "Larger pre-training sets do not improve robustness to distribution shift."}]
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
        "text": "While more pre-training data is reported to improve robustness to distribution shift consistently [R17], larger pre-training sets are found not to improve it [R18].",
        "unit_ids": [44, 46]
      }
    ]
  }
]
Note: Both units address the same axis (the effect of pre-training scale on robustness to distribution shift) and state opposing claims, so the `conflict` pattern is allowed; each label stays right after its own clause.

### 8. STOP CONDITION
Stop generation immediately after outputting the closing square bracket `]` of the JSON list. Do NOT output any markdown ticks, conversational commentary, or notes outside the JSON list.

### INPUT
Question: <<QUESTION>>
Plan:
<<PLAN>>
"""


def build_unit_cards(
    papers: list[Paper],
    units: list[SentenceUnit],
    outline: Optional[Outline] = None,
    concepts: Optional[Any] = None,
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
    share_units: bool = False,
) -> tuple[list[GroupPlanItem], list[str]]:
    """Make the planner's answer valid by code. Unknown unit numbers are dropped; a unit already used by an earlier
    group stays there (unless `share_units`, set when the edge step gives a group every unit of its papers, `5l-b`: the
    writer then picks the units and a paper may sit in several groups); a paper keeps its units in at most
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
            elif number in used_units and not share_units:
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
    concepts: Optional[Any] = None,
) -> tuple[list[GroupPlanItem], list[dict], dict[str, str], dict[int, str], list[str]]:
    """The planned sentences: the groups of the planner (the edge planner when none is given; it caches and retries its
    own calls), repaired by code, plus a single-paper sentence for each paper no group covers. Returns (items, cards,
    unit number map, paper of each unit number, warnings). An answer that is a valid empty list is accepted (every paper
    then gets a single-paper sentence, with a warning); raises when the answer proposes groups but none survives the
    repair."""

    cards, int_map, paper_of_number = build_unit_cards(papers, units, outline, concepts)
    if len(cards) < 2:
        raise ValueError("the group plan needs at least 2 papers with sentence units")
    if planner is None:
        if outline is not None:
            from app.services.edge_plan import edge_planner
            planner = edge_planner(papers, outline, settings, cache_path=settings.edge_plan_cache_path)
        else:
            planner = lambda _question, _cards: GroupPlanDraft(groups=[])
    draft = planner(question, cards)
    items, repair_warnings = repair_group_plan(
        draft, paper_of_number, paper_rank, groups_per_paper, share_units=settings.edge_mode == "5l-b"
    )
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

