"""P4 WriterAgent steps (DEC-EVAL-21): one LLM call proposes groups of sentence units from at least two
papers that share one point; code repairs the answer, adds a single-paper sentence for every paper left out, orders
the planned sentences under the outline sections and folds the writer's answer back into sections. The writer call and
the assembly of the markdown live in `pipeline.py` (`write_group_plan_draft`)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

from app.config import Settings
from app.llm import complete_text, parse_json_payload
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

GROUP_PLAN_PROMPT_VERSION = "v9"
GROUP_WRITER_PROMPT_VERSION = "v7"  # v7 (DRAFT, DEC-ARCH-36): the kinds are the P3 relations, one sentence pattern each; the author tunes it before any paid run
GENERAL_CONTEXT_HEADING = "General context"  # heading of a planned sentence whose papers belong to no outline section
GENERAL_CONTEXT_DEFINITION = "Papers that fit no thematic section."
MAX_PAPERS_PER_GROUP = 5  # DEC-EVAL-21: 90th percentile of papers per multi-cited sentence in the human text (dev targets)
GROUP_PLAN_ATTEMPTS = 2

GroupPlanner = Callable[[str, list[dict]], GroupPlanDraft]

GROUP_PLAN_PROMPT = """### 1. ROLE
You are an Academic Research Synthesizer specializing in cross-document scientific literature analysis and multi-paper proposition grouping.

### 2. TASK
Analyze the candidate scientific papers provided under INPUT and propose multi-paper sentence groups that synthesize shared technical mechanisms, a shared stated problem, empirical contrasts, or conceptual extensions across at least two distinct papers.

### 3. CONTEXT
- Input: A single JSON object under `### INPUT` with two keys:
  1. `question`: The central research question governing the literature synthesis (string).
  2. `papers`: A list of candidate papers. Each paper object contains:
     - `label`: Citation identifier (string, e.g., "R1", "R2"). Labels follow the search ranking, NOT the publication order.
     - `title`: Paper title (string).
     - `year`: (optional) Publication year (integer).
     - `section`: (optional) The paper's primary section in the outline of the review ("General context" means it fits no thematic section).
     - `methods`, `tasks`: (optional) Method and Task concept names that an automatic extraction found in the paper (lists of strings).
     - `related`: (optional) Relations to other papers found by that extraction: a list of `{"paper": label, "kind": "alternative" | "same_method", "concept": name}`; "alternative" means the same task with a different method, "same_method" means the same method applied to another task.
     - `units`: A list of sentence units from the paper's abstract. Each unit is a proposition rewritten by an LLM from exactly one abstract sentence, so it can be imperfect; what a paper asserts is only what its unit `text` says. Each unit contains:
       - `id`: Global unit number assigned by code (integer, 1 to M).
       - `role`: Rhetorical category (string, exactly one of "BACKGROUND", "OBJECTIVE", "METHOD", "RESULT", "OTHER").
       - `text`: Proposition statement (string).
- Hints: `year`, `section`, `methods`, `tasks` and `related` only help you find candidate groups. They come from automatic steps and can be wrong, they are never evidence, and every group must be justified by the `text` of its units.
- Scope & Cardinality:
  * Select specific proposition units, not entire papers.
  * Each group MUST synthesize units from at least 2 and at most <<MAX_PAPERS>> distinct papers.
  * A paper that no group covers still receives its own single-paper sentence from code, so leave a paper out only when its units share no specific mechanism, stated problem, contrast or extension with another paper; do not force an invalid group, and do not leave a paper out when such a relation exists.

### 4. INSTRUCTIONS (Do's & Don'ts)
DO:
1. [Rhetorical Role-Compatible Pairing]: Ensure units paired across papers share compatible rhetorical functions:
   - `common_approach`: Synthesize units that both describe core METHOD mechanisms (e.g., shared architectural design, similar loss formulation) or identical OBJECTIVE targets.
   - `contrast`: Compare opposing METHOD paradigms tackling a shared problem (e.g., sparse vs dense attention), or juxtapose RESULT units only when both units name the same dataset or task and the same metric.
   - `extension`: Link a foundational METHOD unit from an earlier paper with an adaptive, specialized, or mitigating METHOD unit from a subsequent paper.
   - `same_problem`: Link units that address the same specific problem or task, named in the units themselves, with mechanisms that are neither shared nor set against each other.
2. [Compositional Entailment]: Ensure the group's `point` is strictly an inferential intersection or valid logical consequence of the selected units. If unit 1 states fact A and unit 2 states fact B, the `point` must state only what logically holds across A and B without introducing external unasserted claims.
3. [Sharp Group Point]: Formulate `point` as exactly one concise, academically rigorous sentence stating what the papers share, how their methods/results contrast, or how one work generalizes another.
4. [Standard Relation Kind]: Assign `kind` strictly as one of:
   - `common_approach`: The papers converge on a shared algorithmic mechanism, formulation, or architectural paradigm.
   - `contrast`: The papers propose alternative, competing solutions to the same challenge, or demonstrate contrasting empirical trade-offs; the units themselves set the two against each other.
   - `extension`: A subsequent work directly builds upon, adapts, improves, or resolves a bottleneck of an earlier framework. Use it only when the later paper's own unit says so (e.g., "we extend", "building on"), or when the `year` values show the order and the later unit states the build-on relation. Never infer the order from the labels, the titles or prior knowledge.
   - `same_problem`: The papers address the same specific problem or task that their units name, in parallel ways; use it instead of `contrast` when no unit opposes the mechanisms. A shared application domain or benchmark alone is not a shared problem.
   - `other`: An authentic, well-grounded multi-paper technical relation (e.g., complementary pipeline components) not captured by the above.
5. [Multi-Paper Cardinality]: Ensure every group contains units from at least 2 and at most <<MAX_PAPERS>> distinct papers.
6. [Disjoint Unit Usage]: Assign each unit `id` to at most ONE group across the entire plan. (A paper may participate in at most <<MAX_GROUPS_PER_PAPER>> groups, each time through different units).
7. [Valid Unit IDs]: Populate `unit_ids` strictly using the integer unit `id`s from the input.
8. [Section Preference]: Prefer groups whose papers share the same `section`. Combine papers of different sections only when their units clearly share the same mechanism or problem.
9. [Use of Hints]: Use `methods`, `tasks` and `related` to find candidates: papers with an "alternative" relation are candidates for `contrast` or `same_problem`; papers with a "same_method" relation are candidates for `common_approach`. Confirm each candidate against the unit text, and drop it when the units do not support it.
10. [Rationale]: Before `kind` and `point`, write `rationale`: one or two sentences naming, for each selected unit, the proposition it contributes and why the units belong together.

DON'T:
1. [NO Over-Attribution]: NEVER ascribe an attribute, capability, or technical mechanism from one paper to all papers in the group. If Paper A proposes offline optimization and Paper B proposes online retrieval, do NOT assert that "both methods optimize models without additional resources" unless every paper's units explicitly assert that claim.
2. [NO Connective-Only Pseudo-Synthesis]: NEVER group papers simply because their independent assertions can be joined by a grammatical connective ("while", "and", "whereas"). A valid group requires an authentic conceptual or methodological intersection, not syntactic juxtaposition of unrelated facts.
3. [NO Superficial / Metadata Grouping]: NEVER group papers solely based on general application domain, shared evaluation benchmarks, or common baseline models. The synthesis must be grounded in primary methodological mechanisms, a specifically named problem, or empirical findings.
4. [NO Conceptual Granularity Mismatch]: NEVER group a broad architectural paradigm with a minor low-level implementation heuristic as peer siblings. Group units at comparable levels of abstraction.
5. [NO Single-Paper Silos]: NEVER output a group containing units from only one paper.
6. [NO Unit Hallucination]: NEVER invent unit IDs or reference unit IDs not present in the input.
7. [NO Speculative Editorializing]: Do not inject editorial praise, ungrounded critique, or future research gap claims into `point`.
8. [NO Cross-Benchmark Comparison]: NEVER contrast numbers or results that the units report on different datasets or metrics.

### 5. CHAIN OF THOUGHT (the `rationale` field)
The `rationale` of each group is the only reasoning you write; write nothing else outside the JSON. While writing it, check that:
1. Every selected unit supports the `point`, and every paper of the group is represented by at least one selected unit.
2. No property of one paper is attributed to another, and no connective-only juxtaposition is formed.
3. The group has 2 to <<MAX_PAPERS>> distinct papers, no unit `id` is used in another group, and no paper exceeds <<MAX_GROUPS_PER_PAPER>> groups.
4. The `kind` fits its definition; for `extension` the build-on relation is stated in a unit or follows the years plus a unit.

### 6. OUTPUT FORMAT
Output exactly ONE valid JSON list conforming to this schema, without markdown code fences or surrounding text:
[
  {
    "rationale": "<one or two sentences naming what each selected unit contributes>",
    "kind": "<common_approach | contrast | extension | same_problem | other>",
    "point": "<concise one-sentence synthesis statement>",
    "unit_ids": [<integer unit id>, <integer unit id>]
  }
]
If no group meets the rules above, output exactly `[]`.

### 7. EXAMPLES
Example 1: Three-Paper Convergence with a Same-Benchmark Near-Miss Omitted (common_approach)
Input:
{
  "question": "How do parameter-efficient adaptation methods modify transformer weights?",
  "papers": [
    {
      "label": "R1",
      "title": "Low-Rank Adaptation for Pretrained Language Models",
      "section": "Adaptation by weight updates",
      "units": [
        {"id": 1, "role": "METHOD", "text": "We freeze the pre-trained weights and represent the weight updates of transformer attention layers as trainable low-rank matrices."},
        {"id": 2, "role": "RESULT", "text": "The method matches full fine-tuning accuracy on language understanding tasks."}
      ]
    },
    {
      "label": "R2",
      "title": "Factorized Parameter Updates for Efficient Tuning",
      "section": "Adaptation by weight updates",
      "units": [
        {"id": 3, "role": "METHOD", "text": "We decompose the weight updates of transformer attention layers into products of low-rank matrices to reduce trainable parameters."}
      ]
    },
    {
      "label": "R3",
      "title": "Low-Rank Updates for Vision Transformers",
      "section": "Adaptation by weight updates",
      "units": [
        {"id": 4, "role": "METHOD", "text": "We express the weight updates of vision transformer attention layers as low-rank matrices and train only these matrices."}
      ]
    },
    {
      "label": "R4",
      "title": "A Training Cost Study on Language Understanding Benchmarks",
      "section": "General context",
      "units": [
        {"id": 5, "role": "RESULT", "text": "We report training time and memory use of several models on a language understanding benchmark."}
      ]
    }
  ]
}
Output:
[
  {
    "rationale": "Units 1, 3 and 4 each represent the weight updates of transformer attention layers as low-rank matrices, and the three papers share one section; unit 5 only reports training cost on a benchmark.",
    "kind": "common_approach",
    "point": "All three methods represent the weight updates of transformer attention layers as low-rank matrices.",
    "unit_ids": [1, 3, 4]
  }
]
Note: R1, R2 and R3 state the same mechanism in their own units, so one group holds three papers. R4 shares only the language understanding benchmark with R1, which is not a methodological synthesis point, so it is omitted.

Example 2: Methodological Contrast on a Shared Axis (contrast)
Input:
{
  "question": "How do neural sequence models mitigate quadratic complexity for long-document processing?",
  "papers": [
    {
      "label": "R1",
      "title": "Block-Sparse Local Multi-Head Self-Attention",
      "units": [
        {"id": 6, "role": "METHOD", "text": "We restrict self-attention computation to fixed-size local context blocks to achieve sub-quadratic memory complexity while retaining attention patterns."}
      ]
    },
    {
      "label": "R2",
      "title": "Linear Recurrent State-Space Models for Long Sequences",
      "units": [
        {"id": 7, "role": "METHOD", "text": "Rather than modifying self-attention, we replace attention matrices entirely with continuous recurrent state-space ODEs to achieve linear scaling."}
      ]
    }
  ]
}
Output:
[
  {
    "rationale": "Unit 6 restricts self-attention to local blocks, while unit 7 explicitly replaces attention matrices with state-space ODEs instead of modifying self-attention; both address attention complexity.",
    "kind": "contrast",
    "point": "To lower attention complexity, one method restricts self-attention to fixed-size local context blocks, while the other replaces attention matrices entirely with continuous recurrent state-space ODEs.",
    "unit_ids": [6, 7]
  }
]
Note: Contrast groups set two competing mechanisms against each other on an axis (here, attention complexity) that both units address.

Example 3: Sequential Extension and One Paper in Two Groups Through Different Units (contrast & extension)
Input:
{
  "question": "How do dense retrieval frameworks optimize representation learning and negative sampling?",
  "papers": [
    {
      "label": "R1",
      "title": "Dense Passage Retrieval for Open-Domain QA",
      "year": 2020,
      "units": [
        {"id": 8, "role": "METHOD", "text": "We train dual-encoders using in-batch negative passages mined randomly from the corpus batch."},
        {"id": 9, "role": "RESULT", "text": "Random in-batch negatives cause false negative collisions in dense vector spaces."}
      ]
    },
    {
      "label": "R2",
      "title": "Iterative Hard Negative Mining for Dense Retrieval",
      "year": 2021,
      "units": [
        {"id": 10, "role": "METHOD", "text": "Rather than random in-batch negatives, we mine hard negative passages iteratively using the updated dual-encoder checkpoint."},
        {"id": 11, "role": "METHOD", "text": "We store the mined hard negative passages as embeddings and refresh them as the encoder is updated."}
      ]
    },
    {
      "label": "R3",
      "title": "Dynamic Cross-Batch Memory Queues for Contrastive Retrieval",
      "year": 2022,
      "units": [
        {"id": 12, "role": "METHOD", "text": "We extend the hard negative sampling framework by maintaining a dynamic cross-batch memory queue of negative embeddings across training steps."}
      ]
    }
  ]
}
Output:
[
  {
    "rationale": "Unit 8 trains with randomly mined in-batch negatives, and unit 10 says it mines hard negatives instead, using the updated checkpoint.",
    "kind": "contrast",
    "point": "One method trains dual-encoders with randomly mined in-batch negative passages, while the other mines hard negative passages iteratively with the updated dual-encoder checkpoint.",
    "unit_ids": [8, 10]
  },
  {
    "rationale": "Unit 12 states that it extends the hard negative sampling framework, and unit 11 describes hard negatives kept as embeddings, which the negative embedding queue of unit 12 also keeps; the later year of R3 agrees with the extension.",
    "kind": "extension",
    "point": "One method stores mined hard negative passages as embeddings refreshed with the encoder, and the other extends hard negative sampling with a dynamic cross-batch memory queue of negative embeddings.",
    "unit_ids": [11, 12]
  }
]
Note: Paper R2 appears in two groups, each time through a different unit (10 and 11); no unit id appears twice. The extension relation is stated in R3's own unit ("We extend the hard negative sampling framework") and agrees with the years.

Example 4: Conflicting Constraints and Anti-Over-Attribution Trap (common_approach)
Input:
{
  "question": "How do neural machine translation systems optimize inference efficiency?",
  "papers": [
    {
      "label": "R1",
      "title": "Offline Knowledge Distillation for Compact Translation",
      "units": [
        {"id": 13, "role": "METHOD", "text": "We distill translation models into shallow student networks offline, requiring no additional memory or external storage during inference."}
      ]
    },
    {
      "label": "R2",
      "title": "Nearest Neighbor Translation with Dynamic Datastores",
      "units": [
        {"id": 14, "role": "METHOD", "text": "We augment translation decoders by querying a massive external kNN vector datastore of bilingual tokens at inference time."}
      ]
    },
    {
      "label": "R3",
      "title": "Structured Weight Pruning for Low-Resource Translation",
      "units": [
        {"id": 15, "role": "METHOD", "text": "We prune redundant attention heads offline to speed up inference without requiring external datastores or hardware caches."}
      ]
    }
  ]
}
Output:
[
  {
    "rationale": "Unit 13 distills offline and unit 15 prunes offline, and both state that no external storage or datastore is needed; unit 14 queries an external datastore, so its paper is excluded.",
    "kind": "common_approach",
    "point": "Both methods change the translation model offline, by distillation into shallow student networks and by pruning attention heads, and neither requires external storage or datastores.",
    "unit_ids": [13, 15]
  }
]
Note: Paper R2 is excluded. Claiming that all three methods avoid external resources, or joining R1 and R2 with 'while', would be an over-attribution error, because R2 requires an external datastore whereas R1 and R3 avoid one.

Example 5: Same Domain and Benchmark, Different Problems (no valid group)
Input:
{
  "question": "How do dialogue systems ground their responses in external knowledge?",
  "papers": [
    {
      "label": "R1",
      "title": "Distilling Dialogue Models",
      "units": [
        {"id": 16, "role": "METHOD", "text": "We distill a large dialogue model into a smaller one using synthetic conversations."},
        {"id": 17, "role": "RESULT", "text": "The distilled model is evaluated on a knowledge-grounded dialogue benchmark."}
      ]
    },
    {
      "label": "R2",
      "title": "Retrieval for Grounded Responses",
      "units": [
        {"id": 18, "role": "METHOD", "text": "We retrieve Wikipedia passages and condition the response generator on them."},
        {"id": 19, "role": "RESULT", "text": "The system is evaluated on a knowledge-grounded dialogue benchmark."}
      ]
    }
  ]
}
Output:
[]
Note: R1 and R2 share only the dialogue domain and the evaluation benchmark, and their methods address different problems (model size versus grounding), so no valid group exists and the correct output is an empty list.

Example 6: Same Named Problem, Parallel Mechanisms (same_problem, with concept hints)
Input:
{
  "question": "How do systems detect false claims on social media?",
  "papers": [
    {
      "label": "R1",
      "title": "Stance Signals for Claim Verification",
      "year": 2019,
      "section": "Detection from social signals",
      "methods": ["reply stance classification"],
      "tasks": ["false claim detection"],
      "related": [{"paper": "R2", "kind": "alternative", "concept": "false claim detection"}],
      "units": [
        {"id": 20, "role": "METHOD", "text": "We detect false claims in tweets by classifying the stance of replies toward the original post."}
      ]
    },
    {
      "label": "R2",
      "title": "Propagation Graphs for Claim Verification",
      "year": 2020,
      "section": "Detection from social signals",
      "methods": ["propagation graph modeling"],
      "tasks": ["false claim detection"],
      "related": [{"paper": "R1", "kind": "alternative", "concept": "false claim detection"}],
      "units": [
        {"id": 21, "role": "METHOD", "text": "We detect false claims in tweets by modeling how a post spreads through the network of retweets."}
      ]
    }
  ]
}
Output:
[
  {
    "rationale": "Units 20 and 21 both name the same task, detecting false claims in tweets, and use different signals (reply stance, retweet spread); neither unit opposes the other mechanism, so the kind is same_problem rather than contrast.",
    "kind": "same_problem",
    "point": "Both methods detect false claims in tweets, one from the stance of replies toward the post and the other from how the post spreads through retweets.",
    "unit_ids": [20, 21]
  }
]
Note: The "alternative" relation and the shared section only suggested the candidate; the group is justified by the two unit texts.

### 8. STOP CONDITION
Output ONLY the valid JSON list (an empty list `[]` when no group qualifies) starting with `[` and ending with `]`. Stop generation immediately after the closing `]` bracket. Do not include markdown commentary, explanations, or notes outside the JSON list.

### INPUT
<<INPUT>>
"""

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


RATIONALE_MODES = ("before", "none", "after")  # where the planner writes `rationale`; "before" is GROUP_PLAN_PROMPT as shipped
_RATIONALE_RULE_BEFORE = (
    "10. [Rationale]: Before `kind` and `point`, write `rationale`: one or two sentences naming, for each selected unit, "
    "the proposition it contributes and why the units belong together."
)
_RATIONALE_RULE_AFTER = _RATIONALE_RULE_BEFORE.replace("Before `kind` and `point`", "After `unit_ids`")
_SECTION5_BEFORE = (
    "### 5. CHAIN OF THOUGHT (the `rationale` field)\n"
    "The `rationale` of each group is the only reasoning you write; write nothing else outside the JSON. While writing it, check that:"
)
_SECTION5_NONE = "### 5. CHECKLIST\nWrite nothing outside the JSON. Before answering, check that:"
_SECTION5_AFTER = _SECTION5_BEFORE.replace("While writing it, check that:", "Write it after `unit_ids`, and use it to check that:")
# One group in the output schema or in an example: `rationale` first, then kind, point and unit_ids.
_RATIONALE_GROUP = re.compile(r'(?m)^( +)"rationale": (".*"),\n( +"kind": .*\n +"point": .*\n +"unit_ids": \[[^\]]*\])$')


def render_group_plan_prompt(rationale: str = "before") -> str:
    """The planner prompt for one condition of the rationale ablation. "before" is `GROUP_PLAN_PROMPT` itself; "none"
    drops the rationale rule, the key in the schema and in every example and turns the reasoning heading into a plain
    checklist; "after" keeps the same words but asks for the rationale after `unit_ids`, in the schema and in every
    example. The variants are derived from the one prompt so that nothing else differs; an edit of the prompt that
    breaks a derivation raises instead of silently changing a condition."""

    if rationale not in RATIONALE_MODES:
        raise ValueError(f"unknown rationale mode {rationale!r}; use one of {RATIONALE_MODES}")
    text = GROUP_PLAN_PROMPT
    if rationale == "before":
        return text

    def swap(old: str, new: str) -> None:
        nonlocal text
        if text.count(old) != 1:
            raise ValueError(f"the planner prompt no longer contains exactly one {old[:50]!r}")
        text = text.replace(old, new)

    if rationale == "none":
        swap(_RATIONALE_RULE_BEFORE + "\n", "")
        swap(_SECTION5_BEFORE, _SECTION5_NONE)
        text, changed = _RATIONALE_GROUP.subn(r"\3", text)
    else:
        swap(_RATIONALE_RULE_BEFORE, _RATIONALE_RULE_AFTER)
        swap(_SECTION5_BEFORE, _SECTION5_AFTER)
        text, changed = _RATIONALE_GROUP.subn(r'\3,\n\1"rationale": \2', text)
    if not changed:
        raise ValueError("the planner prompt no longer has a group with a rationale key")
    return text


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


def _build_group_plan_prompt(question: str, cards: list[dict], groups_per_paper: int, rationale: str = "before") -> str:
    input_payload = {
        "question": question,
        "papers": cards,
    }
    return (
        render_group_plan_prompt(rationale).replace("<<MAX_PAPERS>>", str(MAX_PAPERS_PER_GROUP))
        .replace("<<MAX_GROUPS_PER_PAPER>>", str(groups_per_paper))
        .replace("<<INPUT>>", json.dumps(input_payload, ensure_ascii=False, indent=2))
    )


def _group_plan_settings(settings: Settings) -> Settings:
    return settings.model_copy(update={"llm_model": settings.group_plan_model or settings.llm_model, "llm_temperature": 0.0})


def _llm_group_planner(settings: Settings, on_call: Optional[Callable[[str, str, float], None]] = None) -> GroupPlanner:
    """The LLM planner. `on_call(prompt, raw_answer, seconds)` lets the rationale ablation record every call."""

    plan_settings = _group_plan_settings(settings)

    def plan(question: str, cards: list[dict]) -> GroupPlanDraft:
        prompt = _build_group_plan_prompt(question, cards, settings.writer_sentences_per_paper, settings.group_plan_rationale)
        started = time.monotonic()
        raw = complete_text(plan_settings, prompt)
        if on_call is not None:
            on_call(prompt, raw, time.monotonic() - started)
        return parse_json_payload(raw, GroupPlanDraft)

    return plan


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
                rationale=" ".join(raw.rationale.split()),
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


def _cache_key(question: str, model: str, cards: list[dict], groups_per_paper: int, rationale: str = "before") -> str:
    digest = hashlib.sha1(json.dumps(cards, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    raw = f"groupplan-{GROUP_PLAN_PROMPT_VERSION}|{model}|{question}|{groups_per_paper}|{digest}"
    if rationale != "before":  # the shipped prompt keeps its old key
        raw += f"|rationale-{rationale}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _load_cached_draft(path: Optional[str], key: str) -> Optional[GroupPlanDraft]:
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        record = json.load(handle).get(key)
    return GroupPlanDraft.model_validate(record["draft"]) if record else None


def _store_cached_draft(path: Optional[str], key: str, question: str, model: str, draft: GroupPlanDraft) -> None:
    if not path:
        return
    target = Path(path)
    cache: dict = {}
    if target.exists():
        try:
            cache = json.loads(target.read_text(encoding="utf-8"))
        except ValueError:  # corrupt cache file: start a fresh one
            cache = {}
    cache[key] = {
        "question": question,
        "model": model,
        "prompt_version": GROUP_PLAN_PROMPT_VERSION,
        "draft": draft.model_dump(),
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)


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
    """The planned sentences: groups from one LLM call (retried once, cached by model, prompt version, question,
    groups per paper and cards, which hold the year, section and concept hints) plus a single-paper sentence for each paper no group covers. Returns (items, cards,
    unit number map, paper of each unit number, warnings). An answer that is a valid empty list is accepted (every paper
    then gets a single-paper sentence, with a warning); raises when the answer proposes groups but none survives the
    repair, or stays unreadable after the attempts."""

    cards, int_map, paper_of_number = build_unit_cards(papers, units, outline, concepts)
    if len(cards) < 2:
        raise ValueError("the group plan needs at least 2 papers with sentence units")
    model = settings.group_plan_model or settings.llm_model
    warnings: list[str] = []
    key = _cache_key(question, model, cards, groups_per_paper, settings.group_plan_rationale)
    try:
        draft = _load_cached_draft(settings.group_plan_cache_path, key)
    except (OSError, ValueError) as exc:  # unreadable or corrupt cache: treat as a miss
        draft = None
        warnings.append(f"Group plan cache unreadable, regenerating: {exc}")
    cached = draft is not None
    if planner is None:
        if outline is not None:
            from app.services.edge_plan import edge_planner
            planner = edge_planner(papers, outline, settings, cache_path=settings.edge_plan_cache_path)
        else:
            planner = lambda _question, _cards: GroupPlanDraft(groups=[])
    last_error: Optional[Exception] = None
    items: list[GroupPlanItem] = []
    repair_warnings: list[str] = []
    accepted = False
    for _ in range(1 if cached else GROUP_PLAN_ATTEMPTS):
        try:
            if draft is None:
                draft = planner(question, cards)
            items, repair_warnings = repair_group_plan(
                draft, paper_of_number, paper_rank, groups_per_paper, share_units=settings.edge_mode == "5l-b"
            )
            if not items and draft.groups:
                raise ValueError("the group plan has no group of at least 2 papers")
            accepted = True
            break
        except Exception as exc:  # bad JSON / schema / empty plan / transient LLM error: retry, then raise
            last_error = exc
            if not cached:
                draft = None
    if not accepted:
        assert last_error is not None
        raise last_error
    if not items:
        warnings.append("Group plan: the planner proposed no group; every paper gets a single-paper sentence.")
    if not cached:
        try:
            _store_cached_draft(settings.group_plan_cache_path, key, question, model, draft)
        except OSError as exc:
            warnings.append(f"Group plan cache not written: {exc}")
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

