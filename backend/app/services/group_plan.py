"""Group-plan writer steps (DEC-EVAL-21, arm A3-g): one LLM call proposes groups of sentence units from at least two
papers that share one point; code repairs the answer, adds a single-paper sentence for every paper left out, orders
the planned sentences under the outline sections and folds the writer's answer back into sections. The writer call and
the assembly of the markdown live in `pipeline.py` (`write_group_plan_draft`)."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

from app.config import Settings
from app.llm import complete_text, parse_json_payload
from app.models import (
    GENERAL_CONTEXT_SECTION,
    GROUP_PLAN_KINDS,
    GROUP_PLAN_SINGLE,
    GroupPlanDraft,
    GroupPlanItem,
    Outline,
    Paper,
    RhetoricalType,
    SentenceUnit,
    WriterOutputSchema,
)
from app.utils.sentence_tokenizer import extract_citation_labels

GROUP_PLAN_PROMPT_VERSION = "v8"
GROUP_WRITER_PROMPT_VERSION = "v4"
MAX_PAPERS_PER_GROUP = 5  # DEC-EVAL-21: 90th percentile of papers per multi-cited sentence in the human text (dev targets)
GROUP_PLAN_ATTEMPTS = 2

GroupPlanner = Callable[[str, list[dict]], GroupPlanDraft]

GROUP_PLAN_PROMPT = """### 1. ROLE
You are an Academic Research Synthesizer specializing in cross-document scientific literature analysis and multi-paper proposition grouping.

### 2. TASK
Analyze the candidate scientific papers provided under INPUT and propose multi-paper sentence groups that synthesize shared technical mechanisms, empirical contrasts, or conceptual extensions across at least two distinct papers.

### 3. CONTEXT
- Input: A single JSON object under `### INPUT` with two keys:
  1. `question`: The central research question governing the literature synthesis (string).
  2. `papers`: A list of candidate papers. Each paper object contains:
     - `label`: Citation identifier (string, e.g., "R1", "R2").
     - `title`: Paper title (string).
     - `units`: A list of sentence units from the paper's abstract. Each unit is a proposition rewritten by an LLM from exactly one abstract sentence, so it can be imperfect; what a paper asserts is only what its unit `text` says. Each unit contains:
       - `id`: Global unit number assigned by code (integer, 1 to M).
       - `role`: Rhetorical category (string, exactly one of "BACKGROUND", "OBJECTIVE", "METHOD", "RESULT", "OTHER").
       - `text`: Proposition statement (string).
- Scope & Cardinality:
  * Select specific proposition units, not entire papers.
  * Each group MUST synthesize units from at least 2 and at most <<MAX_PAPERS>> distinct papers.
  * Papers or units that do not share a substantive technical relation must be omitted (omitting an unfitted paper is strictly preferred over forcing an invalid group).

### 4. INSTRUCTIONS (Do's & Don'ts)
DO:
1. [Rhetorical Role-Compatible Pairing]: Ensure units paired across papers share compatible rhetorical functions:
   - `common_approach`: Synthesize units that both describe core METHOD mechanisms (e.g., shared architectural design, similar loss formulation) or identical OBJECTIVE targets.
   - `contrast`: Compare opposing METHOD paradigms tackling a shared problem (e.g., sparse vs dense attention), or juxtapose RESULT units demonstrating divergent empirical trade-offs (e.g., higher accuracy vs reduced latency).
   - `extension`: Link a foundational METHOD unit from an earlier paper with an adaptive, specialized, or mitigating METHOD unit from a subsequent paper.
2. [Compositional Entailment]: Ensure the group's `point` is strictly an inferential intersection or valid logical consequence of the selected units. If unit 1 states fact A and unit 2 states fact B, the `point` must state only what logically holds across A and B without introducing external unasserted claims.
3. [Sharp Group Point]: Formulate `point` as exactly one concise, academically rigorous sentence stating what the papers share, how their methods/results contrast, or how one work generalizes another.
4. [Standard Relation Kind]: Assign `kind` strictly as one of:
   - `common_approach`: The papers converge on a shared algorithmic mechanism, formulation, or architectural paradigm.
   - `contrast`: The papers propose alternative, competing solutions to the same challenge or demonstrate contrasting empirical trade-offs.
   - `extension`: A subsequent work directly builds upon, adapts, improves, or resolves a bottleneck of an earlier framework.
   - `other`: An authentic, well-grounded multi-paper technical relation (e.g., complementary pipeline components) not captured by the above.
5. [Multi-Paper Cardinality]: Ensure every group contains units from at least 2 and at most <<MAX_PAPERS>> distinct papers.
6. [Disjoint Unit Usage]: Assign each unit `id` to at most ONE group across the entire plan. (A paper may participate in at most <<MAX_GROUPS_PER_PAPER>> groups, each time through different units).
7. [Valid Unit IDs]: Populate `unit_ids` strictly using the integer unit `id`s from the input.

DON'T:
1. [NO Over-Attribution]: NEVER ascribe an attribute, capability, or technical mechanism from one paper to all papers in the group. If Paper A proposes offline optimization and Paper B proposes online retrieval, do NOT assert that "both methods optimize models without additional resources" unless every paper's units explicitly assert that claim.
2. [NO Connective-Only Pseudo-Synthesis]: NEVER group papers simply because their independent assertions can be joined by a grammatical connective ("while", "and", "whereas"). A valid group requires an authentic conceptual or methodological intersection, not syntactic juxtaposition of unrelated facts.
3. [NO Superficial / Metadata Grouping]: NEVER group papers solely based on general application domain, shared evaluation benchmarks, or common baseline models. The synthesis must be grounded in primary methodological mechanisms or empirical findings.
4. [NO Conceptual Granularity Mismatch]: NEVER group a broad architectural paradigm with a minor low-level implementation heuristic as peer siblings. Group units at comparable levels of abstraction.
5. [NO Single-Paper Silos]: NEVER output a group containing units from only one paper. Leaving a paper out is strictly preferred over forcing an ungrounded or singleton group.
6. [NO Unit Hallucination]: NEVER invent unit IDs or reference unit IDs not present in the input.
7. [NO Speculative Editorializing]: Do not inject editorial praise, ungrounded critique, or future research gap claims into `point`.

### 5. CHAIN OF THOUGHT (Internal Verification)
Execute the following 5-step analysis internally before generating the final JSON:
1. Question & Axis Decomposition: Identify the primary technical dilemmas, methodological dimensions, and comparative axes demanded by the research question.
2. Candidate Mapping & Role Filtering: Scan candidate proposition units by `role`. Focus on METHOD and RESULT units that directly address the core comparative axis.
3. Consensus & Contrast Detection: Identify clusters of 2 to <<MAX_PAPERS>> distinct papers exhibiting genuine methodological consensus, direct algorithmic contrast, or sequential extension.
4. Entailment & Anti-Over-Attribution Audit: Verify that every paper in each candidate cluster is supported by explicit unit text, that no claim is over-attributed to a paper whose units do not assert it, and that no connective-only pseudo-synthesis is formed.
5. Constraint & Disjoint ID Audit: Verify that no unit ID is assigned to multiple groups, discard any clusters with fewer than 2 distinct papers, draft a crisp one-sentence `point`, and assemble the unit IDs.
(Perform this reasoning silently; do NOT emit the analysis or reasoning steps in the output).

### 6. OUTPUT FORMAT
Output exactly ONE valid JSON list conforming to this schema, without markdown code fences or surrounding text:
[
  {
    "kind": "<common_approach | contrast | extension | other>",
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
      "units": [
        {"id": 1, "role": "METHOD", "text": "We freeze the pre-trained weights and represent the weight updates of transformer attention layers as trainable low-rank matrices."},
        {"id": 2, "role": "RESULT", "text": "The method matches full fine-tuning accuracy on language understanding tasks."}
      ]
    },
    {
      "label": "R2",
      "title": "Factorized Parameter Updates for Efficient Tuning",
      "units": [
        {"id": 3, "role": "METHOD", "text": "We decompose the weight updates of transformer attention layers into products of low-rank matrices to reduce trainable parameters."}
      ]
    },
    {
      "label": "R3",
      "title": "Low-Rank Updates for Vision Transformers",
      "units": [
        {"id": 4, "role": "METHOD", "text": "We express the weight updates of vision transformer attention layers as low-rank matrices and train only these matrices."}
      ]
    },
    {
      "label": "R4",
      "title": "A Training Cost Study on Language Understanding Benchmarks",
      "units": [
        {"id": 5, "role": "RESULT", "text": "We report training time and memory use of several models on a language understanding benchmark."}
      ]
    }
  ]
}
Output:
[
  {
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
      "units": [
        {"id": 8, "role": "METHOD", "text": "We train dual-encoders using in-batch negative passages mined randomly from the corpus batch."},
        {"id": 9, "role": "RESULT", "text": "Random in-batch negatives cause false negative collisions in dense vector spaces."}
      ]
    },
    {
      "label": "R2",
      "title": "Iterative Hard Negative Mining for Dense Retrieval",
      "units": [
        {"id": 10, "role": "METHOD", "text": "Rather than random in-batch negatives, we mine hard negative passages iteratively using the updated dual-encoder checkpoint."},
        {"id": 11, "role": "METHOD", "text": "We store the mined hard negative passages as embeddings and refresh them as the encoder is updated."}
      ]
    },
    {
      "label": "R3",
      "title": "Dynamic Cross-Batch Memory Queues for Contrastive Retrieval",
      "units": [
        {"id": 12, "role": "METHOD", "text": "We extend the hard negative sampling framework by maintaining a dynamic cross-batch memory queue of negative embeddings across training steps."}
      ]
    }
  ]
}
Output:
[
  {
    "kind": "contrast",
    "point": "One method trains dual-encoders with randomly mined in-batch negative passages, while the other mines hard negative passages iteratively with the updated dual-encoder checkpoint.",
    "unit_ids": [8, 10]
  },
  {
    "kind": "extension",
    "point": "One method stores mined hard negative passages as embeddings refreshed with the encoder, and the other extends hard negative sampling with a dynamic cross-batch memory queue of negative embeddings.",
    "unit_ids": [11, 12]
  }
]
Note: Paper R2 appears in two groups, each time through a different unit (10 and 11); no unit id appears twice. The extension relation is stated in R3's own unit ("We extend the hard negative sampling framework").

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

### 8. STOP CONDITION
Output ONLY the valid JSON list (an empty list `[]` when no group qualifies) starting with `[` and ending with `]`. Stop generation immediately after the closing `]` bracket. Do not include markdown commentary, explanations, or notes outside the JSON list.

### INPUT
<<INPUT>>
"""

GROUP_WRITER_PROMPT = """### 1. ROLE
You are a Senior Scientific Synthesizer & Meta-Analytic Survey Author specialized in systematic related work composition, comparative multi-document synthesis, and rigorous clause-level evidentiary citation grounding.

### 2. TASK
Write exactly one coherent, scholarly Related Work sentence for each item of the plan provided under INPUT. Each item specifies candidate papers with sentence units that must be synthesized and cited.

### 3. CONTEXT
- Input structure under `### INPUT`:
  1. `Question`: The central research question governing the literature review.
  2. `Plan`: A JSON list of planned items. Each item represents either a multi-paper synthesis group (name like "G1") or a single-paper fallback (name like "S1"), containing:
     - `item`: Position of the item in the plan (1, 2, ...); it is NOT a unit number.
     - `name`: Identifier of the planned item (e.g., "G1", "S1").
     - `kind`: The technical relationship governing the item ("common_approach", "contrast", "extension", "other", or "single").
     - `point`: (For groups) A concise summary hint of the shared conceptual or methodological proposition across the papers.
     - `papers`: Candidate papers assigned to this item. Each paper includes:
       - `label`: Citation identifier (e.g., "R1", "R2").
       - `title`: Paper title.
       - `units`: List of sentence units from the paper's abstract. Each unit is a proposition rewritten by an LLM from exactly one abstract sentence, so it can be imperfect; what a paper asserts is only what its unit `text` says. Each unit has:
         - `id`: Global unit number assigned by code (e.g., 1, 2, ...); these are the numbers to list in `unit_ids`.
         - `role`: Rhetorical category (exactly one of "BACKGROUND", "OBJECTIVE", "METHOD", "RESULT", "OTHER").
         - `text`: Proposition statement.

### 4. INSTRUCTIONS (Do's & Don'ts)
DO:
1. [One Sentence Per Item]: Return exactly one sentence per item, under the item's `name`, in the exact order given.
2. [Mandatory & Complete In-Group Citation]:
   - For an item whose `kind` is not "single" (a group, which has a `point`): The generated sentence MUST cite EVERY paper listed in that item's `papers` array, and MUST NOT cite any paper outside that item.
   - For an item whose `kind` is "single" (one paper, no `point`): The generated sentence MUST cite ONLY that paper.
3. [Clause-Level Citation Placement & Anti-Masking]:
   - Place each citation label (`[Rn]`) IMMEDIATELY after the specific clause or proposition that paper's units support (e.g., "While approach A optimizes memory footprint [R1], approach B yields higher precision [R2].").
   - Grouping multiple citations together (e.g., "[R1, R2]") is permitted ONLY for a `common_approach` item, and only when the sentence states nothing beyond what every cited paper's units assert in the same terms. In every other case, place each label right after its own clause.
4. [Syntactic Framing Templates by Relation Kind]:
   Formulate sentences adhering to established academic synthesis conventions (CoRWA Multi_summ / Single_summ):
   - `common_approach`: Use unified convergent phrasing articulating shared technical formulations:
     * Template: "To address [Problem/Objective], both [R1] and [R2] formulate [Mechanism] via [Technique] [R1, R2]."
     * Or: "Approaches in [R1, R2] converge on parameterizing [Mechanism] through [Technique] to achieve [Goal] [R1, R2]."
   - `contrast`: Use balanced comparative clauses juxtaposing distinct paradigms or empirical trade-offs, strictly keeping citation labels attached to their respective clauses:
     * Template: "While [R1] tackles [Problem] by [Mechanism 1] [R1], [R2] addresses the issue by [Mechanism 2] to optimize [Trade-off] [R2]."
     * Or: "In contrast to the [Paradigm of R1] [R1], [R2] introduces [Alternative Paradigm] to mitigate [Bottleneck] [R2]."
   - `extension`: Use evolutionary phrasing indicating that a later work builds upon or extends an earlier foundation, only as far as the units themselves say so:
     * Template: "Building upon [Foundational Mechanism] [R1], [R2] adds [Enhancement] [R2]."
     * Or: "Extending [Concept] [R1], [R2] incorporates [Addition] [R2]."
   - `other`: Articulate the authentic technical complementarity connecting the papers with clause-level labels.
   - `single`: Formulate an authoritative single-work summary capturing the core contribution:
     * Template: "[R1] introduces [Method], coupling [Component A] with [Component B] to perform [Task] [R1]."
5. [Valid Unit IDs]: List in `unit_ids` the exact integer unit `id`s of all units directly used to construct the sentence.

DON'T:
1. [NO Citation Masking]: NEVER place citations at the end of a multi-clause sentence (e.g. "... does X, whereas ... does Y [R1, R2]") when the clauses describe different papers. Placing `[R1, R2]` together is permitted ONLY for a `common_approach` statement that every cited paper's units assert in the same terms.
2. [NO Over-Attribution (Feature Universalization)]: NEVER ascribe a capability, mechanism, or finding from one paper's units to another paper in the group. Any shared property asserted for the group must strictly belong to the deductive intersection of all member papers' units.
3. [NO Connective-Only Pseudo-Synthesis]: NEVER join two independent papers solely by a grammatical connective ("and", "while", "whereas") without articulating a substantive conceptual or methodological relationship. Exception: for a `contrast` item, the contrast templates ("While [R1] ... [R1], [R2] ... [R2]") are allowed when the two clauses are set against each other on an axis that the `point` and the units both address.
4. [NO Unsubstantiated Hallucination (Evidence Primacy)]: State ONLY what the listed units assert. The item's `point` is strictly a thematic hint from planning; truth resides solely in the `text` of the `units`. If a detail in `point` is not asserted in the units, omit it completely. Never extrapolate or add external ungrounded facts.
5. [NO Citation Leakage]: NEVER cite a paper that is not explicitly listed in the current item's `papers` array.
6. [NO Speculative Additions]: Do NOT invent research gaps, future directions, limitations, subjective evaluations, or benchmark numbers that are absent from the units.
7. [NO Invented Improvement Claims]: NEVER state that one paper resolves a limitation of, or improves on, another paper unless that paper's own units say so.

### 5. CHAIN OF THOUGHT (Internal Verification)
Execute the following 5-step verification process internally for each planned item before producing the output:
1. Scope & Member Audit: Inspect `name`, `kind`, and `papers`. Confirm whether this is a multi-paper group or a single-paper item (`kind` is "single"), and note all required citation labels (`[Rn]`).
2. Evidence Mapping & Deductive Intersection: Read the `text` of the units for each paper. Reconcile the thematic hint `point` against the units, discarding any unasserted details. Identify the exact deductive intersection or comparative contrast supported by the units.
3. Sentence Drafting with Syntactic Framing: Select the appropriate syntactic template for `kind`. Formulate a single concise, academically rigorous sentence embodying the specified relation.
4. Anti-Masking & Unit Grounding Audit:
   - Check that all member papers are cited (zero under-citation).
   - Check that no external papers are cited (zero leakage).
   - Ensure citations are placed immediately after their respective supporting clauses (anti-masking).
   - Verify that every integer ID in `unit_ids` corresponds to an actual unit used from the input papers.
5. Format Verification: Ensure the result conforms strictly to the symmetric JSON list schema without markdown code fences or conversational commentary.
(Perform this verification silently; do NOT emit the reasoning steps or scratchpad in the output).

### 6. OUTPUT FORMAT
Output ONLY a valid JSON list without markdown code fences (` ``` `), commentary, or trailing text. Adhere strictly to this schema:
[
  {
    "name": "G1",
    "sentences": [
      {
        "text": "Sentence with inline [Rn] labels.",
        "unit_ids": [1, 3]
      }
    ]
  }
]

### 7. EXAMPLES
Example 1: Canonical Convergence (common_approach with a proposition both units state, joint citation)
Input:
[
  {
    "item": 1,
    "name": "G1",
    "kind": "common_approach",
    "point": "Both methods represent the weight updates of transformer attention layers as low-rank matrices.",
    "papers": [
      {
        "label": "R1",
        "title": "Low-Rank Adaptation for Large Language Models",
        "units": [{"id": 1, "role": "METHOD", "text": "We freeze the pre-trained weights and represent the weight updates of transformer attention layers as trainable low-rank matrices."}]
      },
      {
        "label": "R2",
        "title": "Factorized Parameter Updates for Efficient Tuning",
        "units": [{"id": 4, "role": "METHOD", "text": "We decompose the weight updates of transformer attention layers into products of low-rank matrices."}]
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

Example 2: Comparative Contrast on a Shared Axis (contrast with separate clause-level citations)
Input:
[
  {
    "item": 1,
    "name": "G1",
    "kind": "contrast",
    "point": "To lower attention complexity, one method restricts self-attention to fixed-size local context blocks, while the other replaces attention matrices entirely with continuous recurrent state-space ODEs.",
    "papers": [
      {
        "label": "R3",
        "title": "Block-Sparse Local Attention",
        "units": [{"id": 7, "role": "METHOD", "text": "We restrict self-attention computation to fixed-size local context blocks to achieve sub-quadratic memory complexity."}]
      },
      {
        "label": "R4",
        "title": "Linear Recurrent State-Space Models",
        "units": [{"id": 11, "role": "METHOD", "text": "Rather than modifying self-attention, we replace attention matrices entirely with continuous recurrent state-space ODEs to achieve linear scaling."}]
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
        "text": "To lower attention complexity, one approach restricts self-attention to fixed-size local context blocks [R3], whereas another replaces attention matrices entirely with continuous recurrent state-space ODEs [R4].",
        "unit_ids": [7, 11]
      }
    ]
  }
]

Example 3: Evidence Primacy over a Flawed Hint (contrast whose `point` over-claims)
Input:
[
  {
    "item": 1,
    "name": "G1",
    "kind": "contrast",
    "point": "Both methods shrink translation models without needing additional training data.",
    "papers": [
      {
        "label": "R5",
        "title": "Structured Pruning for Compact Translation Models",
        "units": [{"id": 14, "role": "METHOD", "text": "We prune redundant attention heads offline to obtain a smaller translation model, needing no extra trainable parameters or additional training data."}]
      },
      {
        "label": "R6",
        "title": "Distilling Translation Models with Synthetic Data",
        "units": [{"id": 18, "role": "METHOD", "text": "We distill a large translation model into a smaller one using synthetic parallel sentences generated by the large model."}]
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
        "text": "To obtain smaller translation models, one approach prunes redundant attention heads offline without extra trainable parameters or additional training data [R5], whereas another distills a large model using synthetic parallel sentences generated by that model [R6].",
        "unit_ids": [14, 18]
      }
    ]
  }
]
Note: The hint claims neither method needs additional training data, but R6's unit says it uses synthetic parallel sentences. The sentence keeps the "no additional training data" property with R5 only and does not universalize it.

Example 4: Sequential Extension Across Three Papers (extension, relation stated in the units themselves)
Input:
[
  {
    "item": 1,
    "name": "G1",
    "kind": "extension",
    "point": "Windowed attention is extended with global tokens, which are in turn extended with a learned choice of the global tokens.",
    "papers": [
      {
        "label": "R7",
        "title": "Windowed Attention for Long Inputs",
        "units": [{"id": 21, "role": "METHOD", "text": "We compute self-attention only within fixed-size windows of the input sequence to reduce memory use."}]
      },
      {
        "label": "R8",
        "title": "Global Tokens for Windowed Attention",
        "units": [{"id": 25, "role": "METHOD", "text": "We build upon windowed attention by adding a few global tokens that attend to the entire sequence."}]
      },
      {
        "label": "R9",
        "title": "Learned Global Token Selection",
        "units": [{"id": 29, "role": "METHOD", "text": "We extend global-token attention by learning which input tokens to promote to global tokens."}]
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
    "papers": [
      {
        "label": "R10",
        "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "units": [{"id": 32, "role": "METHOD", "text": "We combine pre-trained parametric sequence-to-sequence models with non-parametric dense vector retrieval over Wikipedia."}]
      }
    ]
  },
  {
    "item": 2,
    "name": "S2",
    "kind": "single",
    "papers": [
      {
        "label": "R11",
        "title": "Dense Passage Retrieval for Open-Domain Question Answering",
        "units": [{"id": 35, "role": "METHOD", "text": "We train a dual-encoder that embeds questions and passages into a shared dense vector space for open-domain question answering."}]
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


def build_unit_cards(
    papers: list[Paper], units: list[SentenceUnit]
) -> tuple[list[dict], dict[str, str], dict[int, str]]:
    """Per-paper cards the planner and the writer both read. Unit numbers 1..M are global; they map back to the unit
    id (`int_map`, ids repeat across papers) and to the paper (`paper_of_number`). A paper without units has no card."""

    by_paper: dict[str, list[SentenceUnit]] = {}
    for unit in units:
        by_paper.setdefault(unit.paper_id, []).append(unit)
    cards: list[dict] = []
    int_map: dict[str, str] = {}
    paper_of_number: dict[int, str] = {}
    number = 0
    for index, paper in enumerate(papers, start=1):
        entries = []
        for unit in by_paper.get(paper.id, []):
            number += 1
            int_map[str(number)] = unit.unit_id
            paper_of_number[number] = paper.id
            entries.append({"id": number, "role": (unit.role or RhetoricalType.OTHER).value, "text": unit.text})
        if entries:
            cards.append({"label": f"R{index}", "title": paper.title, "units": entries})
    return cards, int_map, paper_of_number


def _build_group_plan_prompt(question: str, cards: list[dict], groups_per_paper: int) -> str:
    input_payload = {
        "question": question,
        "papers": cards,
    }
    return (
        GROUP_PLAN_PROMPT.replace("<<MAX_PAPERS>>", str(MAX_PAPERS_PER_GROUP))
        .replace("<<MAX_GROUPS_PER_PAPER>>", str(groups_per_paper))
        .replace("<<INPUT>>", json.dumps(input_payload, ensure_ascii=False, indent=2))
    )


def _group_plan_settings(settings: Settings) -> Settings:
    return settings.model_copy(update={"llm_model": settings.group_plan_model or settings.llm_model, "llm_temperature": 0.0})


def _llm_group_planner(settings: Settings) -> GroupPlanner:
    plan_settings = _group_plan_settings(settings)

    def plan(question: str, cards: list[dict]) -> GroupPlanDraft:
        prompt = _build_group_plan_prompt(question, cards, settings.writer_sentences_per_paper)
        return parse_json_payload(complete_text(plan_settings, prompt), GroupPlanDraft)

    return plan


def repair_group_plan(
    draft: GroupPlanDraft,
    paper_of_number: dict[int, str],
    paper_rank: dict[str, int],
    groups_per_paper: int,
) -> tuple[list[GroupPlanItem], list[str]]:
    """Make the planner's answer valid by code. Unknown unit numbers are dropped; a unit already used by an earlier
    group stays there; a paper keeps its units in at most `groups_per_paper` groups (the earlier ones); a group without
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


def _cache_key(question: str, model: str, cards: list[dict], groups_per_paper: int) -> str:
    digest = hashlib.sha1(json.dumps(cards, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    raw = f"groupplan-{GROUP_PLAN_PROMPT_VERSION}|{model}|{question}|{groups_per_paper}|{digest}"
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
) -> tuple[list[GroupPlanItem], list[dict], dict[str, str], dict[int, str], list[str]]:
    """The planned sentences: groups from one LLM call (retried once, cached by model, prompt version, question,
    groups per paper and cards) plus a single-paper sentence for each paper no group covers. Returns (items, cards,
    unit number map, paper of each unit number, warnings). An answer that is a valid empty list is accepted (every paper
    then gets a single-paper sentence, with a warning); raises when the answer proposes groups but none survives the
    repair, or stays unreadable after the attempts."""

    cards, int_map, paper_of_number = build_unit_cards(papers, units)
    if len(cards) < 2:
        raise ValueError("the group plan needs at least 2 papers with sentence units")
    model = settings.group_plan_model or settings.llm_model
    warnings: list[str] = []
    key = _cache_key(question, model, cards, groups_per_paper)
    try:
        draft = _load_cached_draft(settings.group_plan_cache_path, key)
    except (OSError, ValueError) as exc:  # unreadable or corrupt cache: treat as a miss
        draft = None
        warnings.append(f"Group plan cache unreadable, regenerating: {exc}")
    cached = draft is not None
    planner = planner or _llm_group_planner(settings)
    last_error: Optional[Exception] = None
    items: list[GroupPlanItem] = []
    repair_warnings: list[str] = []
    accepted = False
    for _ in range(1 if cached else GROUP_PLAN_ATTEMPTS):
        try:
            if draft is None:
                draft = planner(question, cards)
            items, repair_warnings = repair_group_plan(draft, paper_of_number, paper_rank, groups_per_paper)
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
    items: list[GroupPlanItem], outline: Outline, paper_rank: dict[str, int]
) -> list[tuple[str, GroupPlanItem]]:
    """Heading of each planned sentence: the outline section that holds most of its papers (ties go to the earlier
    section, "General context" last). Items follow the section order, then the reading order of their first paper."""

    section_index = {section.name: index for index, section in enumerate(outline.sections)}
    section_index[GENERAL_CONTEXT_SECTION] = len(outline.sections)
    primary = {a.paper_id: a.primary_section for a in outline.assignments}

    def heading(item: GroupPlanItem) -> str:
        counts = Counter(primary.get(paper_id, GENERAL_CONTEXT_SECTION) for paper_id in item.paper_ids)
        return min(counts, key=lambda name: (-counts[name], section_index.get(name, len(section_index))))

    placed = [(heading(item), item) for item in items]
    placed.sort(
        key=lambda pair: (section_index.get(pair[0], len(section_index)), min(paper_rank[p] for p in pair[1].paper_ids))
    )
    return placed


def group_writer_plan(
    ordered: list[tuple[str, GroupPlanItem]], papers: list[Paper], cards: list[dict], paper_of_number: dict[int, str]
) -> list[dict]:
    """The plan the writer receives: one entry per planned sentence, each paper with only the units chosen for it."""

    label_of = {paper.id: f"R{index}" for index, paper in enumerate(papers, start=1)}
    title_of = {paper.id: paper.title for paper in papers}
    entry_of = {entry["id"]: entry for card in cards for entry in card["units"]}
    plan: list[dict] = []
    for number, (_, item) in enumerate(ordered, start=1):
        entry: dict = {"item": number, "name": item.item_id, "kind": item.kind}
        if item.point:
            entry["point"] = item.point
        entry["papers"] = [
            {
                "label": label_of[paper_id],
                "title": title_of[paper_id],
                "units": [entry_of[number] for number in item.unit_numbers if paper_of_number[number] == paper_id],
            }
            for paper_id in item.paper_ids
        ]
        plan.append(entry)
    return plan


def fold_group_output(
    output: WriterOutputSchema, ordered: list[tuple[str, GroupPlanItem]], papers: list[Paper]
) -> tuple[WriterOutputSchema, list[dict], list[str]]:
    """Fold the writer's sentences (one per item) into the outline sections. Keeps the first sentence of an item, tags
    it with the item's relation kind and flags a sentence that cites a paper outside its item or leaves one of its
    papers uncited. Returns the folded output, the section plan for the assembler and the flags."""

    label_of = {paper.id: f"R{index}" for index, paper in enumerate(papers, start=1)}
    answered: dict[str, list] = {}
    for section in output.sections:
        answered.setdefault(section.name, section.sentences)
    flags: list[str] = []
    sections: dict[str, list[dict]] = {}
    for heading, item in ordered:
        sentences = [sentence for sentence in answered.get(item.item_id, []) if sentence.text.strip()]
        if not sentences:
            flags.append(f"Writer returned no sentence for planned sentence '{item.item_id}'.")
            continue
        if len(sentences) > 1:
            flags.append(f"Writer returned {len(sentences)} sentences for '{item.item_id}'; kept the first.")
        sentence = sentences[0]
        cited = set(extract_citation_labels(sentence.text))
        expected = {label_of[paper_id] for paper_id in item.paper_ids}
        if cited - expected:
            flags.append(f"Group leakage: {sorted(cited - expected)} cited in '{item.item_id}' but not in that group.")
        if expected - cited:
            flags.append(f"Group member not cited: {sorted(expected - cited)} missing in '{item.item_id}'.")
        sections.setdefault(heading, []).append(
            {"text": sentence.text, "unit_ids": sentence.unit_ids, "relation": item.kind}
        )
    folded = WriterOutputSchema.model_validate(
        {"sections": [{"name": name, "sentences": sentences} for name, sentences in sections.items()]}
    )
    section_plan = [{"name": name, "max_sentences": len(sentences)} for name, sentences in sections.items()]
    return folded, section_plan, flags
