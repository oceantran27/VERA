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

GROUP_PLAN_PROMPT_VERSION = "v7"
GROUP_WRITER_PROMPT_VERSION = "v3"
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
Example 1: Methodological Convergence with Synonymous Formulations and Benchmark Omission (common_approach)
Input:
{
  "question": "How do parameter-efficient adaptation methods modify transformer representations?",
  "papers": [
    {
      "label": "R1",
      "title": "Low-Rank Adaptation for Pretrained Language Models",
      "units": [
        {"id": 1, "role": "METHOD", "text": "We parameterize weight updates by injecting low-rank decomposition matrices into transformer attention layers."},
        {"id": 2, "role": "RESULT", "text": "LoRA matches full fine-tuning performance on GLUE benchmarks."}
      ]
    },
    {
      "label": "R2",
      "title": "Factorized Parameter Updates for Efficient Tuning",
      "units": [
        {"id": 3, "role": "METHOD", "text": "Our approach decomposes transformer projection weight updates into factorized low-rank matrix products to reduce trainable parameters."}
      ]
    },
    {
      "label": "R3",
      "title": "GLUE Benchmark Evaluation Suite",
      "units": [
        {"id": 4, "role": "OTHER", "text": "We release a multi-task natural language understanding benchmark suite for evaluating neural models."}
      ]
    }
  ]
}
Output:
[
  {
    "kind": "common_approach",
    "point": "Both methods adapt transformer representations by parameterizing weight updates through low-rank matrix factorization.",
    "unit_ids": [1, 3]
  }
]
Note: R1 and R2 converge on the exact same underlying mechanism. Paper R3 is omitted because sharing an evaluation benchmark suite does not constitute a methodological synthesis point.

Example 2: Methodological Contrast and Competing Architectural Paradigms (contrast)
Input:
{
  "question": "How do neural sequence models mitigate quadratic complexity for long-document processing?",
  "papers": [
    {
      "label": "R1",
      "title": "Block-Sparse Local Multi-Head Self-Attention",
      "units": [
        {"id": 5, "role": "METHOD", "text": "We restrict self-attention computation to fixed-size local context blocks to achieve sub-quadratic memory complexity while retaining attention patterns."}
      ]
    },
    {
      "label": "R2",
      "title": "Linear Recurrent State-Space Models for Long Sequences",
      "units": [
        {"id": 6, "role": "METHOD", "text": "Rather than modifying self-attention, we replace attention matrices entirely with continuous recurrent state-space ODEs to achieve linear scaling."}
      ]
    }
  ]
}
Output:
[
  {
    "kind": "contrast",
    "point": "While block-sparse architectures retain attention mechanisms by restricting computations to local context blocks, recurrent state-space models replace attention matrices entirely with linear state equations.",
    "unit_ids": [5, 6]
  }
]
Note: Contrast groups directly juxtapose two competing paradigms addressing the same fundamental challenge without requiring negative or artificial framing.

Example 3: Sequential Extension and Multi-Group Paper Participation (extension & contrast)
Input:
{
  "question": "How do dense retrieval frameworks optimize representation learning and negative sampling?",
  "papers": [
    {
      "label": "R1",
      "title": "Dense Passage Retrieval for Open-Domain QA",
      "units": [
        {"id": 7, "role": "METHOD", "text": "We train dual-encoders using in-batch negative passages mined randomly from the corpus batch."},
        {"id": 8, "role": "RESULT", "text": "Random in-batch negatives cause false negative collisions in dense vector spaces."}
      ]
    },
    {
      "label": "R2",
      "title": "Iterative Hard Negative Mining for Dense Retrieval",
      "units": [
        {"id": 9, "role": "METHOD", "text": "Rather than random in-batch negatives, we mine hard negative passages iteratively using the updated dual-encoder checkpoint."}
      ]
    },
    {
      "label": "R3",
      "title": "Dynamic Cross-Batch Memory Queues for Contrastive Retrieval",
      "units": [
        {"id": 10, "role": "METHOD", "text": "We extend the hard negative sampling framework by maintaining a dynamic cross-batch memory queue of negative embeddings across training steps."}
      ]
    }
  ]
}
Output:
[
  {
    "kind": "contrast",
    "point": "While standard dual-encoders optimize representations using random in-batch negatives, subsequent work mines hard negative passages iteratively to sharpen discriminative boundaries.",
    "unit_ids": [7, 9]
  },
  {
    "kind": "extension",
    "point": "The cross-batch memory queue directly builds upon iterative hard negative mining by caching negative representations across training steps to scale negative sample capacity.",
    "unit_ids": [9, 10]
  }
]
Note: Paper R2 participates in both a contrast group (unit 9 with R1's unit 7) and an extension group (unit 9 with R3's unit 10). A paper may legitimately contribute to multiple groups across different comparative axes.

Example 4: Conflicting Constraints and Anti-Over-Attribution Trap (common_approach)
Input:
{
  "question": "How do neural machine translation systems optimize inference efficiency?",
  "papers": [
    {
      "label": "R1",
      "title": "Offline Knowledge Distillation for Compact Translation",
      "units": [
        {"id": 11, "role": "METHOD", "text": "We distill translation models into shallow student networks offline, requiring no additional memory or external storage during inference."}
      ]
    },
    {
      "label": "R2",
      "title": "Nearest Neighbor Translation with Dynamic Datastores",
      "units": [
        {"id": 12, "role": "METHOD", "text": "We augment translation decoders by querying a massive external kNN vector datastore of bilingual tokens at inference time."}
      ]
    },
    {
      "label": "R3",
      "title": "Structured Weight Pruning for Low-Resource Translation",
      "units": [
        {"id": 13, "role": "METHOD", "text": "We prune redundant attention heads offline to speed up inference without requiring external datastores or hardware caches."}
      ]
    }
  ]
}
Output:
[
  {
    "kind": "common_approach",
    "point": "Both methods improve inference efficiency by compressing model representations offline without requiring external memory or datastore storage.",
    "unit_ids": [11, 13]
  }
]
Note: Paper R2 is explicitly excluded. Claiming that 'all three methods optimize inference efficiency' or joining R1 and R2 with 'while' would constitute an over-attribution error or a connective-only pseudo-synthesis, because R2 fundamentally requires external datastores whereas R1 and R3 specifically avoid them.

Example 5: Complementary Pipeline Components and Honest Omission of Surveys/Engineering Leaves (other)
Input:
{
  "question": "How do speech-to-text models integrate visual cues for multimodal transcription?",
  "papers": [
    {
      "label": "R1",
      "title": "Cross-Modal Attention Fusion for Audio-Visual Speech Recognition",
      "units": [
        {"id": 14, "role": "METHOD", "text": "We design cross-modal multi-head attention layers that dynamically fuse acoustic embeddings with synchronized visual lip-movement representations."}
      ]
    },
    {
      "label": "R2",
      "title": "Temporal Convolutional Front-Ends for Lip Feature Alignment",
      "units": [
        {"id": 15, "role": "METHOD", "text": "We introduce 3D temporal convolutional front-ends to extract and align visual lip motion features prior to fusion."}
      ]
    },
    {
      "label": "R3",
      "title": "Clinical Applications of Assistive Hearing Technology: A Review",
      "units": [
        {"id": 16, "role": "BACKGROUND", "text": "We survey clinical adoption hurdles and patient satisfaction metrics for hearing technologies in geriatric hospital care."}
      ]
    },
    {
      "label": "R4",
      "title": "INT8 Matrix Multiplication Kernel Optimization for CUDA",
      "units": [
        {"id": 17, "role": "METHOD", "text": "We implement low-level assembly routines to optimize INT8 tensor-core matrix multiplication on GPU hardware."}
      ]
    }
  ]
}
Output:
[
  {
    "kind": "other",
    "point": "The temporal convolutional front-end and cross-modal attention fusion act as complementary stages to align visual lip features and fuse them with acoustic speech representations.",
    "unit_ids": [14, 15]
  }
]
Note: R1 and R2 form an authentic 'other' complementary pipeline relation. Papers R3 (a clinical survey) and R4 (a low-level GPU kernel trick) lack matching methodological mechanisms and are honestly omitted from all groups.

### 8. STOP CONDITION
Output ONLY the valid JSON list (an empty list `[]` when no group qualifies) starting with `[` and ending with `]`. Stop generation immediately after the closing `]` bracket. Do not include markdown commentary, explanations, or notes outside the JSON list.

### INPUT
<<INPUT>>
"""

GROUP_WRITER_PROMPT = """### 1. ROLE
You are a Senior Scientific Synthesizer & Meta-Analytic Survey Author specialized in systematic related work composition, comparative multi-document synthesis, and rigorous clause-level evidentiary citation grounding.

### 2. TASK
Write exactly one coherent, scholarly Related Work sentence for each item of the plan provided under INPUT. Each item specifies candidate papers with verified sentence units that must be synthesized and cited.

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
   - Grouping multiple citations together (e.g., "[R1, R2]") is permitted ONLY when both papers' units state the exact same unified proposition.
4. [Syntactic Framing Templates by Relation Kind]:
   Formulate sentences adhering to established academic synthesis conventions (CoRWA Multi_summ / Single_summ):
   - `common_approach`: Use unified convergent phrasing articulating shared technical formulations:
     * Template: "To address [Problem/Objective], both [R1] and [R2] formulate [Mechanism] via [Technique] [R1, R2]."
     * Or: "Approaches in [R1, R2] converge on parameterizing [Mechanism] through [Technique] to achieve [Goal] [R1, R2]."
   - `contrast`: Use balanced comparative clauses juxtaposing distinct paradigms or empirical trade-offs, strictly keeping citation labels attached to their respective clauses:
     * Template: "While [R1] tackles [Problem] by [Mechanism 1] [R1], [R2] addresses the issue by [Mechanism 2] to optimize [Trade-off] [R2]."
     * Or: "In contrast to the [Paradigm of R1] [R1], [R2] introduces [Alternative Paradigm] to mitigate [Bottleneck] [R2]."
   - `extension`: Use evolutionary phrasing indicating that a subsequent work builds upon, specializes, or resolves limitations of an earlier foundation:
     * Template: "Building upon the [Foundational Mechanism] of [R1] [R1], [R2] resolves [Bottleneck] by introducing [Enhancement] [R2]."
     * Or: "Extending [R1]'s formulation of [Concept] [R1], [R2] incorporates [Addition] to improve [Metric] [R2]."
   - `other`: Articulate the authentic technical complementarity connecting the papers with clause-level labels.
   - `single`: Formulate an authoritative single-work summary capturing the core contribution:
     * Template: "[R1] introduces [Method], coupling [Component A] with [Component B] to perform [Task] [R1]."
5. [Valid Unit IDs]: List in `unit_ids` the exact integer unit `id`s of all units directly used to construct the sentence.

DON'T:
1. [NO Citation Masking]: NEVER place citations at the end of a multi-clause sentence (e.g. "... does X, whereas ... does Y [R1, R2]") when the clauses describe different papers. Placing `[R1, R2]` together is permitted ONLY when the statement is a unified proposition jointly asserted by both papers.
2. [NO Over-Attribution (Feature Universalization)]: NEVER ascribe a capability, mechanism, or finding from one paper's units to another paper in the group. Any shared property asserted for the group must strictly belong to the deductive intersection of all member papers' units.
3. [NO Connective-Only Pseudo-Synthesis]: NEVER join two independent papers solely by a grammatical connective ("and", "while", "whereas") without articulating a substantive conceptual or methodological relationship.
4. [NO Unsubstantiated Hallucination (Evidence Primacy)]: State ONLY what the listed units assert. The item's `point` is strictly a thematic hint from planning; truth resides solely in the `text` of the `units`. If a detail in `point` is not asserted in the units, omit it completely. Never extrapolate or add external ungrounded facts.
5. [NO Citation Leakage]: NEVER cite a paper that is not explicitly listed in the current item's `papers` array.
6. [NO Speculative Additions]: Do NOT invent research gaps, future directions, limitations, subjective evaluations, or benchmark numbers that are absent from the units.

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
Example 1: Canonical Convergence (common_approach with unified proposition and joint citation)
Input:
[
  {
    "item": 1,
    "name": "G1",
    "kind": "common_approach",
    "point": "Both methods parameterize transformer weight updates using low-rank matrix decomposition.",
    "papers": [
      {
        "label": "R1",
        "title": "Low-Rank Adaptation for Large Language Models",
        "units": [{"id": 1, "role": "METHOD", "text": "We freeze pre-trained weights and inject trainable low-rank decomposition matrices into transformer attention layers."}]
      },
      {
        "label": "R2",
        "title": "Factorized Parameter Updates for Efficient Tuning",
        "units": [{"id": 4, "role": "METHOD", "text": "Our approach decomposes transformer projection weight updates into factorized low-rank matrix products."}]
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
        "text": "To achieve parameter-efficient adaptation, both approaches parameterize transformer projection updates through low-rank matrix decomposition [R1, R2].",
        "unit_ids": [1, 4]
      }
    ]
  }
]

Example 2: Comparative Contrast & Anti-Masking (contrast with separate clause-level citations)
Input:
[
  {
    "item": 2,
    "name": "G2",
    "kind": "contrast",
    "point": "Local window attention contrasts with recurrent state-space models for long sequence modeling.",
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
    "name": "G2",
    "sentences": [
      {
        "text": "While block-sparse attention restricts computation to local context windows to achieve sub-quadratic complexity [R3], recurrent state-space models replace attention matrices entirely with continuous dynamical ODEs for linear scaling [R4].",
        "unit_ids": [7, 11]
      }
    ]
  }
]

Example 3: Anti-Over-Attribution Trap & Evidence Primacy (contrast with divergent properties and flawed hint)
Input:
[
  {
    "item": 3,
    "name": "G3",
    "kind": "contrast",
    "point": "Both methods optimize language models without requiring additional parameters or external data.",
    "papers": [
      {
        "label": "R5",
        "title": "Structured Magnitude Pruning for Efficient Transformers",
        "units": [{"id": 14, "role": "METHOD", "text": "We introduce unstructured magnitude-based weight pruning, compressing model representations offline without requiring extra trainable parameters."}]
      },
      {
        "label": "R6",
        "title": "Retrieval-Augmented Neural Translation",
        "units": [{"id": 18, "role": "METHOD", "text": "Our framework performs real-time retrieval over external open-domain text corpora to augment generation accuracy."}]
      }
    ]
  }
]
Output:
[
  {
    "name": "G3",
    "sentences": [
      {
        "text": "While magnitude pruning compresses model representations offline without introducing additional parameters [R5], retrieval augmentation enhances generation accuracy by querying external document corpora at inference time [R6].",
        "unit_ids": [14, 18]
      }
    ]
  }
]
Note: Although the suggested point incorrectly claimed neither method uses external data, R6 explicitly utilizes external text corpora. The sentence adheres strictly to the factual units, refusing to universalize the 'no external data' property.

Example 4: Sequential Evolution Across Three Papers (extension with 3 papers and complete citation)
Input:
[
  {
    "item": 4,
    "name": "G4",
    "kind": "extension",
    "point": "Evolutionary scaling of exact attention from quadratic self-attention to SRAM tiling and optimized thread partitioning.",
    "papers": [
      {
        "label": "R7",
        "title": "Attention Is All You Need",
        "units": [{"id": 21, "role": "METHOD", "text": "We formulate multi-head self-attention, which exhibits quadratic memory and compute complexity with respect to sequence length."}]
      },
      {
        "label": "R8",
        "title": "FlashAttention: Fast and Memory-Efficient Exact Attention",
        "units": [{"id": 25, "role": "METHOD", "text": "We propose FlashAttention, an exact attention algorithm that tiles computation across GPU SRAM to overcome memory bandwidth bottlenecks."}]
      },
      {
        "label": "R9",
        "title": "FlashAttention-2: Faster Attention with Better Work Partitioning",
        "units": [{"id": 29, "role": "METHOD", "text": "FlashAttention-2 builds upon FlashAttention by reordering thread-block work partitioning and reducing non-matmul floating-point operations."}]
      }
    ]
  }
]
Output:
[
  {
    "name": "G4",
    "sentences": [
      {
        "text": "Originating from the quadratic self-attention formulation of the standard Transformer [R7], FlashAttention eliminates GPU memory bandwidth bottlenecks via SRAM tiling [R8], which FlashAttention-2 further accelerates by reordering thread-block work partitioning [R9].",
        "unit_ids": [21, 25, 29]
      }
    ]
  }
]
Note: Synthesizes all three papers across sequential evolutionary stages, citing all members [R7], [R8], and [R9] with complete coverage.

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
        "text": "Retrieval-Augmented Generation couples pre-trained sequence-to-sequence generators with non-parametric dense vector retrieval over external knowledge corpora [R10].",
        "unit_ids": [32]
      }
    ]
  },
  {
    "name": "S2",
    "sentences": [
      {
        "text": "Dense Passage Retrieval trains a dual-encoder that embeds questions and passages into a shared dense vector space for open-domain question answering [R11].",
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
