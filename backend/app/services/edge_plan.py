from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Callable, Optional

from app.config import Settings
from app.llm import complete_text, parse_json_payload
from app.models import EdgesDraft, GroupPlanDraft, GroupPlanItemDraft, Outline, Paper, PlanEdge
from app.services.group_plan import GENERAL_CONTEXT_HEADING, MAX_PAPERS_PER_GROUP, _group_plan_settings

# Cluster-scoped relation edges for P3 EdgeAgent. One LLM call per outline
# section (a cluster of the paper-similarity graph) returns edges between its papers; code validates them and turns the
# connected papers into the groups of the group-plan writer. The model returns paper labels, unit numbers and a relation
# name only, so no model text is ever cited. DRAFT prompt: the author tunes it before any paid run; bump the version
# when it changes (it invalidates the cache).
EDGE_PLAN_PROMPT_VERSION = "v2"  # v1 hand-read: 55% supported or partial; v2 adds `shared_point` and tightens `contrasts`
EDGE_PLAN_ATTEMPTS = 2  # the first answer plus one repeat when the answer is not readable JSON
EDGE_MAX_PER_PAPER = 2  # edges kept per cluster = this x the papers of the cluster (unsourced heuristic)

# Relation name -> the kind a planned group carries (`GROUP_PLAN_KINDS`); the dict order is the order of the groups.
EDGE_KIND = {
    "same_approach": "common_approach",
    "shared_point": "same_problem",
    "builds_on": "extension",
    "contrasts": "contrast",
}
# The writer needs a non-empty `point`; an edge carries none, so a group gets a generic hint without any content claim
# (the writer treats `point` as a hint and states only what the units assert).
EDGE_POINT = {
    "same_approach": "The papers take a common approach.",
    "shared_point": "The papers make the same point.",
    "builds_on": "A later work extends an earlier one.",
    "contrasts": "The papers differ in approach or findings.",
}

EdgeExtractor = Callable[[str], EdgesDraft]  # finished prompt -> parsed answer; synchronous

# Modes of the P3 step (`Settings.edge_mode`). "v2" is the four-relation baseline above and stays the default. The two
# five-label modes share one prompt text (the relations below); only the OUTPUT FORMAT and the answers of the examples
# differ: "5l-a" asks for the evidence sentence of each end, "5l-b" asks for the relation only and the group then gets
# every sentence of its papers (the writer chooses its `unit_ids`).
EDGE_MODES = ("v2", "5l-a", "5l-b")
EDGE_PROMPT_VERSIONS = {"v2": EDGE_PLAN_PROMPT_VERSION, "5l-a": "5l-a", "5l-b": "5l-b"}
# Five-label relation -> writer kind, in priority order (a pair keeps the first relation that applies: conflict >
# builds_on > support > alternative). `alternative` reuses the `same_problem` kind until the writer has its own sentence
# pattern for it (author's decision).
EDGE_KIND_5L = {
    "conflict": "contrast",
    "builds_on": "extension",
    "support": "common_approach",
    "alternative": "same_problem",
}
EDGE_POINT_5L = {
    "conflict": "One paper challenges or contradicts the other.",
    "builds_on": "A later work extends an earlier one.",
    "support": "The papers share the same specific idea, finding or limitation.",
    "alternative": "The papers take different approaches to the same problem.",
}
EDGE_PAIR_RELATIONS_5L = ("conflict", "builds_on")  # not transitive: every edge is its own group of two papers
EDGE_MAX_GROUP_5L = {"alternative": 6}  # papers in one group; the other relations use MAX_PAPERS_PER_GROUP


def edge_prompt_version(mode: str) -> str:
    return EDGE_PROMPT_VERSIONS[mode]

EDGE_PLAN_PROMPT = """### 1. ROLE
You are a Senior Academic Literature Analyst who finds the relations between the papers that one paragraph of a related-work section discusses.

### 2. TASK
Given a research question, the topic of one paragraph and the papers of that paragraph, return the pairs of papers that stand in a clear relation to each other, with the abstract sentence of each paper that shows the relation. A later step writes ONE sentence about each related pair that cites both papers, so a pair is only worth returning when its two sentences together support such a sentence.

### 3. CONTEXT
- Input: the research question, the paragraph topic and a JSON list of papers under INPUT. Each paper has a "label" (for example "R3"), a "title", a "year" and "sentences": numbered sentences taken verbatim from its abstract.
- The papers were grouped by an algorithm because their abstracts are similar. Similar abstracts do NOT mean that two papers are related in the sense below, so most pairs have no relation and must not be returned.
- You never rewrite, merge or judge a sentence. You only point to sentences by their number.

### 4. INSTRUCTIONS (Do's & Don'ts)
RELATIONS (the only values of "relation"):
- "same_approach": both sentences describe the same method family, the same key idea or the same assumption, so that ONE sentence can state what both do ("A and B both use ...").
- "shared_point": both sentences make the SAME statement: the same problem or limitation of earlier work, the same finding, or the same motivation, so that ONE sentence can state it for both ("A and B both note that ..."). The statement must be present in BOTH sentences, not only the same topic.
- "builds_on": paper "a" (the later paper) extends, improves or adapts the method of paper "b", and the sentence of "a" says so or describes that change. "a" must not be older than "b". Working on the same task is not enough.
- "contrasts": the two sentences themselves state DIFFERENT methods, assumptions or findings for the same problem, so that ONE sentence can say "A does X, whereas B does Y". Each sentence must state its own side. Two papers that agree are not a contrast (use "shared_point"), and two papers on the same problem whose sentences state no difference are not a contrast.

DO'S:
1. [Evidence Sentences]: For each pair give "a_sentence" and "b_sentence": the number of one sentence of paper "a" and one sentence of paper "b" that, read together, show the relation. A sentence number belongs to exactly one paper.
2. [Strong Pairs Only]: Return a pair only when both sentences state the relation themselves. When you hesitate, leave the pair out.
3. [Empty Is Normal]: Most pairs of papers in a paragraph have no relation, and a paragraph with no related pair gets an empty list. Do not look for pairs to fill a quota.
4. [One Relation per Pair]: A pair of papers appears at most once. Choose the relation that the two sentences support best.
5. [Few Edges]: Return at most <<MAX_EDGES>> pairs, the strongest ones first.

DON'TS:
1. [NO Shared Topic Only]: NEVER return a pair only because both papers study the same task, use the same dataset, mention the same baseline or have different aims in the same field.
2. [NO Outside Knowledge]: NEVER use what you know about the papers beyond the sentences shown.
3. [NO Invented Numbers]: Use only the labels and sentence numbers shown, verbatim.
4. [NO Self Pairs]: "a" and "b" are different papers, and each sentence belongs to the paper it is given for.

### 5. CHAIN OF THOUGHT (CoT Reasoning)
Reason silently in these steps and do NOT write the reasoning in the output:
1. For each paper, find the sentences that state its method, finding or claim.
2. For each pair of papers, check whether two such sentences stand in one of the four relations by what they say, not by their topic.
3. Keep only the pairs where both sentences are needed to state the relation; choose the relation and the two sentence numbers.
4. Check the cap on pairs, that no pair appears twice and that every label and number is one shown.

### 6. OUTPUT FORMAT
Output exactly ONE valid JSON object with this schema:
{
  "edges": [
    {"a": "<label>", "b": "<label>", "relation": "same_approach" | "shared_point" | "builds_on" | "contrasts", "a_sentence": <number>, "b_sentence": <number>}
  ]
}

### 7. EXAMPLES
Example 1: Four papers
Question: How do parameter-efficient methods adapt large language models?
Topic: Low-Rank Weight Updates - How are weight updates parameterized as low-rank matrices, and what do they save?
Papers:
[
  {"label": "R1", "title": "Low-Rank Adaptation of Large Language Models", "year": 2021, "sentences": [
    {"id": 1, "text": "We freeze the pre-trained weights and inject trainable low-rank matrices into attention layers."},
    {"id": 2, "text": "This reduces the number of trainable parameters by a factor of 10,000."}]},
  {"label": "R2", "title": "Quantized Low-Rank Finetuning of Large Models", "year": 2023, "sentences": [
    {"id": 3, "text": "We quantize the frozen model to four bits and train low-rank matrices on top of it."},
    {"id": 4, "text": "Our method fine-tunes a 65B model on a single GPU."}]},
  {"label": "R3", "title": "Low-Rank Structure in Vision Transformers", "year": 2022, "sentences": [
    {"id": 5, "text": "We show that the attention weights of vision transformers have low rank."},
    {"id": 6, "text": "We compress them with a fixed truncated decomposition after training."}]},
  {"label": "R4", "title": "Full Fine-Tuning Scales", "year": 2020, "sentences": [
    {"id": 7, "text": "We update all parameters of the model on each downstream task."},
    {"id": 8, "text": "Larger models give higher accuracy on all tasks."}]}
]
Answer:
{
  "edges": [
    {"a": "R2", "b": "R1", "relation": "builds_on", "a_sentence": 3, "b_sentence": 1},
    {"a": "R1", "b": "R4", "relation": "contrasts", "a_sentence": 1, "b_sentence": 7}
  ]
}
Note: R2 trains low-rank matrices on a frozen model, as R1 does, and adds quantization, so it builds on R1 (R2 is the later paper). R1 and R4 contrast: one freezes the weights, the other updates all of them. R3 shares only the words "low rank" with R1 and R2 (it compresses after training), so it has no edge.

Example 2: Three papers, one shared point
Question: How can the annotation cost of object detection be reduced?
Topic: Training Without Manual Labels - How do methods train detectors without hand-labelled boxes?
Papers:
[
  {"label": "R5", "title": "Synthesizing Training Data for Indoor Detection", "year": 2018, "sentences": [
    {"id": 11, "text": "Manual annotation of bounding boxes is prohibitively expensive for large datasets."},
    {"id": 12, "text": "We render composite images of known objects on real backgrounds."}]},
  {"label": "R6", "title": "Self-Supervised Detection with Physics Simulation", "year": 2019, "sentences": [
    {"id": 13, "text": "Labeling objects for detection requires a large amount of manual effort."},
    {"id": 14, "text": "A robot interacts with objects and labels them from a physics simulation."}]},
  {"label": "R7", "title": "A Localization Loss for Detectors", "year": 2017, "sentences": [
    {"id": 15, "text": "We propose a new loss that improves the localization accuracy of detectors."},
    {"id": 16, "text": "It adds 2 points of mean average precision on COCO."}]}
]
Answer:
{
  "edges": [
    {"a": "R5", "b": "R6", "relation": "shared_point", "a_sentence": 11, "b_sentence": 13}
  ]
}
Note: Sentences 11 and 13 make the same point (labeling is costly), so the pair is a "shared_point". It is not a "contrasts": no sentence states how the two solutions differ. R7 studies detection too but states no shared point, so it has no edge.

Example 3: No related pair
Question: How do language models handle long inputs?
Topic: Long-Context Models - How do models extend the context window?
Papers:
[
  {"label": "R8", "title": "Sparse Attention for Long Sequences", "year": 2020, "sentences": [
    {"id": 21, "text": "We restrict each token to attend to a fixed local window plus a few global tokens."}]},
  {"label": "R9", "title": "A Benchmark of Reading Comprehension", "year": 2021, "sentences": [
    {"id": 22, "text": "We release a dataset of questions over long narratives."}]}
]
Answer:
{
  "edges": []
}
Note: Both papers concern long inputs, but their sentences state neither a common idea, a shared point, an extension nor a difference.

### 8. STOP CONDITION
Output only the single JSON object starting with "{" and ending with "}". Stop immediately after the closing brace. Do not include markdown commentary, notes or explanations outside the JSON object.

### INPUT
Question: <<QUESTION>>
Topic: <<TOPIC>>
Papers:
<<PAPERS>>
"""


OUTPUT_FORMAT_5L_A = """Also give for each pair "a_sentence" and "b_sentence": the number of one sentence of paper "a" and one sentence of paper "b" that best show the relation. A sentence number belongs to exactly one paper. For "alternative" give the sentence in which each paper states its own approach.
Output exactly ONE valid JSON object with this schema:
{
  "edges": [
    {"a": "<label>", "b": "<label>", "relation": "conflict" | "builds_on" | "support" | "alternative", "a_sentence": <number>, "b_sentence": <number>}
  ]
}"""
OUTPUT_FORMAT_5L_B = """Output exactly ONE valid JSON object with this schema:
{
  "edges": [
    {"a": "<label>", "b": "<label>", "relation": "conflict" | "builds_on" | "support" | "alternative"}
  ]
}"""
_EVIDENCE_FIELDS = re.compile(r', "a_sentence": \d+, "b_sentence": \d+')  # strips the evidence of the example answers for 5l-b

# Five-label prompt (author's draft `data/p3_prompt_draft.md`, approved 2026-11-14). The examples are constructed, like
# those of v2, and must not share a topic with the papers of the hand-labelled pair sample (`scripts/sample_pairs.py`).
EDGE_PLAN_PROMPT_5L = """### 1. ROLE
You are a Senior Academic Literature Analyst who finds the relations between the papers that one paragraph of a related-work section discusses.

### 2. TASK
Given a research question, the topic of one paragraph and the papers of that paragraph, return the pairs of papers that stand in a clear relation to each other, and name the relation. A later step writes sentences about the related papers and cites them, so return a pair only when a sentence about it can be fully backed by the two abstracts.

### 3. CONTEXT
- Input: the research question, the paragraph topic and a JSON list of papers under INPUT. Each paper has a "label" (for example "R3"), a "title", a "year" and "sentences": numbered sentences taken verbatim from its abstract.
- The papers were grouped by an algorithm because their abstracts are similar. Similar abstracts do NOT mean that two papers are related in the sense below, so many pairs have no relation and must not be returned.
- You may use your general knowledge of the field to UNDERSTAND the abstracts: what a term, method or task means, which methods belong to one family, whether two papers address the same problem. You may not use it to ADD facts: never state a relation that the abstracts contradict, and never infer one from citation links, reputation or what you remember about the papers beyond what their abstracts say.
- You never rewrite or merge sentences.

### 4. INSTRUCTIONS (Do's & Don'ts)
GATE (applies to every relation): the two papers must address the same problem or serve the same goal. If not, return no pair.

RELATIONS (the only values of "relation"):
- "conflict": one paper challenges, contradicts or weakens what the other paper claims, does or uses. This includes opposite findings, a paper that points out a limitation of the approach the other paper takes, and a paper that states it outperforms or corrects the other paper's approach. Merely doing things differently is NOT a conflict. Test: "A reports X, but B shows or argues the opposite, or a problem with it."
- "builds_on": paper "a" (the later paper) extends, improves or adapts the method, idea or data of paper "b". "a" must not be older than "b". Working on the same task is not enough. Test: "A extends, adapts or improves on B by ...".
- "support": the two papers share the SAME SPECIFIC idea: the same method idea, the same finding, the same assumption or the same stated limitation, so that ONE specific sentence is true for both. Studying the same task, or both proposing "a method for task T", is NOT a specific idea. Test: "A and B both ...".
- "alternative": the two papers address the same problem or goal and each takes its OWN, different approach (architecture, component, strategy or setting). They can be listed as branches under one common umbrella. Neither paper needs to criticise or build on the other. Test: "T is approached by X (A), by Y (B) and by Z (C)."

HOW TO DECIDE (in this order; a pair gets ONE relation, the first that applies):
1. Same problem or goal? If not, no pair.
2. Does one paper challenge or contradict the other? Then "conflict".
3. Does the later paper extend, improve or adapt the earlier one? Then "builds_on".
4. Do both share the same specific idea, finding, assumption or limitation? Then "support".
5. Does each take its own different approach to the same problem, so that they can be listed as branches of one umbrella? Then "alternative".
6. Otherwise no pair.

DO'S:
1. [Alternative Families]: Papers that are branches of the same umbrella form one family. Return enough "alternative" pairs to connect the papers of a family (for a family of n papers, n-1 pairs forming a chain or a star are enough). Every paper of the family must fit the same umbrella.
2. [Priority]: A pair appears at most once, with the first relation of HOW TO DECIDE that applies. A paper may take part in pairs of different relations.
3. [Empty Is Normal]: A paragraph with no related pair gets an empty list. Do not look for pairs to fill a quota.
4. [Few Edges]: Return at most <<MAX_EDGES>> pairs, the strongest first.

DON'TS:
1. [NO Shared Topic Only]: NEVER return a pair only because both papers study the same task, use the same dataset or mention the same baseline. That is the gate, not a relation.
2. [NO Invented Lineage]: NEVER return "builds_on" or "conflict" unless the abstracts themselves, read with your background knowledge, make the extension or the disagreement clear.
3. [NO Invented Labels]: Use only the labels shown, verbatim. "a" and "b" are different papers.

### 5. CHAIN OF THOUGHT (CoT Reasoning)
Reason silently in these steps and do NOT write the reasoning in the output:
1. For each paper, work out what problem it addresses and what approach, finding or claim it states.
2. Group the papers by problem. Pairs from different groups get no relation.
3. For each pair in a group, apply HOW TO DECIDE in order and stop at the first relation that applies.
4. For "alternative", identify the umbrella and the papers that are its branches; connect them.
5. Check the cap, that no pair repeats and that every label is one shown.

### 6. OUTPUT FORMAT
<<OUTPUT_FORMAT>>

### 7. EXAMPLES
Example 1: Four papers
Question: How do parameter-efficient methods adapt large language models?
Topic: Low-Rank Weight Updates - How are weight updates parameterized as low-rank matrices, and what do they save?
Papers:
[
  {"label": "R1", "title": "Low-Rank Adaptation of Large Language Models", "year": 2021, "sentences": [
    {"id": 1, "text": "We freeze the pre-trained weights and inject trainable low-rank matrices into attention layers."},
    {"id": 2, "text": "This reduces the number of trainable parameters by a factor of 10,000."}]},
  {"label": "R2", "title": "Quantized Low-Rank Finetuning of Large Models", "year": 2023, "sentences": [
    {"id": 3, "text": "We quantize the frozen model to four bits and train low-rank matrices on top of it."},
    {"id": 4, "text": "Our method fine-tunes a 65B model on a single GPU."}]},
  {"label": "R3", "title": "Low-Rank Structure in Vision Transformers", "year": 2022, "sentences": [
    {"id": 5, "text": "We show that the attention weights of vision transformers have low rank."},
    {"id": 6, "text": "We compress them with a fixed truncated decomposition after training."}]},
  {"label": "R4", "title": "Full Fine-Tuning Scales", "year": 2020, "sentences": [
    {"id": 7, "text": "We update all parameters of the model on each downstream task."},
    {"id": 8, "text": "Larger models give higher accuracy on all tasks."}]}
]
Answer:
{
  "edges": [
    {"a": "R2", "b": "R1", "relation": "builds_on", "a_sentence": 3, "b_sentence": 1},
    {"a": "R1", "b": "R4", "relation": "alternative", "a_sentence": 1, "b_sentence": 7}
  ]
}
Note: R2 trains low-rank matrices on a frozen model, as R1 does, and adds quantization, so it builds on R1 (R2 is the later paper). R1 and R4 adapt the same models to downstream tasks in different ways (freezing the weights and adding low-rank matrices against updating all of them); neither criticises the other, so they are alternatives, not a conflict. R3 shares only the words "low rank" and studies a different problem (compressing after training), so it has no edge.

Example 2: Three papers, one shared limitation
Question: How can the annotation cost of object detection be reduced?
Topic: Training Without Manual Labels - How do methods train detectors without hand-labelled boxes?
Papers:
[
  {"label": "R5", "title": "Synthesizing Training Data for Indoor Detection", "year": 2018, "sentences": [
    {"id": 11, "text": "Manual annotation of bounding boxes is prohibitively expensive for large datasets."},
    {"id": 12, "text": "We render composite images of known objects on real backgrounds."}]},
  {"label": "R6", "title": "Self-Supervised Detection with Physics Simulation", "year": 2019, "sentences": [
    {"id": 13, "text": "Labeling objects for detection requires a large amount of manual effort."},
    {"id": 14, "text": "A robot interacts with objects and labels them from a physics simulation."}]},
  {"label": "R7", "title": "A Localization Loss for Detectors", "year": 2017, "sentences": [
    {"id": 15, "text": "We propose a new loss that improves the localization accuracy of detectors."},
    {"id": 16, "text": "It adds 2 points of mean average precision on COCO."}]}
]
Answer:
{
  "edges": [
    {"a": "R5", "b": "R6", "relation": "support", "a_sentence": 11, "b_sentence": 13}
  ]
}
Note: both papers state the same limitation (labeling is costly), so one sentence is true for both, which makes the pair a "support". R7 studies detection but states no shared idea and addresses a different problem (a loss), so it has no edge.

Example 3: An alternative family of three
Question: How can the cost of attention be reduced for long inputs?
Topic: Efficient Attention - Which routes reduce the cost of self-attention?
Papers:
[
  {"label": "R8", "title": "Local Window Attention", "year": 2020, "sentences": [
    {"id": 21, "text": "We reduce the cost of self-attention by restricting each token to a fixed local window."},
    {"id": 22, "text": "Tokens outside the window are ignored."}]},
  {"label": "R9", "title": "Low-Rank Attention", "year": 2020, "sentences": [
    {"id": 23, "text": "We approximate the attention matrix with a low-rank projection to reduce its cost."},
    {"id": 24, "text": "The projection size is fixed in advance."}]},
  {"label": "R10", "title": "Kernelized Attention", "year": 2021, "sentences": [
    {"id": 25, "text": "We replace the softmax with a kernel feature map so that attention is computed in linear time."},
    {"id": 26, "text": "This lets the model process much longer inputs."}]}
]
Answer:
{
  "edges": [
    {"a": "R8", "b": "R9", "relation": "alternative", "a_sentence": 21, "b_sentence": 23},
    {"a": "R9", "b": "R10", "relation": "alternative", "a_sentence": 23, "b_sentence": 25}
  ]
}
Note: the umbrella is reducing the cost of attention; each paper takes its own route (a local window, a low-rank projection, a kernel feature map). Two pairs connect the family of three.

Example 4: Two papers in conflict
Question: Does more pre-training data make models more robust?
Topic: Pre-training Data and Robustness - How does the amount of pre-training data affect robustness?
Papers:
[
  {"label": "R11", "title": "Pre-training Data Scale and Robustness", "year": 2019, "sentences": [
    {"id": 31, "text": "We study how the amount of pre-training data affects robustness."},
    {"id": 32, "text": "More pre-training data consistently improves robustness to distribution shift."}]},
  {"label": "R12", "title": "Scale Is Not Enough for Robustness", "year": 2021, "sentences": [
    {"id": 33, "text": "We revisit the effect of pre-training scale on robustness."},
    {"id": 34, "text": "Larger pre-training sets do not improve robustness to distribution shift."}]}
]
Answer:
{
  "edges": [
    {"a": "R11", "b": "R12", "relation": "conflict", "a_sentence": 32, "b_sentence": 34}
  ]
}
Note: the two papers report opposite findings on the same question, so the pair is a "conflict".

Example 5: No related pair
Question: How do language models handle long inputs?
Topic: Long-Context Models - How do models extend the context window?
Papers:
[
  {"label": "R13", "title": "Sparse Attention for Long Sequences", "year": 2020, "sentences": [
    {"id": 41, "text": "We restrict each token to attend to a fixed local window plus a few global tokens."}]},
  {"label": "R14", "title": "A Benchmark of Reading Comprehension", "year": 2021, "sentences": [
    {"id": 42, "text": "We release a dataset of questions over long narratives."}]}
]
Answer:
{
  "edges": []
}
Note: both papers concern long inputs, but one proposes a model and the other a dataset; they do not address the same problem.

### 8. STOP CONDITION
Output only the single JSON object starting with "{" and ending with "}". Stop immediately after the closing brace. Do not include markdown commentary, notes or explanations outside the JSON object.

### INPUT
Question: <<QUESTION>>
Topic: <<TOPIC>>
Papers:
<<PAPERS>>
"""


def build_edge_cards(cluster_cards: list[dict]) -> list[dict]:
    """The edge input of one cluster from the unit cards of its papers: label, title, year and the numbered sentences.
    Planner hints of the unit cards (roles, concepts, section) are left out."""

    cards: list[dict] = []
    for card in cluster_cards:
        entry: dict = {"label": card["label"], "title": card["title"]}
        if card.get("year") is not None:
            entry["year"] = card["year"]
        entry["sentences"] = [{"id": unit["id"], "text": unit["text"]} for unit in card["units"]]
        cards.append(entry)
    return cards


def render_edge_prompt(question: str, topic: str, cards: list[dict], max_edges: int, mode: str = "v2") -> str:
    if mode != "v2":
        # One prompt text for both five-label modes: only the output format and the example answers differ.
        template = EDGE_PLAN_PROMPT_5L
        if mode == "5l-a":
            template = template.replace("<<OUTPUT_FORMAT>>", OUTPUT_FORMAT_5L_A)
        else:
            template = _EVIDENCE_FIELDS.sub("", template).replace("<<OUTPUT_FORMAT>>", OUTPUT_FORMAT_5L_B)
    else:
        template = EDGE_PLAN_PROMPT
    return (
        template.replace("<<MAX_EDGES>>", str(max_edges))
        .replace("<<QUESTION>>", question)
        .replace("<<TOPIC>>", topic)
        .replace("<<PAPERS>>", json.dumps(cards, ensure_ascii=False, indent=2))
    )


def validate_edges(
    draft: EdgesDraft,
    paper_of_label: dict[str, str],
    owner_of_number: dict[int, str],
    years: dict[str, Optional[int]],
    max_edges: int,
    mode: str = "v2",
) -> tuple[list[PlanEdge], list[str]]:
    """Keep the edges of a cluster that hold up; every other edge is dropped with a warning (`none` silently).
    `paper_of_label` holds the labels of THIS cluster only. An edge stays when: its relation is one of `EDGE_KIND`
    (`EDGE_KIND_5L` in the five-label modes); both labels are papers of the cluster and differ; each sentence number
    exists and belongs to its paper (not asked in `5l-b`, where the edge keeps no unit); a `builds_on` edge does not
    point to a later paper; the pair has not been given before (in `v2` the first relation wins; in the five-label
    modes the relation of highest priority wins). Papers of a symmetric relation are put in label order; the edges
    beyond `max_edges` are dropped."""

    kinds = EDGE_KIND if mode == "v2" else EDGE_KIND_5L
    priority = {relation: rank for rank, relation in enumerate(kinds)}
    needs_evidence = mode != "5l-b"
    label_rank = {label: position for position, label in enumerate(paper_of_label)}
    warnings: list[str] = []
    kept: list[PlanEdge] = []
    seen: dict[frozenset[str], int] = {}  # pair -> position in `kept`
    for position, raw in enumerate(draft.edges, start=1):
        relation = raw.relation.strip().lower().replace(" ", "_")
        if relation == "none":
            continue
        if relation not in kinds:
            warnings.append(f"Edge {position}: unknown relation '{raw.relation}'; dropped.")
            continue
        a_label, b_label = raw.a.strip().upper(), raw.b.strip().upper()
        if a_label not in paper_of_label or b_label not in paper_of_label:
            warnings.append(f"Edge {position}: label {a_label} or {b_label} is not a paper of the cluster; dropped.")
            continue
        if a_label == b_label:
            warnings.append(f"Edge {position}: both ends are {a_label}; dropped.")
            continue
        a_paper, b_paper = paper_of_label[a_label], paper_of_label[b_label]
        a_unit: Optional[int] = None
        b_unit: Optional[int] = None
        if needs_evidence:
            if owner_of_number.get(raw.a_sentence) != a_paper or owner_of_number.get(raw.b_sentence) != b_paper:
                warnings.append(f"Edge {position}: a sentence number is unknown or not from its paper; dropped.")
                continue
            a_unit, b_unit = raw.a_sentence, raw.b_sentence
        if relation == "builds_on":
            if years.get(a_paper) is not None and years.get(b_paper) is not None and years[a_paper] < years[b_paper]:
                warnings.append(f"Edge {position}: builds_on points to a later paper; dropped.")
                continue
        elif label_rank[a_label] > label_rank[b_label]:
            a_paper, b_paper, a_unit, b_unit = b_paper, a_paper, b_unit, a_unit
        pair = frozenset((a_paper, b_paper))
        edge = PlanEdge(a_paper_id=a_paper, b_paper_id=b_paper, relation=relation, a_unit=a_unit, b_unit=b_unit)
        if pair in seen:
            earlier = seen[pair]
            if mode != "v2" and priority[relation] < priority[kept[earlier].relation]:
                warnings.append(f"Edge {position}: the pair was given as {kept[earlier].relation}; replaced by {relation} (higher priority).")
                kept[earlier] = edge
            else:
                warnings.append(f"Edge {position}: the pair was already given; dropped.")
            continue
        seen[pair] = len(kept)
        kept.append(edge)
    if len(kept) > max_edges:
        warnings.append(f"The answer has {len(kept)} valid edges; kept the first {max_edges}.")
        kept = kept[:max_edges]
    return kept, warnings


def _five_label_groups(
    edges: list[PlanEdge], max_papers: int, units_of_paper: Optional[dict[str, list[int]]]
) -> tuple[GroupPlanDraft, list[str]]:
    """Groups of the five-label modes, in priority order. `support` and `alternative` join papers connected by edges of
    that relation (union-find; a group never passes `EDGE_MAX_GROUP_5L` or `max_papers` papers, the edge that would is
    skipped); `conflict` and `builds_on` are not transitive, so each edge is its own group of two papers. The units of a
    group are the evidence units of its edges (`5l-a`) or, for an edge without evidence (`5l-b`), every unit of its
    papers (`units_of_paper`). A paper may be in groups of different relations: nothing removes it from the later ones."""

    warnings: list[str] = []
    items: list[GroupPlanItemDraft] = []

    def group_units(group_edges: list[PlanEdge]) -> list[int]:
        numbers: set[int] = set()
        for edge in group_edges:
            if edge.a_unit is not None and edge.b_unit is not None:
                numbers.update((edge.a_unit, edge.b_unit))
            else:
                if units_of_paper is None:
                    raise ValueError("edges without evidence need units_of_paper")
                for paper_id in (edge.a_paper_id, edge.b_paper_id):
                    numbers.update(units_of_paper.get(paper_id, []))
        return sorted(numbers)

    for relation, kind in EDGE_KIND_5L.items():
        chosen = [edge for edge in edges if edge.relation == relation]
        if relation in EDGE_PAIR_RELATIONS_5L:
            for edge in chosen:
                items.append(GroupPlanItemDraft(kind=kind, point=EDGE_POINT_5L[relation], unit_ids=group_units([edge])))
            continue
        limit = EDGE_MAX_GROUP_5L.get(relation, max_papers)
        parent: dict[str, str] = {}
        size: dict[str, int] = {}

        def find(paper_id: str) -> str:
            parent.setdefault(paper_id, paper_id)
            size.setdefault(paper_id, 1)
            while parent[paper_id] != paper_id:
                parent[paper_id] = parent[parent[paper_id]]
                paper_id = parent[paper_id]
            return paper_id

        for edge in chosen:
            root_a, root_b = find(edge.a_paper_id), find(edge.b_paper_id)
            if root_a == root_b:
                continue
            if size[root_a] + size[root_b] > limit:
                warnings.append(f"A {relation} group would pass {limit} papers; one edge skipped.")
                continue
            parent[root_b] = root_a
            size[root_a] += size[root_b]
        group_edges: dict[str, list[PlanEdge]] = {}
        for edge in chosen:
            root = find(edge.a_paper_id)
            if root == find(edge.b_paper_id):
                group_edges.setdefault(root, []).append(edge)
        for numbers in sorted((group_units(members) for members in group_edges.values()), key=min):
            items.append(GroupPlanItemDraft(kind=kind, point=EDGE_POINT_5L[relation], unit_ids=numbers))
    return GroupPlanDraft(groups=items), warnings


def edges_to_group_draft(
    edges: list[PlanEdge],
    max_papers: int = MAX_PAPERS_PER_GROUP,
    mode: str = "v2",
    units_of_paper: Optional[dict[str, list[int]]] = None,
) -> tuple[GroupPlanDraft, list[str]]:
    """Groups from edges, by code: for each relation in `EDGE_KIND` order, the papers joined by edges of that relation
    form a group (edges that would make a group larger than `max_papers` are skipped); its units are the evidence units
    of its edges. The five-label modes use `_five_label_groups`. The draft goes through `repair_group_plan` like a
    planner answer."""

    if mode != "v2":
        return _five_label_groups(edges, max_papers, units_of_paper)
    warnings: list[str] = []
    items: list[GroupPlanItemDraft] = []
    for relation, kind in EDGE_KIND.items():
        parent: dict[str, str] = {}
        size: dict[str, int] = {}

        def find(paper_id: str) -> str:
            parent.setdefault(paper_id, paper_id)
            size.setdefault(paper_id, 1)
            while parent[paper_id] != paper_id:
                parent[paper_id] = parent[parent[paper_id]]
                paper_id = parent[paper_id]
            return paper_id

        chosen = [edge for edge in edges if edge.relation == relation]
        for edge in chosen:
            root_a, root_b = find(edge.a_paper_id), find(edge.b_paper_id)
            if root_a == root_b:
                continue
            if size[root_a] + size[root_b] > max_papers:
                warnings.append(f"A {relation} group would pass {max_papers} papers; one edge skipped.")
                continue
            parent[root_b] = root_a
            size[root_a] += size[root_b]
        units: dict[str, set[int]] = {}
        for edge in chosen:
            root = find(edge.a_paper_id)
            if root == find(edge.b_paper_id):
                units.setdefault(root, set()).update((edge.a_unit, edge.b_unit))
        for root_units in sorted(units.values(), key=min):
            items.append(GroupPlanItemDraft(kind=kind, point=EDGE_POINT[relation], unit_ids=sorted(root_units)))
    return GroupPlanDraft(groups=items), warnings


def _llm_extractor(settings: Settings, raw_log: Optional[list[dict]] = None) -> EdgeExtractor:
    edge_settings = _group_plan_settings(settings)

    def extract(prompt: str) -> EdgesDraft:
        started = time.monotonic()
        raw = complete_text(edge_settings, prompt)
        if raw_log is not None:
            raw_log.append({"step": "edge_plan", "raw": raw, "seconds": round(time.monotonic() - started, 2)})
        return parse_json_payload(raw, EdgesDraft)

    return extract


def _cache_key(model: str, prompt: str, version: str = EDGE_PLAN_PROMPT_VERSION) -> str:
    return hashlib.sha1(f"edges-{version}|{model}|{prompt}".encode("utf-8")).hexdigest()


def _load_cached(path: Optional[str], key: str) -> Optional[EdgesDraft]:
    if not path or not Path(path).exists():
        return None
    record = json.loads(Path(path).read_text(encoding="utf-8")).get(key)
    return EdgesDraft.model_validate(record["draft"]) if record else None


def _store_cached(path: Optional[str], key: str, model: str, draft: EdgesDraft, version: str = EDGE_PLAN_PROMPT_VERSION) -> None:
    if not path:
        return
    target = Path(path)
    cache: dict = {}
    if target.exists():
        try:
            cache = json.loads(target.read_text(encoding="utf-8"))
        except ValueError:  # corrupt cache file: start a fresh one
            cache = {}
    cache[key] = {"model": model, "prompt_version": version, "draft": draft.model_dump()}
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)


def edge_planner(
    papers: list[Paper],
    outline: Optional[Outline],
    settings: Settings,
    extractor: Optional[EdgeExtractor] = None,
    cache_path: Optional[str] = None,
    log: Optional[list[dict]] = None,
) -> Callable[[str, list[dict]], GroupPlanDraft]:
    """A group planner (the `GroupPlanner` of `plan_group_items`) that builds its groups from cluster edges instead
    of one call over all papers. The cards it receives must carry the outline section of each paper
    (`build_unit_cards(..., outline)`); every section with at least 2 papers gets one edge call, retried once when the
    answer is not readable, cached by model, prompt version and prompt; an unreadable answer after the attempts raises.
    `log` receives one record per cluster: section, papers, edges kept and the warnings."""

    if outline is None:
        def fallback_plan(question: str, cards: list[dict]) -> GroupPlanDraft:
            if log is not None:
                log.append({"section": None, "papers": [], "edges": 0, "warnings": ["Outline unavailable; skipping edge discovery."]})
            return GroupPlanDraft(groups=[])

        return fallback_plan

    label_of = {paper.id: f"R{index}" for index, paper in enumerate(papers, start=1)}
    paper_of_label = {label: paper_id for paper_id, label in label_of.items()}
    years = {paper.id: paper.year for paper in papers}
    definition_of = {section.name: section.definition for section in outline.sections}
    extract = extractor or _llm_extractor(settings)
    model = settings.group_plan_model or settings.llm_model
    mode = settings.edge_mode
    version = edge_prompt_version(mode)

    def plan(question: str, cards: list[dict]) -> GroupPlanDraft:
        if any("section" not in card for card in cards):
            raise ValueError("the edge planner needs unit cards that carry the outline section of each paper")
        owner_of_number = {unit["id"]: paper_of_label[card["label"]] for card in cards for unit in card["units"]}
        units_of_paper = {paper_of_label[card["label"]]: [unit["id"] for unit in card["units"]] for card in cards}
        by_section: dict[str, list[dict]] = {}
        for card in cards:
            by_section.setdefault(card["section"], []).append(card)
        edges: list[PlanEdge] = []
        for section, section_cards in by_section.items():
            if section == GENERAL_CONTEXT_HEADING or len(section_cards) < 2:
                continue
            labels = {card["label"]: paper_of_label[card["label"]] for card in section_cards}
            max_edges = EDGE_MAX_PER_PAPER * len(section_cards)
            topic = f"{section} - {definition_of[section]}" if definition_of.get(section) else section
            prompt = render_edge_prompt(question, topic, build_edge_cards(section_cards), max_edges, mode)
            key = _cache_key(model, prompt, version)
            draft = _load_cached(cache_path, key)
            cached = draft is not None
            last_error: Optional[Exception] = None
            for _ in range(1 if cached else EDGE_PLAN_ATTEMPTS):
                try:
                    if draft is None:
                        draft = extract(prompt)
                    break
                except ValueError as exc:  # not readable JSON / schema: retry once, then raise
                    last_error = exc
                    draft = None
            if draft is None:
                assert last_error is not None
                raise last_error
            if not cached:
                _store_cached(cache_path, key, model, draft, version)
            kept, warnings = validate_edges(draft, labels, owner_of_number, years, max_edges, mode)
            edges.extend(kept)
            if log is not None:
                log.append(
                    {
                        "section": section,
                        "papers": list(labels),
                        "edges": len(kept),
                        "pairs": [edge.model_dump() for edge in kept],
                        "warnings": warnings,
                    }
                )
        draft, group_warnings = edges_to_group_draft(edges, mode=mode, units_of_paper=units_of_paper)
        if log is not None and group_warnings:
            log.append({"section": None, "papers": [], "edges": len(edges), "warnings": group_warnings})
        return draft

    return plan

