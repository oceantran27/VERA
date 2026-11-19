"""P3 EdgeAgent: relation edges between the papers of one cluster (DEC-ARCH-36, DEC-ARCH-38).

One model call per cluster returns pairs of paper labels, a relation (`conflict`, `builds_on`, `support`, `alternative`)
and 1 to 4 sentence numbers per paper. The model returns numbers only; `validate_edges` checks every one against the
cluster and code turns the edges into groups (`edges_to_group_draft`), so no model text is ever used as evidence. Also holds
the code-made planners of the two ablation arms (`cluster_planner`, `flat_planner`) and the cache of the edge answers.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable, Optional

from app.config import Settings
from app.llm import complete_text, parse_json_payload
from app.models import RELATIONS, EdgesDraft, GroupPlanDraft, GroupPlanItemDraft, Outline, Paper, PlanEdge, ReportEdge
from app.services.group_plan import GENERAL_CONTEXT_HEADING, MAX_PAPERS_PER_GROUP, _group_plan_settings

# Cluster-scoped relation edges for P3 EdgeAgent (DEC-ARCH-36). One LLM call per outline section (a cluster of the
# paper-similarity graph) returns edges between its papers; code validates them and turns the connected papers into the
# groups of the group writer. The model returns paper labels, unit numbers (`5l-c`) and a relation name only, so no model
# text is ever cited. A relation is also the kind of the group it makes (`RELATIONS`, no mapping). The prompt was run once
# (DEC-EVAL-26): a changed text invalidates the cache and starts a new comparison.
EDGE_PLAN_ATTEMPTS = 2  # the first answer plus one repeat when the answer is not readable JSON
EDGE_MAX_PER_PAPER = 2  # edges kept per cluster = this x the papers of the cluster (unsourced heuristic)

EdgeExtractor = Callable[[str], EdgesDraft]  # finished prompt -> parsed answer; synchronous

# Version of the P3 prompt and output (part of the cache key, so it must not change with the prompt text): the model gives
# the evidence sentences of each end of an edge (a set, DEC-ARCH-38). The relation-only variant (`5l-b`) was measured and retired (evidence.md 11.7).
EDGE_PROMPT_VERSION = "5l-e"
EDGE_MAX_SENTENCES = 4  # sentences kept per end of an edge (author's decision, DEC-ARCH-38)
# The writer needs a non-empty `point`; an edge carries none, so a group gets a generic hint without any content claim
# (the writer treats `point` as a hint and states only what the units assert).
EDGE_POINT = {
    "conflict": "One paper challenges or contradicts the other.",
    "builds_on": "A later work extends an earlier one.",
    "support": "The papers share the same specific idea, finding or limitation.",
    "alternative": "The papers take different approaches to the same problem.",
}
EDGE_PAIR_RELATIONS = ("conflict", "builds_on")  # not transitive: every edge is its own group of two papers
EDGE_MAX_GROUP = {"alternative": 6}  # papers in one group; the other relations use MAX_PAPERS_PER_GROUP


OUTPUT_FORMAT_A = """Also give for each pair "a_sentences" and "b_sentences": the numbers of the sentences of paper "a" and of paper "b" that together show the relation.
- Each end must contain at least one valid sentence number ("a_sentences" and "b_sentences" cannot be empty).
- A number belongs to exactly one paper: all numbers of "a_sentences" come from paper "a", all numbers of "b_sentences" from paper "b".
- Pick 1 to 4 sentences that state the relation for each paper. Use 1, 2, 3 or 4 as the relation needs; the sentences do not have to follow each other.
- For "alternative", include the sentence in which each paper states its own approach.
Output exactly ONE valid JSON object with this schema:
{
  "edges": [
    {"a": "<label>", "b": "<label>", "relation": "conflict" | "builds_on" | "support" | "alternative", "a_sentences": [<number>, ...], "b_sentences": [<number>, ...]}
  ]
}"""

# The prompt (author's draft approved 2026-11-14; DEC-ARCH-36). The examples are constructed, like
# those of the earlier prompt, and must not share a topic with the papers of the hand-labelled pair sample (`scripts/sample_pairs.py`).
EDGE_PLAN_PROMPT = """### 1. ROLE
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
5. For each pair, pick 1 to 4 sentences that state the relation for each paper.
6. Check the cap, that no pair repeats, that every label is one shown and that no end is empty.

### 6. OUTPUT FORMAT
<<OUTPUT_FORMAT>>

### 7. EXAMPLES
Example 1: Four papers
Question: How do parameter-efficient methods adapt large language models?
Topic: Low-Rank Weight Updates - How are weight updates parameterized as low-rank matrices, and what do they save?
Papers:
[
  {"label": "R1", "title": "Low-Rank Adaptation of Large Language Models", "year": 2021, "sentences": [
    {"id": 1, "text": "Fine-tuning all parameters of a large language model for every task is costly in memory and storage."},
    {"id": 2, "text": "We freeze the pre-trained weights and inject trainable low-rank matrices into the attention layers."},
    {"id": 3, "text": "The number of trainable parameters drops by a factor of 10,000."},
    {"id": 4, "text": "Quality matches full fine-tuning on three benchmarks."}]},
  {"label": "R2", "title": "Quantized Low-Rank Finetuning of Large Models", "year": 2023, "sentences": [
    {"id": 5, "text": "Fine-tuning large models still needs more GPU memory than most labs have."},
    {"id": 6, "text": "We quantize the frozen model to four bits and train low-rank matrices on top of it."},
    {"id": 7, "text": "Our method fine-tunes a 65B model on a single GPU."},
    {"id": 8, "text": "The resulting models keep the accuracy of 16-bit fine-tuning."}]},
  {"label": "R3", "title": "Low-Rank Structure in Vision Transformers", "year": 2022, "sentences": [
    {"id": 9, "text": "Vision transformers are expensive to deploy on small devices."},
    {"id": 10, "text": "We show that the attention weights of vision transformers have low rank."},
    {"id": 11, "text": "We compress them with a fixed truncated decomposition after training."},
    {"id": 12, "text": "The compressed models lose less than one point of accuracy."}]},
  {"label": "R4", "title": "Full Fine-Tuning Scales", "year": 2020, "sentences": [
    {"id": 13, "text": "Adapting a pre-trained model to a downstream task is usually done by fine-tuning."},
    {"id": 14, "text": "We update all parameters of the model on each downstream task."},
    {"id": 15, "text": "Larger models give higher accuracy on all tasks."},
    {"id": 16, "text": "Storing one full copy of the model for each task is the main cost."}]}
]
Answer:
{
  "edges": [
    {"a": "R2", "b": "R1", "relation": "builds_on", "a_sentences": [6, 7], "b_sentences": [2]},
    {"a": "R1", "b": "R4", "relation": "alternative", "a_sentences": [2, 3], "b_sentences": [14]}
  ]
}
Note: R2 trains low-rank matrices on a frozen model, as R1 does (sentence 2), and adds quantization so that a 65B model fits on one GPU (sentences 6 and 7), so it builds on R1 (R2 is the later paper). R1 and R4 adapt the same models to downstream tasks in different ways (freezing the weights and training small matrices, which saves parameters, against updating all of them); neither criticises the other, so they are alternatives, not a conflict. R3 shares only the words "low rank" and studies a different problem (compressing after training), so it has no edge.

Example 2: Three papers, one shared idea
Question: How can the annotation cost of object detection be reduced?
Topic: Training Without Manual Labels - How do methods train detectors without hand-labelled boxes?
Papers:
[
  {"label": "R5", "title": "Synthesizing Training Data for Indoor Detection", "year": 2018, "sentences": [
    {"id": 21, "text": "Manual annotation of bounding boxes is prohibitively expensive for large datasets."},
    {"id": 22, "text": "We render composite images of known objects on real backgrounds."},
    {"id": 23, "text": "A detector trained only on these images reaches 80% of the accuracy of a fully labelled one."},
    {"id": 24, "text": "Performance drops when the real scenes contain heavy clutter."}]},
  {"label": "R6", "title": "Self-Supervised Detection with Physics Simulation", "year": 2019, "sentences": [
    {"id": 26, "text": "Labeling objects for detection requires a large amount of manual effort."},
    {"id": 27, "text": "A robot interacts with objects and labels them from a physics simulation."},
    {"id": 28, "text": "Detectors trained on these labels reach 85% of the accuracy of a fully labelled one."},
    {"id": 29, "text": "The method needs a fixed workspace."}]},
  {"label": "R7", "title": "A Localization Loss for Detectors", "year": 2017, "sentences": [
    {"id": 31, "text": "The localization accuracy of detectors is still limited at strict overlap thresholds."},
    {"id": 32, "text": "We propose a new loss that improves the localization accuracy of detectors."},
    {"id": 33, "text": "It adds 2 points of mean average precision on COCO."}]}
]
Answer:
{
  "edges": [
    {"a": "R5", "b": "R6", "relation": "support", "a_sentences": [21, 23], "b_sentences": [26, 28]}
  ]
}
Note: both papers state the same limitation (labeling is costly) and the same finding (labels produced without hand annotation reach most of the accuracy of a fully labelled detector), so one specific sentence is true for both, which makes the pair a "support". The two sentences of each paper together carry the shared idea. R7 studies detection but states no shared idea and addresses a different problem (a loss), so it has no edge.

Example 3: An alternative family of three
Question: How can the cost of attention be reduced for long inputs?
Topic: Efficient Attention - Which routes reduce the cost of self-attention?
Papers:
[
  {"label": "R8", "title": "Local Window Attention", "year": 2020, "sentences": [
    {"id": 41, "text": "Self-attention costs time and memory that grow quadratically with the input length."},
    {"id": 42, "text": "We reduce the cost by restricting each token to a fixed local window."},
    {"id": 43, "text": "Tokens outside the window are ignored."},
    {"id": 44, "text": "The model processes inputs of 16k tokens on one GPU."}]},
  {"label": "R9", "title": "Low-Rank Attention", "year": 2020, "sentences": [
    {"id": 45, "text": "The cost of attention limits the length of inputs that transformers can process."},
    {"id": 46, "text": "We approximate the attention matrix with a low-rank projection to reduce its cost."},
    {"id": 47, "text": "The projection size is fixed in advance."},
    {"id": 48, "text": "Accuracy stays within one point of full attention on classification tasks."}]},
  {"label": "R10", "title": "Kernelized Attention", "year": 2021, "sentences": [
    {"id": 49, "text": "Attention is computed over all pairs of tokens, which is slow for long documents."},
    {"id": 50, "text": "We replace the softmax with a kernel feature map so that attention is computed in linear time."},
    {"id": 51, "text": "We evaluate on language modelling and speech."}]}
]
Answer:
{
  "edges": [
    {"a": "R8", "b": "R9", "relation": "alternative", "a_sentences": [42, 44], "b_sentences": [46, 48]},
    {"a": "R9", "b": "R10", "relation": "alternative", "a_sentences": [46], "b_sentences": [50]}
  ]
}
Note: the umbrella is reducing the cost of attention; each paper takes its own route (a local window, a low-rank projection, a kernel feature map). Two pairs connect the family of three. For R8 and R9 the sentences that state the route and its result are given; they do not have to be next to each other (42 and 44, 46 and 48). For R9 and R10 the sentence that states the route is enough.

Example 4: Two papers in conflict
Question: Does more pre-training data make models more robust?
Topic: Pre-training Data and Robustness - How does the amount of pre-training data affect robustness?
Papers:
[
  {"label": "R11", "title": "Pre-training Data Scale and Robustness", "year": 2019, "sentences": [
    {"id": 61, "text": "Robustness to distribution shift is a central concern for deployed models."},
    {"id": 62, "text": "We study how the amount of pre-training data affects robustness."},
    {"id": 63, "text": "More pre-training data consistently improves robustness to distribution shift."},
    {"id": 64, "text": "The effect holds on five image benchmarks."}]},
  {"label": "R12", "title": "Scale Is Not Enough for Robustness", "year": 2021, "sentences": [
    {"id": 65, "text": "Several works report that more pre-training data improves robustness."},
    {"id": 66, "text": "We revisit that claim under natural distribution shift."},
    {"id": 67, "text": "We find that the gains hold only for small synthetic shifts."},
    {"id": 68, "text": "Under natural shift, robustness does not improve with more data."}]}
]
Answer:
{
  "edges": [
    {"a": "R11", "b": "R12", "relation": "conflict", "a_sentences": [63], "b_sentences": [67, 68]}
  ]
}
Note: the two papers report opposite findings on the same question, so the pair is a "conflict". R11 states its finding in one sentence (63); R12 states its opposite finding in two (67 and 68: the gains are limited to synthetic shifts and are absent under natural shift).

Example 5: No related pair
Question: How do language models handle long inputs?
Topic: Long-Context Models - How do models extend the context window?
Papers:
[
  {"label": "R13", "title": "Sparse Attention for Long Sequences", "year": 2020, "sentences": [
    {"id": 71, "text": "Dense attention is too slow for long sequences."},
    {"id": 72, "text": "We restrict each token to attend to a fixed local window plus a few global tokens."},
    {"id": 73, "text": "The model handles sequences of 8k tokens."}]},
  {"label": "R14", "title": "A Benchmark of Reading Comprehension", "year": 2021, "sentences": [
    {"id": 74, "text": "Existing reading datasets contain short passages."},
    {"id": 75, "text": "We release a dataset of questions over long narratives."},
    {"id": 76, "text": "Human readers answer 90% of the questions correctly."}]}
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


def render_edge_prompt(question: str, topic: str, cards: list[dict], max_edges: int) -> str:
    return (
        EDGE_PLAN_PROMPT.replace("<<OUTPUT_FORMAT>>", OUTPUT_FORMAT_A)
        .replace("<<MAX_EDGES>>", str(max_edges))
        .replace("<<QUESTION>>", question)
        .replace("<<TOPIC>>", topic)
        .replace("<<PAPERS>>", json.dumps(cards, ensure_ascii=False, indent=2))
    )


def _own_numbers(numbers: list[int], paper_id: str, owner_of_number: dict[int, str]) -> list[int]:
    """The first `EDGE_MAX_SENTENCES` distinct numbers of `numbers` (in the model's order) that exist and belong to
    `paper_id`, ascending (abstract order). No adjacency rule."""
    own = list(dict.fromkeys(number for number in numbers if owner_of_number.get(number) == paper_id))
    return sorted(own[:EDGE_MAX_SENTENCES])


def validate_edges(
    draft: EdgesDraft,
    paper_of_label: dict[str, str],
    owner_of_number: dict[int, str],
    years: dict[str, Optional[int]],
    max_edges: int,
) -> tuple[list[PlanEdge], list[str]]:
    """Keep the edges of a cluster that hold up; every other edge is dropped with a warning (`none` silently).
    `paper_of_label` holds the labels of THIS cluster only. An edge stays when: its relation is one of `RELATIONS`;
    both labels are papers of the cluster and differ; each sentence number exists and belongs to its paper; a `builds_on` edge does not point to a later paper; the pair has not been given
    before (for a pair given twice the relation of highest priority wins). Papers of a symmetric relation are put in
    label order; the edges beyond `max_edges` are dropped."""

    priority = {relation: rank for rank, relation in enumerate(RELATIONS)}
    label_rank = {label: position for position, label in enumerate(paper_of_label)}
    warnings: list[str] = []
    kept: list[PlanEdge] = []
    seen: dict[frozenset[str], int] = {}  # pair -> position in `kept`
    for position, raw in enumerate(draft.edges, start=1):
        relation = raw.relation.strip().lower().replace(" ", "_")
        if relation == "none":
            continue
        if relation not in RELATIONS:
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
        a_units = _own_numbers(raw.a_sentences, a_paper, owner_of_number)
        b_units = _own_numbers(raw.b_sentences, b_paper, owner_of_number)
        foreign = [n for n in (*raw.a_sentences, *raw.b_sentences) if owner_of_number.get(n) not in (a_paper, b_paper)]
        wrong_end = [n for n in raw.a_sentences if owner_of_number.get(n) == b_paper] + [n for n in raw.b_sentences if owner_of_number.get(n) == a_paper]
        if foreign or wrong_end:
            warnings.append(f"Edge {position}: a sentence number is unknown or not from its paper; that number was left out.")
        if len(set(n for n in raw.a_sentences if owner_of_number.get(n) == a_paper)) > EDGE_MAX_SENTENCES or len(set(n for n in raw.b_sentences if owner_of_number.get(n) == b_paper)) > EDGE_MAX_SENTENCES:
            warnings.append(f"Edge {position}: more than {EDGE_MAX_SENTENCES} sentences for an end; kept the first {EDGE_MAX_SENTENCES}.")
        if not a_units or not b_units:
            warnings.append(f"Edge {position}: an end has no valid sentence number; dropped.")
            continue
        if relation == "builds_on":
            if years.get(a_paper) is not None and years.get(b_paper) is not None and years[a_paper] < years[b_paper]:
                warnings.append(f"Edge {position}: builds_on points to a later paper; dropped.")
                continue
        elif label_rank[a_label] > label_rank[b_label]:
            a_paper, b_paper, a_units, b_units = b_paper, a_paper, b_units, a_units
        pair = frozenset((a_paper, b_paper))
        edge = PlanEdge(a_paper_id=a_paper, b_paper_id=b_paper, relation=relation, a_units=a_units, b_units=b_units)
        if pair in seen:
            earlier = seen[pair]
            if priority[relation] < priority[kept[earlier].relation]:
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


def edges_to_group_draft(
    edges: list[PlanEdge],
    max_papers: int = MAX_PAPERS_PER_GROUP,
) -> tuple[GroupPlanDraft, list[str]]:
    """Groups from edges, by code, in the priority order of `RELATIONS`; a relation is the kind of its groups. `support`
    and `alternative` join papers connected by edges of that relation (union-find; a group never passes `EDGE_MAX_GROUP`
    or `max_papers` papers, the edge that would is skipped); `conflict` and `builds_on` are not transitive, so each edge
    is its own group of two papers. The units of a group are the evidence units of its edges. A paper may be in groups of different
    relations: nothing removes it from the later ones. The draft goes through `repair_group_plan` like a planner answer."""

    warnings: list[str] = []
    items: list[GroupPlanItemDraft] = []

    def group_units(group_edges: list[PlanEdge]) -> list[int]:
        """The unit numbers of a group: the union of the sentences of both ends of every edge, in ascending order."""
        numbers: set[int] = set()
        for edge in group_edges:
            numbers.update(edge.a_units)
            numbers.update(edge.b_units)
        return sorted(numbers)

    for relation in RELATIONS:
        chosen = [edge for edge in edges if edge.relation == relation]
        if relation in EDGE_PAIR_RELATIONS:
            for edge in chosen:
                items.append(GroupPlanItemDraft(kind=relation, point=EDGE_POINT[relation], unit_ids=group_units([edge])))
            continue
        limit = EDGE_MAX_GROUP.get(relation, max_papers)
        # Union-find over the papers: connected papers form one group, but a group never passes `limit` papers.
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
            if size[root_a] + size[root_b] > limit:  # merging would make the group too large: this edge is left out
                warnings.append(f"A {relation} group would pass {limit} papers; one edge skipped.")
                continue
            parent[root_b] = root_a
            size[root_a] += size[root_b]
        # Collect the kept edges by group root. An edge whose ends ended in different groups (it was skipped) is dropped.
        group_edges: dict[str, list[PlanEdge]] = {}
        for edge in chosen:
            root = find(edge.a_paper_id)
            if root == find(edge.b_paper_id):
                group_edges.setdefault(root, []).append(edge)
        for numbers in sorted((group_units(members) for members in group_edges.values()), key=min):
            items.append(GroupPlanItemDraft(kind=relation, point=EDGE_POINT[relation], unit_ids=numbers))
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


def _cache_key(model: str, prompt: str, version: str = EDGE_PROMPT_VERSION) -> str:
    return hashlib.sha1(f"edges-{version}|{model}|{prompt}".encode("utf-8")).hexdigest()


def _load_cached(path: Optional[str], key: str) -> Optional[EdgesDraft]:
    if not path or not Path(path).exists():
        return None
    record = json.loads(Path(path).read_text(encoding="utf-8")).get(key)
    return EdgesDraft.model_validate(record["draft"]) if record else None


def _store_cached(path: Optional[str], key: str, model: str, draft: EdgesDraft, version: str = EDGE_PROMPT_VERSION) -> None:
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


def report_edges(edge_log: list[dict], int_map: dict[str, str]) -> list[ReportEdge]:
    """The validated edges of an `edge_planner` log as report edges: unit numbers of this run's cards mapped back to unit ids
    by `int_map` (`build_unit_cards`), in cluster order. Records without edges (no outline, group warnings) add nothing."""

    def numbers(pair: dict, end: str) -> list[int]:
        """The unit numbers of one end; edge logs written before an end carried several hold a single `a_unit` / `b_unit`."""
        return pair.get(f"{end}_units") or [pair[f"{end}_unit"]]

    return [
        ReportEdge(
            section=record["section"],
            relation=pair["relation"],
            a_paper_id=pair["a_paper_id"],
            b_paper_id=pair["b_paper_id"],
            a_unit_ids=[int_map[str(number)] for number in numbers(pair, "a")],
            b_unit_ids=[int_map[str(number)] for number in numbers(pair, "b")],
        )
        for record in edge_log
        if record.get("section") is not None
        for pair in record.get("pairs", [])
    ]


CLUSTER_POINT = "The papers belong to the same outline section."  # a hint with no content claim, like EDGE_POINT


def cluster_planner() -> Callable[[str, list[dict]], GroupPlanDraft]:
    """Group planner of the `vera-noedges` arm (ablation of P3): no edge call and no LLM. Each outline section with at
    least 2 papers is one group of kind "other"; a section above `MAX_PAPERS_PER_GROUP` papers is cut into the fewest
    consecutive chunks of near-equal size (card order) that respect the bound. Nothing chooses a sentence without edges,
    so a group carries every unit of its papers. Papers in no section, or alone in one, get a single-paper sentence from
    `plan_group_items`. The cards must carry the outline section of each paper."""

    def plan(question: str, cards: list[dict]) -> GroupPlanDraft:
        """Each outline section is one group (arm vera-noedges); no model call."""
        if any("section" not in card for card in cards):
            raise ValueError("the cluster planner needs unit cards that carry the outline section of each paper")
        by_section: dict[str, list[dict]] = {}
        for card in cards:
            by_section.setdefault(card["section"], []).append(card)
        items: list[GroupPlanItemDraft] = []
        for section, section_cards in by_section.items():
            if section != GENERAL_CONTEXT_HEADING:
                items.extend(_chunk_groups(section_cards))
        return GroupPlanDraft(groups=items)

    return plan


def _chunk_groups(cards: list[dict]) -> list[GroupPlanItemDraft]:
    """The cards cut into the fewest consecutive chunks of near-equal size that respect `MAX_PAPERS_PER_GROUP`, one group of
    kind "other" per chunk with every unit of its papers; fewer than 2 cards make no group."""

    if len(cards) < 2:
        return []
    chunks = -(-len(cards) // MAX_PAPERS_PER_GROUP)
    size, extra = divmod(len(cards), chunks)
    items: list[GroupPlanItemDraft] = []
    start = 0
    for index in range(chunks):
        end = start + size + (1 if index < extra else 0)
        numbers = [unit["id"] for card in cards[start:end] for unit in card["units"]]
        items.append(GroupPlanItemDraft(kind="other", point=CLUSTER_POINT, unit_ids=numbers))
        start = end
    return items


def flat_planner() -> Callable[[str, list[dict]], GroupPlanDraft]:
    """Group planner of the `vera-nograph` arm: no outline, no edge call, no LLM. The papers, in the order they were given,
    are cut into near-equal chunks of at most `MAX_PAPERS_PER_GROUP` papers (`_chunk_groups`); the input order of the
    benchmark papers carries almost no topic signal (adjacent papers share a cluster in 33% of pairs against 29% for a
    random order, evidence.md §11.12)."""

    def plan(question: str, cards: list[dict]) -> GroupPlanDraft:
        """The papers in input order are cut into chunks (arm vera-nograph); no model call."""
        return GroupPlanDraft(groups=_chunk_groups(cards))

    return plan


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
    version = EDGE_PROMPT_VERSION

    def plan(question: str, cards: list[dict]) -> GroupPlanDraft:
        """One model call per cluster returns relation edges; code validates them and builds the groups. The edge log records every cluster."""
        if any("section" not in card for card in cards):
            raise ValueError("the edge planner needs unit cards that carry the outline section of each paper")
        owner_of_number = {unit["id"]: paper_of_label[card["label"]] for card in cards for unit in card["units"]}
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
            prompt = render_edge_prompt(question, topic, build_edge_cards(section_cards), max_edges)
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
            kept, warnings = validate_edges(draft, labels, owner_of_number, years, max_edges)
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
        draft, group_warnings = edges_to_group_draft(edges)
        if log is not None and group_warnings:
            log.append({"section": None, "papers": [], "edges": len(edges), "warnings": group_warnings})
        return draft

    return plan

