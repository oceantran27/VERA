"""DRAFT prompts of the query frame (DEC-ARCH-37, OQ-34). Nothing here is called yet: the author tunes every prompt before
any model call, and a version string is bumped when a prompt changes. Placeholders are `<NAME>` tokens filled by the
builders below with `str.replace` (the answers are JSON, so `{}` stays literal).

Steps: Q (aspects), Q-merge (join aspects above the cap), A (aspect-evidence matrix), the aspect hint of P2 naming and of
P4 (text inserted before the STOP CONDITION of `CLUSTER_OUTLINE_PROMPT` and `GROUP_WRITER_PROMPT`, not edits of them), the smoothing and the direct
answer. All answers are checked by code (`query_frame.py`); the model returns labels and numbers, never evidence.
"""
from __future__ import annotations

import re

from app.models import OutlineSection, Presentation, ResearchReport, PresentationEvidence, SentenceUnit, WriterSentence
from app.services.query_frame import K_MAX_ASPECTS

# --- Q: aspects of the query ---

Q_PROMPT_VERSION = "q1-draft"

Q_PROMPT = """### 1. ROLE
You are a Senior Academic Literature Editor who plans the coverage of a literature review.

### 2. TASK
Given a request, list the aspects (topics, approaches, tasks or constraints) that the literature review must cover. An aspect is a short English noun phrase naming one academic axis of earlier work.

### 3. CONTEXT
- Input: a request under INPUT. It is either a short topic or question, or the title and abstract of a paper for which the review is written.
- When the request is a title and abstract, the review surveys the earlier approaches, schools and problems that the paper builds on or is compared with. It does NOT survey the paper's own contributions, experimental setup or reported results.
- Downstream use: each aspect is later matched to abstract sentences of the retrieved papers and is shown to the reader as a point the review covers. The aspects must therefore be topics that other papers can state something about.

### 4. INSTRUCTIONS (Do's & Don'ts)
DO'S:
1. [Count]: Return between 1 and <K> aspects. Two or three is typical; one is valid for a narrow request. Return only the axes the request really needs.
2. [Merge]: Fold similar ideas into one aspect with a wider label; never return more than <K>.
3. [Wording]: Each aspect is a noun phrase of 2 to 8 words in English academic wording, different from every other aspect.
4. [Grounded in the Request]: Take every aspect from what the request says about its topic, problem or approach families.

DON'TS:
1. [NO Own Results]: NEVER list the paper's own experimental settings (for example a cross-validation scheme), benchmark scores, or claims of beating other methods.
2. [NO Padding]: NEVER split one idea into several aspects, or add an aspect, to reach a number.
3. [NO Background Knowledge]: NEVER add a topic that the request does not mention, even if the field usually covers it.
4. [NO Sentences]: NEVER write a question or a full sentence as an aspect.

### 5. CHAIN OF THOUGHT (CoT Reasoning)
Reason silently in these steps and do NOT write the reasoning in the output:
1. Read the request and drop what only reports the author's own results, settings or scores.
2. Collect the problems and approach families the request refers to.
3. Group them into 1 to <K> academic axes, merging similar ones.
4. Check that no axis is a sentence, a result or a repeat of another axis.

### 6. OUTPUT FORMAT
Output exactly ONE valid JSON object with this schema:
{"aspects": ["<aspect>", "<aspect>"]}

### 7. EXAMPLES
Example 1: Title and abstract
Request: Fast Image Captioning with Sparse Attention. We propose a captioning model whose decoder attends to a few image regions only. It runs three times faster and reaches 120 CIDEr on COCO, beating all earlier models. Experiments use five random seeds.
Answer:
{"aspects": ["image captioning with encoder-decoder models", "attention over image regions", "efficient decoding for captioning"]}
Note: "120 CIDEr on COCO", "five random seeds" and "beating all earlier models" are the author's own results and are not aspects.

Example 2: Narrow request
Request: How is label noise handled when training text classifiers?
Answer:
{"aspects": ["learning text classifiers under label noise"]}

### 8. STOP CONDITION
Output only the single JSON object starting with "{" and ending with "}". Stop immediately after the closing brace. Do not include markdown commentary, notes or explanations outside the JSON object.

### INPUT
Request: <QUERY>
"""

Q_MERGE_PROMPT_VERSION = "q-merge1-draft"

Q_MERGE_PROMPT = """### 1. ROLE
You are a Senior Academic Literature Editor who merges the aspects of a literature-review request.

### 2. TASK
Given a request and <COUNT> aspects, return at most <K> aspects that together cover all of them.

### 3. CONTEXT
- The aspects are English noun phrases. The limit is <K>.

### 4. INSTRUCTIONS (Do's & Don'ts)
DO'S:
1. [Merge]: Join aspects that depend on a main aspect, or that name two parts of one idea, into one aspect with a wider label (for example "latency on CPU" and "latency on GPU" become "hardware latency").
2. [Cover]: Every input aspect must be covered by one output aspect.
3. [Wording]: Each output aspect is a noun phrase of 2 to 8 words in English academic wording.

DON'TS:
1. [NO Dropping]: NEVER drop an aspect without covering it in a merged one.
2. [NO New Topics]: NEVER add a topic that is not in the input aspects or the request.

### 5. CHAIN OF THOUGHT (CoT Reasoning)
Reason silently and do NOT write the reasoning in the output: find the aspects that belong together, choose a wider label for each pair or set, and check that the count is at most <K>.

### 6. OUTPUT FORMAT
Output exactly ONE valid JSON object with this schema:
{"aspects": ["<aspect>", "<aspect>"]}

### 7. EXAMPLES
Example 1:
Aspects: latency on CPU; latency on GPU; model compression; quantization of weights
Limit: 3
Answer:
{"aspects": ["hardware latency", "model compression", "weight quantization"]}

### 8. STOP CONDITION
Output only the single JSON object starting with "{" and ending with "}". Stop immediately after the closing brace.

### INPUT
Request: <QUERY>
Aspects:
<ASPECTS>
"""

# --- A: aspect-evidence matrix ---

A_PROMPT_VERSION = "a0-draft"

A_PROMPT = """### 1. ROLE
You link the aspects of a literature-review request to the abstract sentences that state them.

### 2. INPUT
ASPECTS:
<ASPECTS>

SENTENCES, numbered 1..<COUNT>, each with the label of its paper:
<SENTENCES>

### 3. TASK
For each aspect list the numbers of the sentences that state something about it.
- A sentence qualifies only when it itself says something about the aspect (a method, finding, dataset, limit or claim
  about it). Sharing a topic word is not enough. Do not use background knowledge.
- An aspect no sentence states gets an empty list. Do not stretch a sentence to fit.
- Use each number as it is printed. At most 8 numbers per aspect; keep the sentences that state the aspect most directly.
- You MUST include every aspect from the input ASPECTS list exactly once in the matrix, in the same order. If no sentence
  states an aspect, return an empty list for its units (for example {"aspect": "...", "units": []}); never leave the row out.

### 4. OUTPUT
One JSON object and nothing else, one row per aspect, with the aspect label exactly as given:
{"matrix": [{"aspect": "...", "units": [3, 17]}]}
"""

# --- P2 naming and P4 writer: text to add, not edits of the measured prompts ---

ASPECT_NAMING_ADDENDUM = """### 7b. ASPECTS OF THE REQUEST
The review must address these aspects:
<ASPECTS>
When you give a group its sub-question, derive it from the aspect the papers of that group address, if any. A group that fits no aspect keeps a sub-question about what its papers share. Never name an aspect that no paper of the group states.

"""

ASPECT_WRITER_HINT = """### 7b. ASPECTS OF THE REQUEST
A plan entry may have an "aspects" list: the aspects of the user's request that the units of EVERY paper of that entry state. It is context only.
- Name an aspect in the sentence only when the units of every paper you cite state it. Never add a fact to reach an aspect.
- An entry without "aspects" is written as before.

"""

# --- Smoothing and direct answer (model steps decided by the author) ---

SMOOTH_PROMPT_VERSION = "s2-draft"

SMOOTH_PROMPT = """### 1. ROLE
You are a Senior Academic Literature Editor who rewrites sentences taken from paper abstracts into neutral third-person prose for a literature review.

### 2. TASK
Given the papers and numbered ITEMS, write for EACH item one or two sentences that restate the source sentences of that item. Each source sentence comes from the abstract of one paper and is tagged with that paper's label [Rn]. A paper may give one sentence or several.

### 3. CONTEXT
- Input: the PAPERS (label, title, year<ABSTRACT_NOTE>) and the items under INPUT. Each item has a `relation` planned from the abstracts (`alternative`, `support` or `conflict`), a lead, and its source sentences, each tagged with the label of its paper.
- Each source sentence is one original abstract sentence, verbatim, so it can be written in the first person ("We propose ...") or refer back to an earlier sentence of its paper ("This leads to ...", "The method ..."). What a paper asserts is only what its source sentences say. The PAPERS block helps you read them; it is not a source of facts.
- Downstream use: the rewritten text is shown to the reader next to the original sentences, who checks it against them. It is a smoother way to read the evidence, not new evidence.

### 4. INSTRUCTIONS (Do's & Don'ts)
DO'S:
1. [One Entry per Item]: `items` has exactly one entry for each item number, in the order given.
2. [Relation Semantics]: Write each item so that it states its `relation`, only as far as the source sentences themselves say so; the wording and the sentence structure are yours.
   - `alternative`: State the approaches as parallel options, each clause with its own label. "while" or "whereas" may mark where one paper's approach ends and the next begins.
   - `support`: State the idea or finding that the sentences of every cited paper state in the same terms.
   - `conflict`: State the opposing claims on one axis, each label right after its own clause.
3. [Third Person & Labels]: Write "[R2] proposes X" instead of "We propose X", and replace "this paper" and "our" by the label. Keep EVERY label of the item, right after the clause its sentences support, and use only the labels of that item.
4. [One Paper, One Clause]: The sentences of one paper make one clause of that paper, in the order of its abstract. A sentence that begins "This" or "The method" is read through the paper's other sentences of the item (or its title) and stated with the paper's label as the subject; if it cannot be stated without a fact that is not in the sentences, leave that sentence out.
5. [Plain Clauses When Unrelated]: If the sentences of the papers do not really state the relation of the item, write plain clauses, one per paper, with no connective between them. That is a correct answer, not a failure.
6. [Keep Facts]: Keep every number, name and term as written in the source sentences.

DON'TS:
1. [NO New Content]: NEVER add a fact, number, method name, comparison or judgment that is not in the source sentences of the item. When a sentence states only a goal, say that the paper aims at it; do not say how.
2. [NO Invented Link]: Two papers are connected only as far as the item's relation or a source sentence says so. Papers shown together are not causes, effects or successors of one another, so do not join them with "which leads to", "therefore" or "building on".
3. [NO Consensus Claims]: NEVER say what the field agrees on; say what the cited papers do.
4. [NO Foreign Labels]: NEVER use a label that is not in the item.

### 5. CHAIN OF THOUGHT (CoT Reasoning)
Reason silently in these steps and do NOT write the reasoning in the output:
1. For each item, read the sentences of each paper together and note what the paper does, finds or aims at.
2. Check whether the sentences of the papers state the relation of the item; if not, plan plain clauses.
3. Write one or two third-person sentences with every label in place.
4. Check that no number, name or claim was added or lost and that no link between two papers was invented.

### 6. OUTPUT FORMAT
Output exactly ONE valid JSON object with this schema:
{"items": [{"item": <item number>, "text": "<one or two sentences with the labels>"}]}

### 7. EXAMPLES
Example 1: alternative, one paper with two sentences
Papers:
[R1] "Low-Rank Adaptation of Large Language Models" (2021)
[R2] "Parameter-Efficient Tuning with Bottleneck Layers" (2020)
Items:
1. Relation: alternative. Papers of 'Adaptation' that each take their own approach
  [R1] We freeze the pre-trained weights and inject trainable low-rank matrices into the attention layers.
  [R1] This reduces the number of trainable parameters by a factor of 10,000.
  [R2] We insert small bottleneck layers into a frozen transformer.
Answer:
{"items": [{"item": 1, "text": "[R1] freezes the pre-trained weights and injects trainable low-rank matrices into the attention layers, which reduces the number of trainable parameters by a factor of 10,000, while [R2] inserts small bottleneck layers into a frozen transformer."}]}
Note: the two sentences of R1 are one clause of R1, and "This" is resolved inside that clause. "while" only marks where R1 ends and R2 begins; no link between the two papers is made.

Example 2: support, goals only
Papers:
[R3] "Cheaper Annotation for Detection" (2018)
[R4] "Halving the Labeling Effort" (2019)
Items:
1. Relation: support. Related findings of [R3] and [R4]
  [R3] This paper aims to reduce the cost of annotation.
  [R4] We present a method that cuts the labeling effort by half.
Answer:
{"items": [{"item": 1, "text": "[R3] aims to reduce the cost of annotation, and [R4] presents a method that cuts the labeling effort by half."}]}
Note: R3 states only a goal, so no method is added.

Example 3: conflict
Papers:
[R5] "Scale and Robustness" (2019)
[R6] "Scale Is Not Enough" (2021)
Items:
1. Relation: conflict. Opposed in [R5] and [R6]
  [R5] More pre-training data consistently improves robustness to distribution shift.
  [R6] We find that the gains hold only for small synthetic shifts.
  [R6] Under natural shift, robustness does not improve with more data.
Answer:
{"items": [{"item": 1, "text": "[R5] reports that more pre-training data consistently improves robustness to distribution shift, whereas [R6] finds that the gains hold only for small synthetic shifts and that robustness does not improve with more data under natural shift."}]}

Example 4: the sentences state no relation
Papers:
[R7] "Sparse Attention for Long Sequences" (2020)
[R8] "A Benchmark of Reading Comprehension" (2021)
Items:
1. Relation: support. Related findings of [R7] and [R8]
  [R7] We restrict each token to attend to a fixed local window plus a few global tokens.
  [R8] We release a dataset of questions over long narratives.
Answer:
{"items": [{"item": 1, "text": "[R7] restricts each token to attend to a fixed local window plus a few global tokens. [R8] releases a dataset of questions over long narratives."}]}
Note: one proposes a model and the other a dataset, so the sentences do not state a shared idea; two plain statements, no connective.

### 8. STOP CONDITION
Output only the single JSON object starting with "{" and ending with "}". Stop immediately after the closing brace. Do not include markdown commentary, notes or explanations outside the JSON object.

### INPUT
Papers:
<PAPERS>
Items:
<ITEMS>
"""

# Abstract lines of the example papers, shown only in the variant that gives the model the abstracts.
SMOOTH_EXAMPLE_ABSTRACTS = {
    "R1": "Fine-tuning all parameters of a large language model for every task is costly. We freeze the pre-trained weights and inject trainable low-rank matrices into the attention layers. This reduces the number of trainable parameters by a factor of 10,000.",
    "R2": "Full fine-tuning stores one copy of the model for each task. We insert small bottleneck layers into a frozen transformer.",
    "R3": "Annotating objects for detection is expensive. This paper aims to reduce the cost of annotation.",
    "R4": "Labeling is slow. We present a method that cuts the labeling effort by half.",
    "R5": "Robustness to distribution shift is a central concern. More pre-training data consistently improves robustness to distribution shift. The effect holds on five image benchmarks.",
    "R6": "Several works report that more pre-training data improves robustness. We revisit that claim under natural distribution shift. We find that the gains hold only for small synthetic shifts. Under natural shift, robustness does not improve with more data.",
    "R7": "Dense attention is too slow for long sequences. We restrict each token to attend to a fixed local window plus a few global tokens. The model handles sequences of 8k tokens.",
    "R8": "Existing reading datasets contain short passages. We release a dataset of questions over long narratives. Human readers answer 90% of the questions correctly.",
}

DIRECT_ANSWER_PROMPT_VERSION = "d3-draft"

DIRECT_ANSWER_PROMPT = """### 1. ROLE
You are a Senior Academic Literature Editor who writes the short opening briefing of a literature review.

### 2. TASK
Given a request, its aspects and the whole written body of a review, write 3 to 5 sentences in your own words that tell the reader what the cited papers say about the request.

### 3. CONTEXT
- Input: the request, the aspects it was split into (they may be "(none)"), and the body of the review: every section with its sub-question and its sentences; each sentence carries the labels [Rn] of the papers it rests on.
- The request may be the title and abstract of a paper for which the review is written. The briefing covers what the CITED papers do about the aspects, not the contributions of that paper.
- Downstream use: the briefing sits at the head of the review as an executive summary. It is free prose; what binds it is that its facts come from the body and that every paper it names carries its label.

### 4. INSTRUCTIONS (Do's & Don'ts)
DO'S:
1. [Summarize the Body]: Read the whole body first, then summarize across sections: group, compare and reorder what the sections say, and merge several sentences into one statement. Wording and structure are yours.
2. [Labels]: Put the labels [Rn] of the papers a statement rests on right after it; use only labels that appear in the body.
3. [Aspects]: When aspects are listed, cover them in order where the body gives something, and when no sentence of the body addresses a listed aspect, write one sentence saying that the given papers do not address it. When the aspects are "(none)", follow the sections and write no sentence about what the papers do not address.
4. [Keep Facts]: Keep every number, name and term as written in the body.
5. [Main Lines, Not Every Paper]: The briefing sums up the main lines of work of the body; it does not have to name every paper, but each line carries the labels of the papers that make it.
6. [Group Only What Fits]: Put papers into one statement only when the statement is true of each of them as the body states it; otherwise state them separately.

DON'TS:
1. [NO New Facts]: NEVER add a fact, number, benchmark, method name or comparison that the body does not state, never use background knowledge, and never make a statement about an aspect wider than the sentences about it.
2. [NO Consensus Claims]: NEVER say what the research community agrees on; say what the cited papers do.
3. [NO Foreign Labels]: NEVER use a label that does not appear in the body, and never write "we" or "our".

### 5. CHAIN OF THOUGHT (CoT Reasoning)
Reason silently in these steps and do NOT write the reasoning in the output:
1. Read the whole body and note what the papers do or find, section by section.
2. For each listed aspect (or, without aspects, each section), find where the body addresses it and what it says.
3. Write 3 to 5 sentences in the order of the aspects or sections, merging statements across sections where they belong together.
4. Check that every statement is backed by the body and that no label is foreign.

### 6. OUTPUT FORMAT
Output exactly ONE valid JSON object with this schema:
{"summary": "<3 to 5 sentences with labels>"}

### 7. EXAMPLES
Example 1: no aspects, main lines merged across sections
Request: Efficient adaptation of large language models.
Aspects: (none)
Body:
Low-Rank Updates: How are weight updates made low-rank?
  [R1] freezes the pre-trained weights and trains low-rank matrices in the attention layers, which reduces the number of trainable parameters by a factor of 10,000.
  [R2] quantizes the frozen model to four bits and trains low-rank matrices on top of it.
Adapter Modules: How do methods add small modules?
  [R3] inserts small bottleneck layers into a frozen transformer.
Answer:
{"summary": "Low-rank updates keep the pre-trained weights frozen and train small matrices, which in [R1] cuts the number of trainable parameters by a factor of 10,000 and in [R2] is combined with four-bit quantization of the frozen model. Adapter-based adaptation instead inserts small bottleneck layers into a frozen transformer [R3]."}
Note: the two low-rank papers are merged into one statement because each is true of both; the adapter sentence is not stretched to other methods, and no sentence is added about what the papers leave out.

Example 2: listed aspects, all covered
Request: Training detectors without hand-labelled boxes.
Aspects: synthetic training data; self-supervised labels
Body:
Synthetic Data: How is training data generated?
  [R4] renders composite images of known objects on real backgrounds.
Self-Supervision: How do methods label data themselves?
  [R5] has a robot interact with objects and label them from a physics simulation.
Answer:
{"summary": "Synthetic training data is produced by rendering composite images of known objects on real backgrounds [R4]. Self-supervised labels instead come from a robot that interacts with objects and labels them from a physics simulation [R5]."}

### 8. STOP CONDITION
Output only the single JSON object starting with "{" and ending with "}". Stop immediately after the closing brace. Do not include markdown commentary, notes or explanations outside the JSON object.

### INPUT
Request: <QUERY>
Aspects: <ASPECTS>
Body (name: sub-question, then its sentences):
<SECTIONS>
"""


def _aspects_text(labels: list[str]) -> str:
    return "\n".join(f"- {label}" for label in labels)


def build_q_prompt(query: str) -> str:
    return Q_PROMPT.replace("<QUERY>", query).replace("<K>", str(K_MAX_ASPECTS))


def build_q_merge_prompt(query: str, aspects: list[str]) -> str:
    return (
        Q_MERGE_PROMPT.replace("<QUERY>", query).replace("<ASPECTS>", _aspects_text(aspects)).replace("<COUNT>", str(len(aspects))).replace("<K>", str(K_MAX_ASPECTS))
    )


def build_a_prompt(aspect_labels: list[str], units: list[SentenceUnit], paper_labels: dict[str, str]) -> str:
    """Sentences are numbered 1..M in the order of `units`; the answer's number n is `units[n - 1]` (`build_matrix`)."""
    sentences = "\n".join(f"{n}. [{paper_labels.get(u.paper_id, '?')}] {u.text}" for n, u in enumerate(units, 1))
    return A_PROMPT.replace("<ASPECTS>", _aspects_text(aspect_labels)).replace("<SENTENCES>", sentences).replace("<COUNT>", str(len(units)))


def smoothing_items(presentation: Presentation) -> list[tuple[str, list[PresentationEvidence]]]:
    """The items the smoothing step rewrites, in the order the prompt numbers them: each approach branch, then each common
    point and trade-off. The answer's `item` n is `smoothing_items(presentation)[n - 1]`."""
    items: list[tuple[str, list[PresentationEvidence]]] = []
    for item in presentation.approaches:
        for branch in item.branches:
            items.append((f"Papers of '{item.section}' that each take their own approach", branch))
    for part in (presentation.common, presentation.tradeoffs):
        for item in part:
            items.append((item.lead, item.evidence))
    return items


def smoothing_relations(presentation: Presentation) -> list[str]:
    """The relation of each smoothing item, in the order of `smoothing_items` (the edge relation that built the item)."""
    relations = ["alternative" for item in presentation.approaches for _ in item.branches]
    relations += ["support"] * len(presentation.common) + ["conflict"] * len(presentation.tradeoffs)
    return relations


def papers_block(report: ResearchReport, presentation: Presentation, with_abstract: bool) -> str:
    """The PAPERS context of the smoothing prompt: label, title and year of every paper that appears in an item, and
    the abstract (its original sentences in order) in the variant that gives it. Context only, never evidence."""
    labels = {label for _, evidence in smoothing_items(presentation) for label in (ev.label for ev in evidence)}
    sentences: dict[str, list[SentenceUnit]] = {}
    for unit in report.units:
        sentences.setdefault(unit.paper_id, []).append(unit)
    lines = []
    for ref in report.references:
        if ref.label not in labels:
            continue
        year = f" ({ref.year})" if ref.year else ""
        line = f'[{ref.label}] "{ref.title}"{year}'
        if with_abstract:
            abstract = " ".join(u.text for u in sorted(sentences.get(ref.paper_id, []), key=lambda u: u.sentence_id))
            line += f"\n  Abstract: {abstract}"
        lines.append(line)
    return "\n".join(lines) if lines else "(none)"


def build_smooth_prompt(presentation: Presentation, papers: str = "(none)", with_abstract: bool = False) -> str:
    """The items come with their relation; `papers` is the `papers_block`; the examples show abstract lines only when `with_abstract`."""
    blocks = []
    for number, ((lead, evidence), relation) in enumerate(zip(smoothing_items(presentation), smoothing_relations(presentation)), 1):
        sentences = "\n".join(f"  [{ev.label}] {ev.text}" for ev in evidence)
        blocks.append(f"{number}. Relation: {relation}. {lead}\n{sentences}")

    def example_paper(match: re.Match) -> str:
        line = match.group(1)
        return line + (f"\n  Abstract: {SMOOTH_EXAMPLE_ABSTRACTS[match.group(2)]}" if with_abstract else "")

    template = re.sub(r'^(\[(R\d)\] ".*" \(\d+\))$', example_paper, SMOOTH_PROMPT, flags=re.M)
    note = ", abstract" if with_abstract else ""
    return template.replace("<ABSTRACT_NOTE>", note).replace("<PAPERS>", papers).replace("<ITEMS>", "\n\n".join(blocks))


def build_direct_answer_prompt(query: str, aspect_labels: list[str], sections: list[OutlineSection], written_sentences: list[WriterSentence]) -> str:
    """Each section with its sub-question and the writer sentences of that section (they already carry `[Rn]` labels)."""
    blocks = []
    for section in sections:
        sentences = "\n".join(f"  {s.text}" for s in written_sentences if s.section == section.name)
        blocks.append(f"{section.name}: {section.definition}\n{sentences}")
    aspects = ", ".join(aspect_labels) if aspect_labels else "(none)"
    return DIRECT_ANSWER_PROMPT.replace("<QUERY>", query).replace("<ASPECTS>", aspects).replace("<SECTIONS>", "\n\n".join(blocks))
