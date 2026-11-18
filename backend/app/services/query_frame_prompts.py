"""DRAFT prompts of the query frame (DEC-ARCH-37, OQ-34). Nothing here is called yet: the author tunes every prompt before
any model call, and a version string is bumped when a prompt changes. Placeholders are `<NAME>` tokens filled by the
builders below with `str.replace` (the answers are JSON, so `{}` stays literal).

Steps: Q (aspects), Q-merge (join aspects above the cap), A (aspect-evidence matrix), the aspect hint of P2 naming and of
P4 (text inserted before the STOP CONDITION of `CLUSTER_OUTLINE_PROMPT` and `GROUP_WRITER_PROMPT`, not edits of them), the smoothing and the direct
answer. All answers are checked by code (`query_frame.py`); the model returns labels and numbers, never evidence.
"""
from __future__ import annotations

from app.models import OutlineSection, Presentation, PresentationEvidence, SentenceUnit, WriterSentence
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

SMOOTH_PROMPT_VERSION = "s1-draft"

SMOOTH_PROMPT = """### 1. ROLE
You are a Senior Academic Literature Editor who rewrites sentences taken from paper abstracts into neutral third-person prose for a literature review.

### 2. TASK
Given numbered ITEMS, write for EACH item one or two sentences that restate the source sentences of that item. Each source sentence comes from the abstract of one paper and is tagged with that paper's label [Rn].

### 3. CONTEXT
- Input: the items under INPUT. Each has a lead (what the item shows) and source sentences, each tagged with the label of its paper.
- Downstream use: the rewritten text is shown to the reader next to the original sentences, who checks it against them. It is a smoother way to read the evidence, not new evidence.
- The source sentences are written by the authors of each paper ("We propose ..."), so they speak in the first person.

### 4. INSTRUCTIONS (Do's & Don'ts)
DO'S:
1. [One Entry per Item]: `items` has exactly one entry for each item number, in the order given.
2. [Third Person]: Write "[R2] proposes X" instead of "We propose X". Replace "this paper", "in this work" and "our" by the paper's label.
3. [Labels]: Keep EVERY label of the item, and put each label right after the clause its sentence supports. Use only the labels of that item.
4. [Keep Facts]: Keep every number, name and term as written in the source.
5. [Connectives]: Join two papers with "while", "whereas" or "likewise" only when their sentences really contrast or agree. Otherwise write two plain clauses.

DON'TS:
1. [NO New Content]: NEVER add a fact, number, method name, comparison or judgment that is not in the source sentences.
2. [NO Invented Method]: When a source sentence states only a goal, say that the paper aims at it; do not say how.
3. [NO Consensus Claims]: NEVER say what the field agrees on; say what the cited papers do.
4. [NO Foreign Labels]: NEVER use a label that is not in the item.

### 5. CHAIN OF THOUGHT (CoT Reasoning)
Reason silently in these steps and do NOT write the reasoning in the output:
1. For each item, read each source sentence and note what its paper does, finds or aims at.
2. Check whether the sentences contrast, agree or are unrelated.
3. Write one or two third-person sentences with every label in place.
4. Check that no number, name or claim was added or lost.

### 6. OUTPUT FORMAT
Output exactly ONE valid JSON object with this schema:
{"items": [{"item": <item number>, "text": "<one or two sentences with the labels>"}]}

### 7. EXAMPLES
Example 1:
Items:
1. Papers that each take their own approach
  [R1] We freeze the pre-trained weights and train low-rank matrices in the attention layers.
  [R2] We insert small bottleneck layers into a frozen transformer.
Answer:
{"items": [{"item": 1, "text": "[R1] freezes the pre-trained weights and trains low-rank matrices in the attention layers, while [R2] inserts small bottleneck layers into a frozen transformer."}]}

Example 2:
Items:
1. Common point
  [R3] This paper aims to reduce the cost of annotation.
  [R4] We present a method that cuts the labeling effort by half.
Answer:
{"items": [{"item": 1, "text": "[R3] aims to reduce the cost of annotation, and [R4] presents a method that cuts the labeling effort by half."}]}
Note: R3 states only a goal, so no method is added.

### 8. STOP CONDITION
Output only the single JSON object starting with "{" and ending with "}". Stop immediately after the closing brace. Do not include markdown commentary, notes or explanations outside the JSON object.

### INPUT
Items:
<ITEMS>
"""

DIRECT_ANSWER_PROMPT_VERSION = "d1-draft"

DIRECT_ANSWER_PROMPT = """### 1. ROLE
You are a Senior Academic Literature Editor who writes the short opening summary of a literature review.

### 2. TASK
Given a request, its aspects and the sections of a written review, write 3 to 5 sentences that tell the reader what the cited papers say about the request.

### 3. CONTEXT
- Input: the request, the aspects it was split into, and the sections of the review under INPUT. Each section has a sub-question and its written sentences; every sentence already carries the labels [Rn] of the papers it rests on.
- The request may be the title and abstract of a paper for which the review is written. The summary covers what the CITED papers do about the aspects, not the contributions of that paper.
- Downstream use: the summary sits at the head of the review. A reader checks each claim against the section sentence it came from, so every claim must come from the sections.

### 4. INSTRUCTIONS (Do's & Don'ts)
DO'S:
1. [From the Sections]: State a claim only when a sentence of the sections states it, and cite the labels [Rn] of that sentence.
2. [Aspects]: Cover the aspects in order where the sections give something. When no sentence of the sections addresses an aspect, write one sentence saying that the given papers do not address it.
3. [Third Person]: Write about the papers ("[R3] proposes ...", "[R4] and [R7] both ..."), in neutral academic prose.
4. [Keep Facts]: Keep every number, name and term as written in the sections.

DON'TS:
1. [NO New Content]: NEVER add a fact, number, method, comparison or judgment that is not in the sections, and never use background knowledge.
2. [NO Consensus Claims]: NEVER say what the research community agrees on; say what the cited papers do.
3. [NO First Person]: NEVER write "we" or "our".
4. [NO Foreign Labels]: NEVER use a label that does not appear in the sections.

### 5. CHAIN OF THOUGHT (CoT Reasoning)
Reason silently in these steps and do NOT write the reasoning in the output:
1. For each aspect, find the section sentences that address it.
2. Pick the one or two clearest claims per aspect, with their labels.
3. Write 3 to 5 sentences in the order of the aspects.
4. Check that every claim and every label comes from the sections.

### 6. OUTPUT FORMAT
Output exactly ONE valid JSON object with this schema:
{"summary": "<3 to 5 sentences with labels>"}

### 7. EXAMPLES
Example 1:
Request: Efficient adaptation of large language models.
Aspects: low-rank weight updates; adapter modules; prompt-based tuning
Sections:
Low-Rank Updates: How are weight updates made low-rank?
  [R1] freezes the pre-trained weights and trains low-rank matrices in the attention layers.
Adapter Modules: How do methods add small modules?
  [R2] inserts small bottleneck layers into a frozen transformer.
Answer:
{"summary": "[R1] freezes the pre-trained weights and trains low-rank matrices in the attention layers. [R2] inserts small bottleneck layers into a frozen transformer. The given papers do not address prompt-based tuning."}

### 8. STOP CONDITION
Output only the single JSON object starting with "{" and ending with "}". Stop immediately after the closing brace. Do not include markdown commentary, notes or explanations outside the JSON object.

### INPUT
Request: <QUERY>
Aspects: <ASPECTS>
Sections (name: sub-question, then its sentences):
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


def build_smooth_prompt(presentation: Presentation) -> str:
    blocks = []
    for number, (lead, evidence) in enumerate(smoothing_items(presentation), 1):
        sentences = "\n".join(f"  [{ev.label}] {ev.text}" for ev in evidence)
        blocks.append(f"{number}. {lead}\n{sentences}")
    return SMOOTH_PROMPT.replace("<ITEMS>", "\n\n".join(blocks))


def build_direct_answer_prompt(query: str, aspect_labels: list[str], sections: list[OutlineSection], written_sentences: list[WriterSentence]) -> str:
    """Each section with its sub-question and the writer sentences of that section (they already carry `[Rn]` labels)."""
    blocks = []
    for section in sections:
        sentences = "\n".join(f"  {s.text}" for s in written_sentences if s.section == section.name)
        blocks.append(f"{section.name}: {section.definition}\n{sentences}")
    aspects = ", ".join(aspect_labels) if aspect_labels else "(none)"
    return DIRECT_ANSWER_PROMPT.replace("<QUERY>", query).replace("<ASPECTS>", aspects).replace("<SECTIONS>", "\n\n".join(blocks))
