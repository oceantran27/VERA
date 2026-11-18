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

Q_PROMPT_VERSION = "q0-draft"

Q_PROMPT = """### 1. ROLE
You split a user's request for a literature review into the aspects the review must cover.

### 2. INPUT
REQUEST:
<QUERY>

### 3. TASK
List the distinct aspects (topics, methods, tasks, constraints, comparisons) the request asks the review to address.
- Return at most <K> aspects. If the request is broad or holds many ideas, merge similar ideas into one aspect; never
  return more than <K>. One aspect is valid when the request asks about one thing.
- An aspect is a short noun phrase of an academic axis, not a sentence and not a question.
- "label": the aspect in English academic wording.
- "display": the aspect in the words the user used (copy their wording; the same as label if they used the same words).
- "span": a piece of the REQUEST copied exactly, character for character, that expresses the aspect. If the aspect is
  implied and no piece expresses it, use JSON null (without quotes), never the string "null". Never rewrite a span.
- Do not add aspects the request does not ask for. Do not use background knowledge about the field to add topics.

### 4. OUTPUT
One JSON object and nothing else:
{"aspects": [{"label": "...", "display": "...", "span": "..." or null}]}
"""

Q_MERGE_PROMPT_VERSION = "q-merge0-draft"

Q_MERGE_PROMPT = """### 1. ROLE
You merge the aspects of a literature-review request.

### 2. INPUT
REQUEST:
<QUERY>

ASPECTS (<COUNT> of them, the limit is <K>):
<ASPECTS>

### 3. TASK
Return at most <K> aspects. Merge aspects that depend on a main aspect, or that name two parts of one idea, into one aspect
with a wider label (for example "latency on CPU" and "latency on GPU" become "hardware latency"). Do not drop an aspect:
every input aspect must be covered by one output aspect. "span" stays a piece of the REQUEST copied exactly, or null;
for a merged aspect use the span of its main aspect.

### 4. OUTPUT
One JSON object and nothing else:
{"aspects": [{"label": "...", "display": "...", "span": "..." or null}]}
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

SMOOTH_PROMPT_VERSION = "s0-draft"

SMOOTH_PROMPT = """### 1. ROLE
You rewrite sentences taken from paper abstracts into neutral third-person academic prose.

### 2. INPUT
Items; each has a lead (what the items show) and numbered source sentences, each with its paper label:
<ITEMS>

### 3. TASK
For each item write ONE or TWO sentences that restate its source sentences.
- Use only the content of the source sentences. Do not add a fact, number, method name, comparison or judgment that is not
  in them. Keep every number and name as written.
- Third person: "We propose X" becomes "[R2] proposes X". Replace "this paper", "in this work" by the label of the paper.
- Join two papers with a connective only when the sentences support the contrast or the likeness ("while", "whereas",
  "likewise"). When they do not, write two plain sentences.
- Put the paper's label [Rn] right after the clause it supports. Use only labels that appear in the item.
- If a source sentence states only a goal and no method, say it states a goal; do not invent the method.

### 4. OUTPUT
One JSON object and nothing else, one row per item in the given order:
{"items": [{"item": 1, "text": "..."}]}
"""

DIRECT_ANSWER_PROMPT_VERSION = "d0-draft"

DIRECT_ANSWER_PROMPT = """### 1. ROLE
You write a short executive summary of a literature review.

### 2. INPUT
REQUEST:
<QUERY>

ASPECTS: <ASPECTS>

SECTIONS OF THE REVIEW (name, sub-question, and its written sentences with labels):
<SECTIONS>

### 3. TASK
Write 3 to 5 sentences that answer the request from the sections only.
- Every claim must be stated in a sentence of the sections; cite the same labels [Rn] that sentence cites. Do not add a
  fact, number or method, and do not use background knowledge.
- Neutral third person, no "we". Do not say what the research community agrees on; say what the cited papers do.
- If an aspect has no sentence in the sections, write one sentence saying the given papers do not address it.

### 4. OUTPUT
One JSON object and nothing else:
{"summary": "..."}
"""


def _aspects_text(labels: list[str]) -> str:
    return "\n".join(f"- {label}" for label in labels)


def build_q_prompt(query: str) -> str:
    return Q_PROMPT.replace("<QUERY>", query).replace("<K>", str(K_MAX_ASPECTS))


def build_q_merge_prompt(query: str, aspects: list[dict]) -> str:
    lines = "\n".join(f'- label: {a["label"]} | display: {a.get("display", "")} | span: {a.get("span")}' for a in aspects)
    return (
        Q_MERGE_PROMPT.replace("<QUERY>", query).replace("<ASPECTS>", lines).replace("<COUNT>", str(len(aspects))).replace("<K>", str(K_MAX_ASPECTS))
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
