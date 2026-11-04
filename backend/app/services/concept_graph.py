from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Union

from pydantic import BaseModel, Field, RootModel

from app.config import Settings
from app.llm import complete_text, parse_json_payload
from app.models import CanonicalConcept, ConceptDraft, ConceptsDraft, EntityMention, SentenceUnit

# Bump when the prompt below, the validation rules or the block logic change: it invalidates cached graphs
# (DEC-ARCH-24, DEC-ARCH-25, DEC-ARCH-28).
CONCEPTS_PROMPT_VERSION = "v5"
CONCEPTS_ATTEMPTS = 2  # unsourced heuristic, same as the other LLM steps

CONCEPT_TYPES = ("Method", "Task")

# (prompt) -> raw answer text. Synchronous; tests inject fakes.
LLMCall = Callable[[str], str]

CONCEPTS_PROMPT = """### 1. ROLE
You are a Senior Computational Ontologist and Scholarly Knowledge Graph Specialist expert in concept coreference resolution and scientific taxonomy induction.

### 2. TASK
Given academic text propositions with code-marked <<TYPE>> mentions, perform two coordinated operations:
1. Coreference Clustering: Group all mentions that refer to the same underlying <<TYPE>> into canonical concept clusters.
2. Taxonomic Hierarchy Resolution: Establish directed parent-child links between these concepts based on semantic entailment, forming a Directed Acyclic Graph (DAG).

### 3. CONTEXT
- Input: Academic computer-science propositions containing pre-marked entity mentions of type <<TYPE>>.
- Input Structure: The text is presented under the INPUT section as a JSON array of objects, where each object has:
  - "id": an integer identifier of the proposition unit (1 to X),
  - "paper": the document identifier (e.g., "Paper 1"),
  - "text": the proposition text with pre-located <<TYPE>> mentions tagged as <m id="K">surface text</m>.
- Pre-marked Mentions: Every <<TYPE>> mention has been pre-located deterministically by code, where K is a unique integer ID. Mentions of other types are not marked and serve solely as background context.
<<IDS>>
<<EXISTING>>

### 4. INSTRUCTION
Strictly enforce the following scientific constraints and invariants:
1. ID Completeness & Uniqueness: Every marked ID in the target list MUST appear in EXACTLY ONE concept. Never omit an ID, never duplicate an ID across concepts, and never introduce unmentioned IDs.
2. Canonical Name Invariant: The "name" of each concept MUST be copied character-for-character from the exact surface string of one of its member mentions. Do not normalize, paraphrase, or invent abstract umbrella terms.
3. Scholarly Coreference Criterion: Two mentions belong to the same concept if they designate the same <<TYPE>> within the scientific discourse, allowing for subtle lexical variants, abbreviations defined in the abstract, or singular/plural forms (e.g., "CRF model" and "CRF tagger").
4. Semantic Entailment Hierarchy (Parent Criterion): Concept A is a parent of Concept B IF AND ONLY IF a reference to B logically entails a reference to A.
   - Example (Method): Invoking "BERT" entails invoking a "neural language model", so "neural language model" is a parent of "BERT".
   - Non-example: "BERT" does not entail "RoBERTa"; they are parallel peers (co-hyponyms) sharing a common parent, not parent and child.
   - Example (Task): "named entity recognition" entails "information extraction" (parent: "information extraction").
5. Structural Validity (DAG):
   - A concept can NEVER list itself as a parent.
   - Parent links must NEVER form a cycle.
   - Roots & Singletons: A concept with no broader hypernym in the provided text must have an empty parent list `[]`. Isolated mentions form singleton concepts with `parents: []`.

### 5. INTERNAL VERIFICATION
Before generating output, internally verify each of the following:
1. Confirm the target ID list and ensure all marked IDs are accounted for exactly once.
2. Verify coreference clustering: polysemous terms are distinguished and true variants are grouped.
3. Verify directional entailment: parents are strictly broader hypernym concepts logically entailed by children.
4. Verify structural integrity: no cycles exist, and all concept names are verbatim substrings of their member mentions.
Do NOT output your verification steps, planning, or reasoning.

### 6. OUTPUT FORMAT
Output strictly ONE JSON array of concept objects matching the schema:
[
  {
    "id": "c1",
    "name": "<exact text of a member mention>",
    "mentions": [<int>, ...],
    "parents": ["<parent concept id>", ...]
  }
]

### 7. EXAMPLE

Example 1 (Method):
INPUT:
[
  {"id": 1, "paper": "Paper 1", "text": "We tag entities with a <m id=\\"1\\">CRF model</m> over <m id=\\"2\\">BERT</m> features."},
  {"id": 2, "paper": "Paper 2", "text": "A <m id=\\"3\\">CRF tagger</m> is compared with a <m id=\\"4\\">neural language model</m> baseline."},
  {"id": 3, "paper": "Paper 2", "text": "<m id=\\"5\\">RoBERTa</m> reaches the best score."}
]
Output:
[
  {"id": "c1", "name": "CRF model", "mentions": [1, 3], "parents": []},
  {"id": "c2", "name": "neural language model", "mentions": [4], "parents": []},
  {"id": "c3", "name": "BERT", "mentions": [2], "parents": ["c2"]},
  {"id": "c4", "name": "RoBERTa", "mentions": [5], "parents": ["c2"]}
]

Example 2 (Task):
INPUT:
[
  {"id": 1, "paper": "Paper 1", "text": "<m id=\\"1\\">Named entity recognition</m> is a core step of <m id=\\"2\\">information extraction</m>."},
  {"id": 2, "paper": "Paper 2", "text": "We study <m id=\\"3\\">named-entity recognition</m> on clinical notes and <m id=\\"4\\">machine translation</m> of abstracts."}
]
Output:
[
  {"id": "c1", "name": "Named entity recognition", "mentions": [1, 3], "parents": ["c2"]},
  {"id": "c2", "name": "information extraction", "mentions": [2], "parents": []},
  {"id": "c3", "name": "machine translation", "mentions": [4], "parents": []}
]

### 8. STOP CONDITION
Terminate generation immediately upon closing the JSON array with "]". Do NOT append any post-hoc commentary, markdown backticks, or trailing explanations.
### INPUT
<<INPUT>>
"""

_EXISTING_BLOCK = """
### INPUT: EXISTING CONCEPTS
Concepts already built from other mentions of these abstracts are listed below. The text units under INPUT are only the propositions that contain the ids to place now. Place each id to place: either add it to an existing concept by repeating that concept's id (name and parents may be left as they are) or create a new concept with a new id that is not in the list. A new or repeated concept may list existing concept ids as parents.
<<LIST>>
"""

# Two-step P3 (DEC-ARCH-30): step 1 only clusters mentions of one meaning, step 2 links the clusters' names to parents.
# Bump the version when either prompt or the step logic changes: it invalidates cached two-step graphs.
CONCEPTS_TWO_STEP_VERSION = "ts3"
# Mentions per clustering call when CONCEPTS_BLOCK_SIZE is 0. Unsourced heuristic: the two re-ask calls of the Q04
# rerun (7-9 ids) were coherent, the calls over 66 and 119 ids were not (evidence.md section 3.10).
TWO_STEP_BLOCK_SIZE = 25
# Existing concepts shown per marked id to a later clustering block. Heuristic borrowed from RAILS (top-K = 5 labels per
# item, support tickets, arXiv 2609.24464); not validated for scientific concepts.
CLUSTER_CANDIDATES_PER_ID = 5

CLUSTER_PROMPT = """### 1. ROLE
You are a Senior Scholarly Knowledge Graph Specialist expert in cross-document concept coreference resolution.

### 2. TASK
Given academic text propositions with code-marked <<TYPE>> mentions, group the marked ids that name the same underlying <<TYPE>>. Do only the grouping: build no hierarchy and create no parent concepts.

### 3. CONTEXT
- Input: Academic computer-science propositions containing pre-marked entity mentions of type <<TYPE>>.
- Input Structure: The text is presented under the INPUT section as a JSON array of objects, where each object has:
  - "id": an integer identifier of the proposition unit (1 to X),
  - "paper": the document identifier (e.g., "Paper 1"),
  - "text": the proposition text with pre-located <<TYPE>> mentions tagged as <m id="K">surface text</m>.
- Pre-marked Mentions: Every <<TYPE>> mention has been pre-located by code, where K is a unique integer ID. Mentions of other types are not marked and serve solely as background context.
- Two kinds of numbers: the "id" of a proposition only numbers the proposition. Only the K inside <m id="K"> is a mention id, and only mention ids go into "mentions".
<<IDS>>
<<EXISTING>>

### 4. INSTRUCTION
1. ID Completeness & Uniqueness: Every marked ID in the target list MUST appear in EXACTLY ONE concept. Never omit an ID, never list an ID in two concepts, and never introduce unmentioned IDs.
2. Same-Concept Test: Two mentions belong to the same concept when a reader looking for papers on one would accept papers that use the other, and the reverse. This holds whatever the wording: casing or hyphenation, singular or plural, a synonym, or an abbreviation and its expansion, even when they come from different papers.
3. Different-Concept Test: When searching for one mention would be flooded by papers on variants that the other mention does not cover, they are different concepts. Keep apart: a broader term and a narrower one (e.g. "neural language model" and "BERT"); parallel peers (e.g. "BERT" and "RoBERTa"); a model and its version, size or training variant (e.g. "ResNet-50" and "ResNet-152"); a system and an extension of it that adds a component; a method and the task it is applied to.
4. Abbreviations: Join an abbreviation to an expansion only when the expansion is also among the marked mentions or is written next to the abbreviation in the text. Do not guess what an abbreviation stands for.
5. One Wording, One Sense: Identical wording is one concept unless the propositions clearly show different senses (e.g. "information extraction" as a language-processing task and as pulling values out of spatial data); then each sense is its own concept. An ID that is tagged in several places is placed once.
6. No Topic Buckets: Never create a concept whose purpose is to hold other concepts, and never put an ID into a concept only because that concept names the general topic the papers share. A broad topic term keeps only the IDs that are that term.
7. Canonical Name Invariant: The "name" of each concept MUST be copied character-for-character from the surface text of one of its member mentions.
8. Singletons: A mention that matches no other becomes its own concept.

### 5. INTERNAL VERIFICATION
Before generating output, internally verify that every target ID appears exactly once, that each concept holds one meaning only, and that every name is a verbatim member text. Do NOT output your verification steps, planning, or reasoning.

### 6. OUTPUT FORMAT
Output strictly ONE JSON array of concept objects matching the schema:
[
  {
    "id": "c1",
    "name": "<exact text of a member mention>",
    "mentions": [<int>, ...]
  }
]

### 7. EXAMPLE

Example 1 (Method):
INPUT:
[
  {"id": 1, "paper": "Paper 1", "text": "We fine-tune <m id=\\"1\\">T5-small</m> and <m id=\\"2\\">T5-large</m> on the summarization data."},
  {"id": 2, "paper": "Paper 2", "text": "<m id=\\"3\\">Support vector machines (SVM)</m> are compared with a <m id=\\"4\\">linear SVM</m>."},
  {"id": 3, "paper": "Paper 3", "text": "An <m id=\\"5\\">SVM</m> classifier is trained on tf-idf features."}
]
Output:
[
  {"id": "c1", "name": "T5-small", "mentions": [1]},
  {"id": "c2", "name": "T5-large", "mentions": [2]},
  {"id": "c3", "name": "Support vector machines (SVM)", "mentions": [3, 5]},
  {"id": "c4", "name": "linear SVM", "mentions": [4]}
]

Example 2 (Task):
INPUT:
[
  {"id": 1, "paper": "Paper 1", "text": "<m id=\\"1\\">Sentiment analysis</m> of reviews needs <m id=\\"2\\">aspect extraction</m>."},
  {"id": 2, "paper": "Paper 1", "text": "We test <m id=\\"1\\">Sentiment analysis</m> on two corpora and on <m id=\\"3\\">fake review detection</m>."},
  {"id": 3, "paper": "Paper 2", "text": "We report <m id=\\"4\\">named entity recognition</m> results, and <m id=\\"5\\">NER</m> scores are higher on clinical notes."}
]
Output:
[
  {"id": "c1", "name": "Sentiment analysis", "mentions": [1]},
  {"id": "c2", "name": "aspect extraction", "mentions": [2]},
  {"id": "c3", "name": "fake review detection", "mentions": [3]},
  {"id": "c4", "name": "named entity recognition", "mentions": [4, 5]}
]

Example 3 (Method, a later block; the concepts of earlier blocks are listed as `id: name | sentence`):
Listed concepts:
- b1-c3: Support vector machines (SVM) | "Support vector machines (SVM) are compared with a linear SVM."
- b1-c4: linear SVM | "Support vector machines (SVM) are compared with a linear SVM."
INPUT:
[
  {"id": 1, "paper": "Paper 4", "text": "A <m id=\\"6\\">support vector machine</m> reaches 91% accuracy on the test set."},
  {"id": 2, "paper": "Paper 4", "text": "We also try a <m id=\\"7\\">kernel SVM</m> and a <m id=\\"8\\">linear SVM</m>."}
]
Ids in this block: 6, 7, 8.
Output:
[
  {"id": "b1-c3", "name": "Support vector machines (SVM)", "mentions": [6]},
  {"id": "c1", "name": "kernel SVM", "mentions": [7]},
  {"id": "b1-c4", "name": "linear SVM", "mentions": [8]}
]

### 8. STOP CONDITION
Terminate generation immediately upon closing the JSON array with "]". Do NOT append any commentary, markdown backticks, or trailing explanations.
### INPUT
<<INPUT>>
"""

_EXISTING_BLOCK_CLUSTER = """
### INPUT: EXISTING CONCEPTS
Concepts already built from other mentions of these abstracts are listed below, each as `id: name` and, when available, one sentence that uses it. The text units under INPUT are only the propositions that contain the ids to place now. Prefer joining: when a mention names the same concept as a listed one (Same-Concept Test above), put its id into that concept by repeating the concept's id exactly as listed (for example b1-c4) with the listed name. Create a new concept, with a short new id such as c1, c2 (numbering restarts in every block), only when no listed concept matches. Put only ids of this block in "mentions".
<<LIST>>
"""

TREE_PROMPT = """### 1. ROLE
You are a Senior Computational Ontologist expert in scientific taxonomy induction.

### 2. TASK
Given a list of <<TYPE>> concepts (an id and a name each), link every concept to its broader parent concepts taken from the same list.

### 3. CONTEXT
- Input: a JSON array of objects {"id": "...", "name": "..."} under the INPUT section. The concepts come from several papers about one research question; only names are given, no sentences. Read each name in its usual computer-science sense and link only when that sense makes the relation certain.

### 4. INSTRUCTION
1. Kind-of Test: Concept A is a parent of Concept B IF AND ONLY IF the sentence "every B is a kind of A" is true, so a reference to B entails a reference to A (e.g. "ResNet-50" entails "convolutional neural network"; "machine reading comprehension" entails "question answering"). Two kinds of the same thing are peers, not parent and child.
2. Direct Parents Only: link a concept to its closest broader concept in the list. If B is a kind of C and C is a kind of A, list C for B and A for C, never A for B.
3. Not Parent and Child: a part and the whole that contains it, a technique and the task it serves, a method and the data or tool it uses, a concept and the general topic of the papers.
4. No Catch-All Parents: do not make a concept the parent of terms that are not a kind of it, even when it names the general subject of the papers. When unsure, give no parent.
5. Use only ids from the list. A concept may have no parent, one parent or several; give several only when each one passes the Kind-of Test on its own. A concept is never its own parent and the links never form a cycle.
6. List only the concepts that have at least one parent.

### 5. INTERNAL VERIFICATION
Before generating output, internally verify each link with the sentence "every <child> is a kind of <parent>" and drop the links that fail. Do NOT output your verification steps, planning, or reasoning.

### 6. OUTPUT FORMAT
Output strictly ONE JSON array of objects:
[
  {"id": "<child concept id>", "parents": ["<parent concept id>", ...]}
]

### 7. EXAMPLE

Example 1 (Method):
INPUT:
[
  {"id": "c1", "name": "language model"},
  {"id": "c2", "name": "neural language model"},
  {"id": "c3", "name": "BERT"},
  {"id": "c4", "name": "RoBERTa"},
  {"id": "c5", "name": "Transformer"},
  {"id": "c6", "name": "attention mechanism"},
  {"id": "c7", "name": "CRF model"}
]
Output:
[
  {"id": "c2", "parents": ["c1"]},
  {"id": "c3", "parents": ["c2", "c5"]},
  {"id": "c4", "parents": ["c2", "c5"]}
]

Example 2 (Task):
INPUT:
[
  {"id": "c1", "name": "information extraction"},
  {"id": "c2", "name": "named entity recognition"},
  {"id": "c3", "name": "relation extraction"},
  {"id": "c4", "name": "sentiment analysis"},
  {"id": "c5", "name": "machine translation"},
  {"id": "c6", "name": "low-resource machine translation"}
]
Output:
[
  {"id": "c2", "parents": ["c1"]},
  {"id": "c3", "parents": ["c1"]},
  {"id": "c6", "parents": ["c5"]}
]

### 8. STOP CONDITION
Terminate generation immediately upon closing the JSON array with "]". Do NOT append any commentary, markdown backticks, or trailing explanations.
### INPUT
<<INPUT>>
"""

_OTHER_BLOCKS_NOTE = " Other marked ids in the text belong to other blocks: leave them out of your answer."
_SHARED_IDS_NOTE = (
    " Code already found some mentions identical (the same wording, or an abbreviation and its expansion): they share"
    " one id, so one id may be tagged in several places and in several papers; place it once."
)

_JSON_PREFIX = re.compile(r"(?:^|\n)\s*(?:###\s*)?JSON:\s*", re.IGNORECASE)


def _extract_json_text(raw: str) -> str:
    match = _JSON_PREFIX.search(raw)
    if match:
        return raw[match.end() :]
    return raw


class _ConceptsPayload(RootModel[Union[list[ConceptDraft], ConceptsDraft]]):
    pass


class _ParentLink(BaseModel):
    id: str
    parents: list[str] = Field(default_factory=list)


class _ParentLinks(BaseModel):
    concepts: list[_ParentLink] = Field(default_factory=list)


class _TreePayload(RootModel[Union[list[_ParentLink], _ParentLinks]]):
    pass


def _extract_concepts(parsed: _ConceptsPayload) -> ConceptsDraft:
    if isinstance(parsed.root, list):
        return ConceptsDraft(concepts=parsed.root)
    return parsed.root


class ConceptGraphResult(BaseModel):
    concepts: list[CanonicalConcept] = Field(default_factory=list)
    units: list[SentenceUnit] = Field(default_factory=list)  # copies of the input units with `concept_id` set
    warnings: list[str] = Field(default_factory=list)
    diagnostics: dict = Field(default_factory=dict)
    graph_dropped: bool = False


# --- Marking ---


@dataclass
class _Line:
    paper_no: int
    sentence_id: int
    unit_id: str
    text: str  # unit text with the mentions of one type wrapped in <m id> tags
    ids: frozenset


@dataclass
class _Marked:
    lines: list[_Line]
    # id -> [(paper_id, unit_id, mention, unit text)] in reading order
    occurrences: dict[int, list[tuple[str, str, EntityMention, str]]]
    overlap_skipped: int = 0
    merged: int = 0  # (paper, string) pairs that share an id with another pair because of pre-grouping


@dataclass
class _Concept:
    key: str
    name: str
    mentions: list[int] = field(default_factory=list)
    parents: list[str] = field(default_factory=list)


_ABBREVIATION_END = re.compile(r"\s*\(([A-Za-z][A-Za-z0-9\-]{1,9})\)\s*$")
_ABBREVIATION_TAIL = re.compile(r"^\s*\(([A-Za-z][A-Za-z0-9\-]{1,9})\)")
_INITIALS_STOPWORDS = {"of", "and", "for", "the", "in", "on", "to", "with", "a", "an"}


def _key(text: str) -> str:
    """Normalized form of a mention string (design §3.2a): trailing parenthesis dropped, lower case, punctuation as
    spaces, a plural `s` on the last word folded."""
    base = re.sub(r"\s*\([^)]*\)\s*$", "", text.strip()).lower()
    tokens = re.sub(r"[^a-z0-9]+", " ", base).split()
    if tokens and len(tokens[-1]) > 3 and tokens[-1].endswith("s") and not tokens[-1].endswith(("ss", "is", "us")):
        tokens[-1] = tokens[-1][:-1]
    return " ".join(tokens) or text.strip().lower()


def _is_abbreviation(short: str, long: str) -> bool:
    """`short` reads as an abbreviation of the multi-word `long` (both normalized keys): one word of 2+ letters whose
    letters occur in `long` in order, starting with the same letter."""
    expanded = long.replace(" ", "")
    if " " in short or " " not in long or len(short) < 2 or short[0] != expanded[:1]:
        return False
    rest = iter(expanded)
    return all(char in rest for char in short)


def _abbreviation_groups(units_by_paper: dict[str, list[SentenceUnit]], entity_type: str) -> Callable[[str], str]:
    """Union-find over normalized keys of one type. Two keys join when the same text says it ("Naive Bayes (NB)" as a
    mention, or "(NB)" right after the mention in the unit) or when an upper-case token of 2-6 characters is the
    initials of a multi-word key. Returns the representative key of a key."""
    parent: dict[str, str] = {}

    def find(key: str) -> str:
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def join(a: str, b: str) -> None:
        parent[find(a)] = find(b)

    def acronym(token: str) -> bool:
        return sum(char.isupper() for char in token) >= 2

    mentions = [
        (unit, mention)
        for units in units_by_paper.values()
        for unit in units
        for mention in unit.mentions
        if mention.entity_type == entity_type
    ]
    multi_word = {_key(mention.text) for _, mention in mentions if " " in _key(mention.text)}
    for unit, mention in mentions:
        long_key = _key(mention.text)
        find(long_key)
        written = _ABBREVIATION_END.search(mention.text) or _ABBREVIATION_TAIL.match(unit.text[mention.span[1] :])
        if written and acronym(written.group(1)) and _is_abbreviation(_key(written.group(1)), long_key):
            join(long_key, _key(written.group(1)))
        text = mention.text.strip()
        if re.fullmatch(r"[A-Za-z0-9]{2,6}", text) and acronym(text):
            for candidate in multi_word:
                initials = "".join(w[0] for w in candidate.split() if w not in _INITIALS_STOPWORDS)
                if initials == long_key:
                    join(candidate, long_key)
    return find


def _mark(units_by_paper: dict[str, list[SentenceUnit]], entity_type: str, pregroup: bool = False) -> _Marked:
    """Wrap every mention of `entity_type` in `<m id="N">` (design §3.2). Ids increase across papers and are shared by
    the same (paper, surface string); with `pregroup` also by every string with the same normalized key or the same
    abbreviation group, in any paper (design §3.2a). Mentions of other types stay plain text."""
    lines: list[_Line] = []
    occurrences: dict[int, list[tuple[str, str, EntityMention, str]]] = {}
    id_of: dict[tuple[str, str], int] = {}
    group_of = _abbreviation_groups(units_by_paper, entity_type) if pregroup else None
    pairs: set[tuple[str, str]] = set()
    skipped = 0
    for paper_no, (paper_id, units) in enumerate(units_by_paper.items(), start=1):
        for unit in units:
            pieces: list[str] = []
            cursor = 0
            ids: set[int] = set()
            for mention in sorted((m for m in unit.mentions if m.entity_type == entity_type), key=lambda m: m.span):
                start, end = mention.span
                if start < cursor:  # P2 already keeps the longest span of an overlap; skip defensively
                    skipped += 1
                    continue
                identity = (paper_id, mention.text) if group_of is None else ("", group_of(_key(mention.text)))
                pairs.add((paper_id, mention.text))
                mention_id = id_of.setdefault(identity, len(id_of) + 1)
                occurrences.setdefault(mention_id, []).append((paper_id, unit.unit_id, mention, unit.text))
                pieces.append(unit.text[cursor:start])
                pieces.append(f'<m id="{mention_id}">{unit.text[start:end]}</m>')
                cursor = end
                ids.add(mention_id)
            pieces.append(unit.text[cursor:])
            lines.append(_Line(paper_no, unit.sentence_id, unit.unit_id, "".join(pieces), frozenset(ids)))
    return _Marked(
        lines=lines,
        occurrences=occurrences,
        overlap_skipped=skipped,
        merged=len(pairs) - len(id_of) if group_of is not None else 0,
    )


def _render(lines: list[_Line]) -> str:
    payload = [
        {"id": i, "paper": f"Paper {line.paper_no}", "text": line.text}
        for i, line in enumerate(lines, start=1)
    ]
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _build_prompt(
    entity_type: str, lines: list[_Line], ids_note: str, existing: str = "", template: str = CONCEPTS_PROMPT
) -> str:
    return (
        template.replace("<<TYPE>>", entity_type)
        .replace("<<IDS>>", ids_note)
        .replace("<<EXISTING>>", existing)
        .replace("<<INPUT>>", _render(lines))
    )


def _ids_note(ids: list[int]) -> str:
    return f"The marked ids to place are: {', '.join(str(i) for i in ids)}."


# --- Validation (design §3.5); every rule repairs and counts instead of failing ---


def _apply(
    draft: ConceptsDraft,
    valid_ids: set[int],
    state: dict[str, _Concept],
    assigned: set[int],
    counters: dict,
    prefix: str = "",
) -> None:
    """Add the answer to `state`. With a `prefix` (the two-step graph) an id that is not already a concept of an earlier
    block is a new concept and gets the block prefix: the model restarts its numbering (c1, c2, ...) in every block,
    and without the prefix those ids would join unrelated concepts of earlier blocks."""
    for item in draft.concepts:
        key = item.id.strip()
        if prefix and key not in state:
            key = prefix + key
        concept = state.get(key)
        if concept is None:
            concept = state[key] = _Concept(key=key, name=item.name)
        for mention_id in item.mentions:
            if mention_id not in valid_ids:
                counters["unknown_id"] += 1
            elif mention_id in assigned:
                counters["duplicate_id"] += 1
            else:
                assigned.add(mention_id)
                concept.mentions.append(mention_id)
        for parent in item.parents:
            parent = parent.strip()
            if parent not in concept.parents:
                concept.parents.append(parent)


def _reaches(parents: dict[str, list[str]], start: str, target: str) -> bool:
    seen: set[str] = set()
    stack = [start]
    while stack:
        current = stack.pop()
        if current == target:
            return True
        if current not in seen:
            seen.add(current)
            stack.extend(parents.get(current, []))
    return False


def _member_name(concept: _Concept, marked: _Marked) -> str:
    texts = Counter(occ[2].text for mention_id in concept.mentions for occ in marked.occurrences[mention_id])
    return min(texts, key=lambda text: (-texts[text], len(text), text))


def _finalize(state: dict[str, _Concept], marked: _Marked, counters: dict, warnings: list[str]) -> list[_Concept]:
    """Drop empty concepts, fix names, drop bad parents, break cycles; keeps the answer order."""
    concepts: list[_Concept] = []
    for concept in state.values():
        if not concept.mentions:
            counters["empty_concept"] += 1
            continue
        member_texts = {occ[2].text for mention_id in concept.mentions for occ in marked.occurrences[mention_id]}
        if concept.name not in member_texts:
            counters["name_fixed"] += 1
            concept.name = _member_name(concept, marked)
        concepts.append(concept)

    keys = {concept.key for concept in concepts}
    parents: dict[str, list[str]] = {}
    for concept in concepts:
        kept: list[str] = []
        for parent in concept.parents:
            if parent not in keys or parent == concept.key:
                counters["bad_parent"] += 1
            elif _reaches(parents, parent, concept.key):
                counters["cycle_edges"] += 1
                warnings.append(f"Concept graph: removed parent edge {concept.key} -> {parent} that closes a cycle.")
            else:
                kept.append(parent)
        concept.parents = kept
        parents[concept.key] = kept
    return concepts


def _renumber(entity_type: str, concepts: list[_Concept]) -> list[_Concept]:
    """Deterministic ids `method-1`, `task-1`, ... in answer order (stable across cache hits)."""
    prefix = entity_type.lower()
    new_key = {concept.key: f"{prefix}-{index}" for index, concept in enumerate(concepts, start=1)}
    return [
        _Concept(key=new_key[c.key], name=c.name, mentions=list(c.mentions), parents=[new_key[p] for p in c.parents])
        for c in concepts
    ]


# --- Cache ---

_CACHE_LOCK = threading.Lock()


def _cache_key(model: str, entity_type: str, marked: _Marked, block_size: int, mode: str = "") -> str:
    digest = hashlib.sha1(_render(marked.lines).encode("utf-8")).hexdigest()
    suffix = f"|{mode}" if mode else ""
    return hashlib.sha1(
        f"{CONCEPTS_PROMPT_VERSION}|{model}|{entity_type}|{block_size}|{digest}{suffix}".encode("utf-8")
    ).hexdigest()


def _load_cached(path: Optional[str], key: str) -> Optional[dict]:
    if not path or not os.path.exists(path):
        return None
    with _CACHE_LOCK, open(path, "r", encoding="utf-8") as handle:
        return json.load(handle).get(key)


def _store_cached(path: Optional[str], key: str, model: str, record: dict) -> None:
    if not path:
        return
    target = Path(path)
    with _CACHE_LOCK:
        cache: dict = {}
        if target.exists():
            try:
                cache = json.loads(target.read_text(encoding="utf-8"))
            except ValueError:  # corrupt cache file: start a fresh one
                cache = {}
        cache[key] = {"model": model, "prompt_version": CONCEPTS_PROMPT_VERSION, **record}
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(target)


def _from_cache(rows: list[dict], marked: _Marked) -> list[_Concept]:
    concepts = [_Concept(key=r["id"], name=r["name"], mentions=list(r["mentions"]), parents=list(r["parents"])) for r in rows]
    placed = sorted(mention_id for concept in concepts for mention_id in concept.mentions)
    if placed != sorted(marked.occurrences):
        raise ValueError("cached concepts do not cover the marked mentions exactly once")
    return concepts


# --- One entity type ---


@dataclass
class _TypeResult:
    entity_type: str
    marked: _Marked
    concepts: list[_Concept] = field(default_factory=list)
    counters: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    failed: bool = False


def _new_counters() -> dict:
    return {
        "prompt_chars": 0,
        "calls": 0,
        "cache_hit": False,
        "unknown_id": 0,
        "duplicate_id": 0,
        "empty_concept": 0,
        "name_fixed": 0,
        "bad_parent": 0,
        "cycle_edges": 0,
        "missing_first_pass": 0,
        "missing_after_reask": 0,
        "reask_failed": False,
        "blocks": 0,
        "blocks_failed": 0,
    }


def _blocks(ids: list[int], block_size: int) -> list[list[int]]:
    """Consecutive blocks of `block_size` ids in reading order; 0 (or a short list) is one block (DEC-ARCH-28)."""
    if block_size <= 0 or len(ids) <= block_size:
        return [ids]
    return [ids[start : start + block_size] for start in range(0, len(ids), block_size)]


def _listing(state: dict[str, _Concept], marked: _Marked) -> str:
    existing = _finalize({k: _copy(c) for k, c in state.items()}, marked, _new_counters(), [])
    return "\n".join(f"- {c.key}: {c.name}" for c in existing)


def _concept_tokens(text: str) -> set[str]:
    return {token for token in _key(text).split() if token not in _INITIALS_STOPWORDS and len(token) > 1}


def _cluster_listing(state: dict[str, _Concept], marked: _Marked, block: list[int]) -> str:
    """Existing concepts shown to a later clustering block of the two-step graph (design 3.3b): `id: name | sentence`,
    the sentence being the unit of the concept's first mention, verbatim. A concept is a candidate for a marked id of the
    block when one of its member texts shares a word with the id's texts, or one is the abbreviation of the other. Each
    id keeps its `CLUSTER_CANDIDATES_PER_ID` best candidates; when the concepts built so far are no more than that many
    per id of the block, all are shown. Best matches come first, ties keep the answer order. Empty when nothing is
    listed."""
    existing = _finalize({k: _copy(c) for k, c in state.items()}, marked, _new_counters(), [])
    texts = {c.key: {occ[2].text for i in c.mentions for occ in marked.occurrences[i]} for c in existing}
    best: dict[str, int] = {}
    chosen: set[str] = set()
    for mention_id in block:
        own = {occ[2].text for occ in marked.occurrences[mention_id]}
        own_tokens = set().union(*(_concept_tokens(t) for t in own))
        own_keys = {_key(t) for t in own}
        ranked: list[tuple[int, int, str]] = []
        for index, concept in enumerate(existing):
            score = 0
            for text in texts[concept.key]:
                key = _key(text)
                abbreviation = any(_is_abbreviation(a, key) or _is_abbreviation(key, a) for a in own_keys)
                score = max(score, len(own_tokens & _concept_tokens(text)) + (2 if abbreviation else 0))
            if score:
                ranked.append((-score, index, concept.key))
        ranked.sort()
        for negative, _, key in ranked[:CLUSTER_CANDIDATES_PER_ID]:
            chosen.add(key)
            best[key] = max(best.get(key, 0), -negative)
    shown = existing if len(existing) <= CLUSTER_CANDIDATES_PER_ID * len(block) else [c for c in existing if c.key in chosen]
    shown = sorted(shown, key=lambda c: -best.get(c.key, 0))
    return "\n".join(
        f"- {c.key}: {c.name} | {json.dumps(marked.occurrences[c.mentions[0]][0][3], ensure_ascii=False)}" for c in shown
    )


def _run_block(
    entity_type: str,
    marked: _Marked,
    block: list[int],
    partial: bool,
    state: dict[str, _Concept],
    assigned: set[int],
    counters: dict,
    warnings: list[str],
    llm: LLMCall,
    cluster: bool = False,
    block_no: int = 1,
) -> Optional[Exception]:
    """Place the ids of one block into `state` (design §3.5). Returns the last error when no attempt was usable, else
    None; the re-ask for ids missing from the answer is best effort. `cluster` uses the grouping-only prompt of the
    two-step graph (no parents)."""
    block_ids = set(block)
    prefix = f"b{block_no}-" if cluster else ""
    template = CLUSTER_PROMPT if cluster else CONCEPTS_PROMPT
    existing_block = _EXISTING_BLOCK_CLUSTER if cluster else _EXISTING_BLOCK
    note = (_OTHER_BLOCKS_NOTE if partial else "") + (_SHARED_IDS_NOTE if marked.merged else "")
    if cluster:
        listing = _cluster_listing(state, marked, block)
        existing = existing_block.replace("<<LIST>>", listing) if listing else ""
    else:
        existing = existing_block.replace("<<LIST>>", _listing(state, marked)) if state else ""
    lines = [line for line in marked.lines if line.ids & block_ids]
    prompt = _build_prompt(entity_type, lines, _ids_note(block) + note, existing, template)

    last_error: Optional[Exception] = None
    for _ in range(CONCEPTS_ATTEMPTS):
        attempt_state = {k: _copy(c) for k, c in state.items()}
        attempt_assigned = set(assigned)
        attempt_counters = _new_counters()
        try:
            counters["calls"] += 1
            counters["prompt_chars"] += len(prompt)
            draft = _extract_concepts(parse_json_payload(_extract_json_text(llm(prompt)), _ConceptsPayload))
            _apply(draft, block_ids, attempt_state, attempt_assigned, attempt_counters, prefix)
            if attempt_assigned == assigned:
                raise ValueError("answer places none of the marked mention ids")
        except Exception as exc:  # bad JSON / schema / unusable answer / transient LLM error: counts as an attempt
            last_error = exc
            continue
        state.clear()
        state.update(attempt_state)
        assigned.update(attempt_assigned)
        for name in ("unknown_id", "duplicate_id"):
            counters[name] += attempt_counters[name]
        last_error = None
        break
    if last_error is not None:
        return last_error

    missing = sorted(block_ids - assigned)
    counters["missing_first_pass"] += len(missing)
    if missing:  # one smaller call for the unplaced ids (design §3.5b)
        reask_lines = [line for line in marked.lines if line.ids & set(missing)]
        reask_prompt = _build_prompt(
            entity_type,
            reask_lines,
            _ids_note(missing) + note,
            existing_block.replace("<<LIST>>", _listing(state, marked)),
            template,
        )
        try:
            counters["calls"] += 1
            counters["prompt_chars"] += len(reask_prompt)
            draft = _extract_concepts(parse_json_payload(_extract_json_text(llm(reask_prompt)), _ConceptsPayload))
            _apply(draft, block_ids, state, assigned, counters, prefix)
        except Exception as exc:  # what stays unplaced becomes singletons
            counters["reask_failed"] = True
            warnings.append(f"Concept graph ({entity_type}): re-ask for missing ids failed: {exc}")
    return None


def _link_parents(
    entity_type: str, concepts: list[_Concept], marked: _Marked, counters: dict, warnings: list[str], llm: LLMCall
) -> list[_Concept]:
    """Step 2 of the two-step graph: one call over the concept names (no sentences) returns parent links. The same
    repairs as the one-step graph apply (unknown or own parent dropped, cycle edge removed). A call that stays
    unusable after `CONCEPTS_ATTEMPTS` attempts leaves the concepts without parents: the grid still works, only its
    roll-up to broader concepts is missing."""
    counters["tree_calls"] = 0
    counters["tree_failed"] = False
    counters["tree_links"] = 0
    if len(concepts) < 2:
        return concepts
    listing = json.dumps([{"id": c.key, "name": c.name} for c in concepts], indent=2, ensure_ascii=False)
    prompt = TREE_PROMPT.replace("<<TYPE>>", entity_type).replace("<<INPUT>>", listing)
    last_error: Optional[Exception] = None
    for _ in range(CONCEPTS_ATTEMPTS):
        counters["calls"] += 1
        counters["tree_calls"] += 1
        counters["prompt_chars"] += len(prompt)
        try:
            parsed = parse_json_payload(_extract_json_text(llm(prompt)), _TreePayload).root
        except Exception as exc:  # bad JSON / schema / transient LLM error: counts as an attempt
            last_error = exc
            continue
        links = parsed if isinstance(parsed, list) else parsed.concepts
        by_key = {c.key: c for c in concepts}
        for link in links:
            child = by_key.get(link.id.strip())
            if child is None:
                counters["unknown_id"] += 1
                continue
            for parent in link.parents:
                parent = parent.strip()
                if parent not in child.parents:
                    child.parents.append(parent)
        last_error = None
        break
    if last_error is not None:
        counters["tree_failed"] = True
        warnings.append(
            f"Concept graph ({entity_type}): parent links unusable after {CONCEPTS_ATTEMPTS} attempts, concepts kept "
            f"without parents: {last_error}"
        )
        return concepts
    linked = _finalize({c.key: c for c in concepts}, marked, counters, warnings)
    counters["tree_links"] = sum(len(c.parents) for c in linked)
    return linked


def _run_type(
    units_by_paper: dict[str, list[SentenceUnit]], entity_type: str, settings: Settings, model: str, llm: LLMCall
) -> _TypeResult:
    marked = _mark(units_by_paper, entity_type, settings.concepts_pregroup)
    result = _TypeResult(entity_type=entity_type, marked=marked, counters=_new_counters())
    result.counters["mentions"] = len(marked.occurrences)
    result.counters["pregroup_merged"] = marked.merged
    result.counters["overlap_skipped"] = marked.overlap_skipped
    if not marked.occurrences:
        return result

    two_step = settings.concepts_two_step
    block_size = settings.concepts_block_size or (TWO_STEP_BLOCK_SIZE if two_step else 0)
    key = _cache_key(model, entity_type, marked, block_size, f"two-step-{CONCEPTS_TWO_STEP_VERSION}" if two_step else "")
    try:
        cached = _load_cached(settings.concepts_cache_path, key)
    except (OSError, ValueError) as exc:  # unreadable or corrupt cache: treat as a miss
        cached = None
        result.warnings.append(f"Concept-graph cache unreadable, regenerating: {exc}")
    if cached is not None:
        try:
            result.concepts = _from_cache(cached["concepts"], marked)
            result.counters = {**cached["counters"], "cache_hit": True}
            return result
        except (KeyError, TypeError, ValueError) as exc:
            result.warnings.append(f"Concept-graph cache entry unusable, regenerating: {exc}")

    counters = result.counters
    all_ids = sorted(marked.occurrences)
    state: dict[str, _Concept] = {}
    assigned: set[int] = set()
    blocks = _blocks(all_ids, block_size)
    counters["blocks"] = len(blocks)
    for index, block in enumerate(blocks):
        error = _run_block(
            entity_type, marked, block, len(blocks) > 1, state, assigned, counters, result.warnings, llm, two_step, index + 1
        )
        if error is None:
            continue
        message = f"LLM answer unusable after {CONCEPTS_ATTEMPTS} attempts: {error}"
        if index == 0:  # nothing anchors the later blocks: the whole type fails
            result.failed = True
            result.warnings.append(f"Concept graph ({entity_type}): {message}")
            return result
        counters["blocks_failed"] += 1  # a later block: its ids become singleton concepts
        result.warnings.append(f"Concept graph ({entity_type}): block {index + 1} of {len(blocks)} {message}")

    concepts = _finalize(state, marked, counters, result.warnings)
    placed = {mention_id for concept in concepts for mention_id in concept.mentions}
    leftover = sorted(set(all_ids) - placed)
    counters["missing_after_reask"] = len(leftover)
    for mention_id in leftover:  # decision: an id the model never placed is a singleton concept without parents
        name = marked.occurrences[mention_id][0][2].text
        concepts.append(_Concept(key=f"single-{mention_id}", name=name, mentions=[mention_id]))
    result.concepts = _renumber(entity_type, concepts)
    if two_step:
        counters["two_step"] = True
        result.concepts = _link_parents(entity_type, result.concepts, marked, counters, result.warnings, llm)
    if counters["missing_after_reask"]:
        result.warnings.append(
            f"Concept graph ({entity_type}): {counters['missing_after_reask']} mention ids stayed unplaced and became singleton concepts."
        )

    record = {
        "concepts": [{"id": c.key, "name": c.name, "mentions": c.mentions, "parents": c.parents} for c in result.concepts],
        "counters": counters,
    }
    try:
        _store_cached(settings.concepts_cache_path, key, model, record)
    except OSError as exc:
        result.warnings.append(f"Concept-graph cache not written: {exc}")
    return result


def _copy(concept: _Concept) -> _Concept:
    return _Concept(key=concept.key, name=concept.name, mentions=list(concept.mentions), parents=list(concept.parents))


# --- Entry point ---


def _assemble(
    results: list[_TypeResult], units_by_paper: dict[str, list[SentenceUnit]]
) -> tuple[list[CanonicalConcept], list[SentenceUnit], dict]:
    concepts: list[CanonicalConcept] = []
    concept_of: dict[tuple[str, str, str], str] = {}  # (entity type, paper_id, text) -> concept id
    shared = 0
    for result in results:
        for concept in result.concepts:
            occurrences = [occ for mention_id in concept.mentions for occ in result.marked.occurrences[mention_id]]
            first = result.marked.occurrences[min(concept.mentions)][0]
            concepts.append(
                CanonicalConcept(
                    concept_id=concept.key,
                    member_mentions=[occ[2].model_copy(update={"concept_id": concept.key}) for occ in occurrences],
                    definition=first[3],
                    parent_concept_ids=list(concept.parents),
                )
            )
            for paper_id, _, mention, _ in occurrences:
                concept_of[(result.entity_type, paper_id, mention.text)] = concept.key
            if len({occ[0] for occ in occurrences}) >= 2:
                shared += 1

    units: list[SentenceUnit] = []
    types_of: dict[str, set[str]] = {}
    for paper_id, paper_units in units_by_paper.items():
        for unit in paper_units:
            mentions = []
            for mention in unit.mentions:
                if mention.entity_type in CONCEPT_TYPES:
                    types_of.setdefault(mention.text, set()).add(mention.entity_type)
                concept_id = concept_of.get((mention.entity_type, paper_id, mention.text))
                mentions.append(mention.model_copy(update={"concept_id": concept_id}) if concept_id else mention)
            units.append(unit.model_copy(update={"mentions": mentions}))

    diagnostics = {
        "concepts": len(concepts),
        "multi_member_concepts": sum(1 for c in concepts if len({m.text for m in c.member_mentions}) >= 2),
        "concepts_with_parent": sum(1 for c in concepts if c.parent_concept_ids),
        "shared_concepts": shared,
        "two_type_strings": sorted(text for text, kinds in types_of.items() if len(kinds) > 1),
        **{result.entity_type.lower(): result.counters for result in results},
    }
    return concepts, units, diagnostics


def build_concept_graph(
    units_by_paper: dict[str, list[SentenceUnit]],
    settings: Settings,
    llm: Optional[LLMCall] = None,
) -> ConceptGraphResult:
    """Cluster the Method and Task mentions of all papers into concepts with parent links (DEC-ARCH-24, design §3).

    `units_by_paper` maps paper id -> units that already carry `mentions` (P2). Code marks the mentions, two parallel
    LLM calls (Method, Task) return clusters and parents, code validates and repairs the answer. A call that stays
    unusable after `CONCEPTS_ATTEMPTS` attempts drops the whole graph, with a warning. Synchronous: callers run it in
    a thread.
    """
    flat = [unit for units in units_by_paper.values() for unit in units]
    model = settings.concepts_model or settings.llm_model
    if llm is None:
        call_settings = settings.model_copy(update={"llm_model": model, "llm_temperature": 0.0})

        def llm(prompt: str) -> str:
            return complete_text(call_settings, prompt)

    with ThreadPoolExecutor(max_workers=len(CONCEPT_TYPES)) as pool:
        futures = [pool.submit(_run_type, units_by_paper, kind, settings, model, llm) for kind in CONCEPT_TYPES]
        results = [future.result() for future in futures]

    warnings = [warning for result in results for warning in result.warnings]
    if any(result.failed for result in results):
        warnings.append("Concept graph dropped for this run: the coverage grid will be skipped.")
        return ConceptGraphResult(
            units=flat,
            warnings=warnings,
            diagnostics={result.entity_type.lower(): result.counters for result in results},
            graph_dropped=True,
        )
    concepts, units, diagnostics = _assemble(results, units_by_paper)
    return ConceptGraphResult(concepts=concepts, units=units, warnings=warnings, diagnostics=diagnostics)
