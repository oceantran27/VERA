from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Callable, Optional, Union, get_args

from pydantic import BaseModel, Field, RootModel

from app.config import Settings
from app.llm import complete_text, parse_json_payload
from app.models import EntityMention, EntityType, SentenceUnit

# Version label of the prompt below (DEC-ARCH-23, DEC-ARCH-25); nothing is cached, so it keys nothing.
MENTIONS_PROMPT_VERSION = "v7"
MENTIONS_ATTEMPTS = 2

_TYPE_BY_LOWER = {name.lower(): name for name in get_args(EntityType)}
_DROPPED_TYPE = "Generic"  # kept in the label set so "this approach" is not typed Method, dropped after parsing
_PLANNING_BLOCK = re.compile(r"<planning>.*?</planning>", re.DOTALL | re.IGNORECASE)

# (prompt) -> raw answer text. Synchronous; tests inject fakes.
LLMCall = Callable[[str], str]

MENTIONS_PROMPT = """### 1. ROLE
You are a Senior Scholarly Information Extraction (SciIE) Specialist and Computational Terminologist specializing in scientific knowledge graph construction.

### 2. TASK
Find every scientific term across the units in the input JSON array, classify each into exactly ONE type from the closed set, and link each term to its unit "id":
- Identify every scientific term in every unit.
- Assign each term exactly ONE type from this closed set: Task, Method, Metric, Material, OtherScientificTerm, Generic.
- Report each term with the "id" of the unit where it occurs.

### 3. CONTEXT
- Input: An academic computer-science research abstract decomposed into a sequence of self-contained proposition-level units (SentenceUnits).
- Input Structure: The text is presented under the INPUT section as a JSON array of objects, where each object has:
  - "id": an integer identifier (1 to X),
  - "text": the verbatim text of the proposition unit.
- Scope & Downstream Usage: Each unit in the input JSON array represents a distinct factual proposition. The extracted terms in the output JSON array will be mapped back to unit identifiers and verbatim character spans to construct the downstream concept hierarchy and coverage grid.

### 4. INSTRUCTIONS

TYPES:
- Task: A problem, application, goal, or benchmark challenge being addressed (e.g., "named entity recognition", "semantic segmentation of webpages", "machine translation").
- Method: A technique, algorithm, neural architecture, statistical model, pretrained model, pipeline, or baseline system used to solve a task (e.g., "BiLSTM-CRF", "Indonesian BERT", "nucleus sampling", "contrastive learning", "ResNet-50", "LoRA").
- Metric: A quantitative evaluation metric, score, or measurement of performance (e.g., "F1 score", "accuracy", "perplexity", "latency", "BLEU").
- Material: Data artifacts, datasets, corpora, raw texts, knowledge bases, hardware/physical resources, or experimental benchmarks (e.g., "CoNLL-2003", "ImageNet", "Wikipedia dump", "NVIDIA A100 GPU").
- OtherScientificTerm: Any scientific concept, physical property, theoretical entity, or phenomenon that is not a Task, Method, Metric, or Material (e.g., "attention weights", "overfitting", "vanishing gradients", "inductive bias").
- Generic: An anaphoric or vague phrase that refers to a technical entity without naming it explicitly (e.g., "this approach", "our model", "the proposed architecture", "the baseline system"). Tag these as Generic so they are NOT typed as Method.

DO'S:
1. [Exact Verbatim Extraction]: Copy each term EXACTLY character-for-character from the unit where you report it: preserve capitalization, spelling, hyphens, and whitespace. NEVER expand acronyms, normalize plurals, or fix typos. A term that is not an exact substring of its unit is discarded.
2. [Complete Term Boundaries]: Extract the maximal meaningful scientific noun phrase (e.g., "hybrid deep learning architecture", NOT just "deep" or "architecture").
3. [Pretrained Models & Baselines are METHOD]: Type all named models, pretrained language models, checkpoints, and baselines as Method (e.g., "BERT", "RoBERTa-base", "IndoBERT", "ResNet", "SVM baseline"), NEVER as Material.
4. [Datasets & Corpora are MATERIAL]: Type named datasets, corpora, or benchmark collections as Material (e.g., "CIFAR-10", "GLUE benchmark", "Kaggle dataset").
5. [Anaphoric Phrases as GENERIC]: Type phrases such as "our method", "this framework", "the proposed model" as Generic.
6. [Multi-Unit Retention]: If a term appears in several units, report it once for each unit where it occurs.

DON'TS:
1. [NO Models as Material]: NEVER type a neural model, pretrained checkpoint, or algorithm as Material because it is used as an experimental resource.
2. [NO Bare Generic Nouns]: DO NOT extract bare, isolated common nouns like "word", "dataset", "image", "model", "metrics", "approach", or "system" unless they form an integral part of a specific named concept (e.g., "ImageNet" or "attention model").
3. [NO Bare Verbs or Adjectives]: DO NOT extract isolated verbs (e.g., "fine-tuned", "evaluated") or adjectives (e.g., "deep", "neural") alone. Only extract nominalized methods (e.g., "fine-tuning").
4. [NO Numbers, Dates, or Author Names]: Skip raw numbers, percentages, years, publication venues, and author names.
5. [NO Hallucinated Terms]: NEVER report a term that does not appear in the text.

### 5. INTERNAL VERIFICATION
Before generating the output, internally verify each of the following:
1. Scan the units from id 1 to X in order in the INPUT JSON array, where X is the last unit id, ensuring every unit is evaluated.
2. Ensure you have identified all scientific terms in each unit without omitting terms simply because an earlier unit mentioned them.
3. Verify that every term is an exact character-for-character substring of its unit text and represents a complete concept rather than a bare noun.
Do NOT output your verification steps, planning, or reasoning.

### 6. OUTPUT FORMAT
Output ONLY a JSON array of objects:
[{"id": <unit id>, "type": "<Task|Method|Metric|Material|OtherScientificTerm|Generic>", "term": "<exact string>"}]
Write one entry per term and unit, in the order of the units. A unit may have several entries. If no unit contains a scientific term, output an empty JSON array:
[]

### 7. EXAMPLES

Example 1: Disambiguating Pretrained Models, Tasks, Metrics, and Materials
INPUT:
[
  {"id": 1, "text": "We fine-tune Indonesian BERT models for named entity recognition."},
  {"id": 2, "text": "This approach reaches an F1 score of 91.2% on the Indo4B dataset."}
]
Answer:
[
  {"id": 1, "type": "Method", "term": "Indonesian BERT models"},
  {"id": 1, "type": "Task", "term": "named entity recognition"},
  {"id": 2, "type": "Generic", "term": "This approach"},
  {"id": 2, "type": "Metric", "term": "F1 score"},
  {"id": 2, "type": "Material", "term": "Indo4B dataset"}
]

Example 2: Maximal Noun Phrases vs. Bare Generic Nouns & OtherScientificTerm
INPUT:
[
  {"id": 1, "text": "Multi-head attention mechanisms suffer from attention weights collapse and severe overfitting."}
]
Answer:
[
  {"id": 1, "type": "Method", "term": "Multi-head attention mechanisms"},
  {"id": 1, "type": "OtherScientificTerm", "term": "attention weights collapse"},
  {"id": 1, "type": "OtherScientificTerm", "term": "overfitting"}
]

Example 3: A Unit Without Scientific Terms
INPUT:
[
  {"id": 1, "text": "The results are promising."}
]
Answer:
[]

### 8. STOP CONDITION
Output only the JSON array, then stop. Do not output any planning, reasoning, notes, or markdown fences.

### INPUT
<<INPUT>>
"""


class MentionsResult(BaseModel):
    units: list[SentenceUnit] = Field(default_factory=list)  # copies of the input with `mentions` set
    warnings: list[str] = Field(default_factory=list)
    diagnostics: dict = Field(default_factory=dict)


class _DraftMention(BaseModel):
    id: Union[int, str]
    type: str
    term: str


class _MentionsAnswer(BaseModel):
    mentions: list[_DraftMention] = Field(default_factory=list)


class _MentionsPayload(RootModel[Union[list[_DraftMention], _MentionsAnswer]]):
    pass


def _build_prompt(units: list[SentenceUnit]) -> tuple[str, dict[int, str]]:
    """The prompt and the map from the numbers the model sees (1..N) back to the unit ids."""
    id_map = {number: unit.unit_id for number, unit in enumerate(units, start=1)}
    input_data = [{"id": number, "text": unit.text} for number, unit in zip(id_map, units)]
    input_json = json.dumps(input_data, ensure_ascii=False, indent=2)
    return MENTIONS_PROMPT.replace("<<INPUT>>", input_json), id_map


def _occurrences(text: str, term: str) -> list[tuple[int, int]]:
    """Case-sensitive occurrences of `term` allowing whitespace flexibility (newlines/spaces)
    whose neighbours are not letters or digits (design §2.3)."""
    words = [re.escape(w) for w in term.strip().split()]
    if not words:
        return []
    inner = r"\s+".join(words)
    pattern = r"(?<![A-Za-z0-9])" + inner + r"(?![A-Za-z0-9])"
    return [match.span() for match in re.finditer(pattern, text)]


def _resolve_overlaps(candidates: list[tuple[int, int, str, str]]) -> tuple[list[tuple[int, int, str, str]], int]:
    """Keep the longest span of every overlap (ties: the earlier candidate). Returns (kept sorted by start, dropped)."""
    order = sorted(range(len(candidates)), key=lambda i: (-(candidates[i][1] - candidates[i][0]), i))
    kept: list[tuple[int, int, str, str]] = []
    for index in order:
        start, end = candidates[index][0], candidates[index][1]
        if all(end <= other[0] or start >= other[1] for other in kept):
            kept.append(candidates[index])
    return sorted(kept), len(candidates) - len(kept)


def _place(
    units: list[SentenceUnit], drafts: list[tuple[str, str, str]]
) -> tuple[dict[str, list[EntityMention]], dict]:
    """Turn the LLM drafts into located mentions; returns (mentions per unit id, counters)."""
    by_id = {unit.unit_id: unit for unit in units}
    seen: set[tuple[str, str]] = set()
    candidates: dict[str, list[tuple[int, int, str, str]]] = defaultdict(list)
    counters = {
        "drafts": 0,
        "unknown_unit": 0,
        "unknown_type": 0,
        "unplaced": 0,
        "generic": 0,
        "overlap_dropped": 0,
        "unplaced_terms": [],
    }
    labels_of: dict[str, set[str]] = defaultdict(set)

    for unit_id, raw_type, term in drafts:
        key = (unit_id, term)
        if key in seen:  # the same term listed twice for one unit: the second listing adds nothing
            continue
        seen.add(key)
        counters["drafts"] += 1
        unit = by_id.get(unit_id)
        if unit is None:
            counters["unknown_unit"] += 1
            continue
        kind = _TYPE_BY_LOWER.get(raw_type.strip().lower())
        if kind is None:
            counters["unknown_type"] += 1
            continue
        spans = _occurrences(unit.text, term) if term.strip() else []
        if not spans:
            counters["unplaced"] += 1
            counters["unplaced_terms"].append(f"{unit_id}:{term}")
            continue
        if kind == _DROPPED_TYPE:
            counters["generic"] += 1
            continue
        labels_of[term].add(kind)
        candidates[unit.unit_id].extend((start, end, kind, unit.text[start:end]) for start, end in spans)

    located: dict[str, list[EntityMention]] = {}
    for unit_id, found in candidates.items():
        kept, dropped = _resolve_overlaps(found)
        counters["overlap_dropped"] += dropped
        located[unit_id] = [
            EntityMention(text=text, entity_type=kind, span=(start, end)) for start, end, kind, text in kept
        ]
    counters["two_type_strings"] = sorted(text for text, kinds in labels_of.items() if len(kinds) > 1)
    return located, counters


# --- Entry point ---


def _parse_answer(raw: str, id_map: dict[int, str]) -> list[tuple[str, str, str]]:
    """(unit id, type word, term) drafts from the JSON array or object (any optional planning block stripped). `[]`
    means no mention at all (an empty list); an answer without a valid JSON array or object raises ValueError. A number
    outside 1..N becomes an id that matches no unit, so `_place` counts it as an unknown unit."""
    parsed = parse_json_payload(_PLANNING_BLOCK.sub("", raw), _MentionsPayload)
    items = parsed.root if isinstance(parsed.root, list) else parsed.root.mentions
    drafts: list[tuple[str, str, str]] = []
    for item in items:
        try:
            unit_id = id_map.get(int(str(item.id).strip()), f"?{item.id}")
        except ValueError:
            unit_id = f"?{item.id}"
        drafts.append((unit_id, item.type, item.term))
    return drafts


def _diagnostics(units: list[SentenceUnit], counters: dict) -> dict:
    per_type: dict[str, int] = defaultdict(int)
    for unit in units:
        for mention in unit.mentions:
            per_type[mention.entity_type] += 1
    drafts = counters.get("drafts", 0)
    dropped = counters.get("unknown_unit", 0) + counters.get("unknown_type", 0) + counters.get("unplaced", 0)
    return {
        "unit_count": len(units),
        "mentions_per_type": dict(per_type),
        "drafts": drafts,
        "dropped_rate": round(dropped / drafts, 3) if drafts else 0.0,
        "unknown_unit": counters.get("unknown_unit", 0),
        "unknown_type": counters.get("unknown_type", 0),
        "unplaced": counters.get("unplaced", 0),
        "generic_dropped": counters.get("generic", 0),
        "overlap_dropped": counters.get("overlap_dropped", 0),
        "two_type_strings": counters.get("two_type_strings", []),
        "unplaced_terms": counters.get("unplaced_terms", []),
    }


def _attach(units: list[SentenceUnit], paper_id: str, located: dict[str, list[EntityMention]]) -> list[SentenceUnit]:
    return [
        unit.model_copy(update={"mentions": located.get(unit.unit_id, []), "paper_id": paper_id}) for unit in units
    ]


def extract_mentions(
    paper_id: str,
    units: list[SentenceUnit],
    settings: Settings,
    llm: Optional[LLMCall] = None,
) -> MentionsResult:
    """Mark scientific term mentions in the sentence units of one abstract (DEC-ARCH-23, design §2.3).

    One LLM call over all units, shown as one passage with a bracketed number before each unit and answered as one JSON
    object; code maps the numbers back to unit ids and locates the terms. At most `MENTIONS_ATTEMPTS` attempts; after
    that the paper has no mentions, with a warning. Every kept mention is a verbatim substring of its unit text.
    Synchronous: callers run it in a thread.
    """
    if not units:
        return MentionsResult(diagnostics=_diagnostics([], {}))

    model = settings.mentions_model or settings.llm_model
    warnings: list[str] = []
    if llm is None:
        call_settings = settings.model_copy(update={"llm_model": model, "llm_temperature": 0.0})

        def llm(prompt: str) -> str:
            return complete_text(call_settings, prompt)

    prompt, id_map = _build_prompt(units)
    drafts: Optional[list[tuple[str, str, str]]] = None
    last_error: Optional[Exception] = None
    for _ in range(MENTIONS_ATTEMPTS):
        try:
            drafts = _parse_answer(llm(prompt), id_map)
            break
        except Exception as exc:  # transient LLM error or an answer without a valid JSON object: counts as an attempt
            last_error = exc

    if drafts is None:
        warnings.append(f"Sentence mentions for paper {paper_id}: LLM answer unusable, no mentions: {last_error}")
        return MentionsResult(units=_attach(units, paper_id, {}), warnings=warnings, diagnostics=_diagnostics(units, {}))

    located, counters = _place(units, drafts)
    attached = _attach(units, paper_id, located)
    diagnostics = _diagnostics(attached, counters)
    if diagnostics["dropped_rate"] > 0:
        warnings.append(
            f"Sentence mentions for paper {paper_id}: dropped {diagnostics['unknown_unit']} unknown-unit, "
            f"{diagnostics['unknown_type']} unknown-type and {diagnostics['unplaced']} unplaced mentions."
        )
    return MentionsResult(units=attached, warnings=warnings, diagnostics=diagnostics)
