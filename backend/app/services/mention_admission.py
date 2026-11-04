from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Optional, Union

from pydantic import BaseModel, Field, RootModel

from app.config import Settings
from app.llm import complete_text, parse_json_payload
from app.models import SentenceUnit

# Version label of the prompt below (DEC-ARCH-31); nothing is cached, so it keys nothing.
ADMISSION_PROMPT_VERSION = "v1"
ADMISSION_ATTEMPTS = 2
# Candidates per call. Unsourced heuristic: the short calls of the P3 rerun were the coherent ones (evidence.md 3.10).
ADMISSION_BATCH_SIZE = 40
ADMISSION_EXAMPLES = 3  # context sentences shown per candidate, from different papers
_CONTEXT_CHARS = 110  # characters kept on each side of the term in an example

LLMCall = Callable[[str], str]

_VERDICT_TYPE = {"TASK": "Task", "METHOD": "Method", "FAMILY": "Family"}  # REJECT drops the mention

ADMISSION_PROMPT = """### 1. ROLE
You are a Senior Scholarly Terminologist who decides which extracted terms are real research concepts for a literature review on one research question.

### 2. TASK
For each candidate term, decide whether it is a specific Task, a specific Method, a broad Family, or not a concept (Reject), using its example sentences. Judge the term across all the papers it comes from, not one sentence.

### 3. CONTEXT
- Research question: <<QUESTION>>
- Input: a JSON array under INPUT; each object has "id", "term" (verbatim), "extracted_as" (the type a first pass gave it: Task or Method) and "examples" (sentences from different papers, the term marked [[like this]]).
- Downstream use: only TASK and METHOD terms become concepts that are clustered and compared across papers; a wrong TASK or METHOD pollutes that comparison, a wrong REJECT loses a concept.

### 4. INSTRUCTIONS
Verdicts:
- TASK: a specific research problem or task that has a stable name across papers, including its named subtasks and variants. A named problem is a TASK even when the sentence uses it as a step of a pipeline.
- METHOD: a specific named technique, model, architecture, algorithm, module or tool used to solve a task.
- FAMILY: a broad category that groups many specific tasks or methods, a research field, or a learning paradigm or setup. The term can be correct but it is not a concept to compare on its own.
- REJECT: not a concept. This covers:
  1. vague or anaphoric phrases that name nothing by themselves ("this problem", "the proposed architecture", "approaches", "the sub-modules");
  2. clauses, statements or motivations ("a pressing need for faster diagnosis", "reducing the cost of labelling");
  3. the paper's own activity or contribution described generically ("a short survey", "a new framework");
  4. benchmarks, datasets, application domains or data ("SQuAD 2.0", "clinical notes");
  5. several terms joined in one phrase ("LSTM and GRU models");
  6. inputs, features or properties of a method.
Rules:
1. Use the examples to see what the term denotes; a term can be a concept in one paper and vague in another, so decide for the term in general.
2. When the first-pass type is wrong, give the right one (a task typed Method becomes TASK).
3. When unsure between a concept and a REJECT, choose REJECT. When unsure between METHOD and FAMILY, choose METHOD if the term names one technique.
4. Judge every id once.

### 5. INTERNAL VERIFICATION
Before answering, check that every id appears once, that each reason is at most eight words, and that the verdict follows the reason. Do NOT output anything else.

### 6. OUTPUT FORMAT
Output ONLY a JSON array, one object per id, the reason before the verdict:
[{"id": <int>, "reason": "<at most 8 words>", "verdict": "TASK|METHOD|FAMILY|REJECT"}]

### 7. EXAMPLES
INPUT:
[
  {"id": 1, "term": "named entity recognition", "extracted_as": "Task", "examples": ["We study [[named entity recognition]] on clinical notes."]},
  {"id": 2, "term": "CRF tagger", "extracted_as": "Method", "examples": ["A [[CRF tagger]] beats the neural baseline."]},
  {"id": 3, "term": "neural networks", "extracted_as": "Method", "examples": ["[[Neural networks]] have become popular."]},
  {"id": 4, "term": "this problem", "extracted_as": "Task", "examples": ["[[This problem]] is hard for low-resource languages."]},
  {"id": 5, "term": "CoNLL-2003", "extracted_as": "Task", "examples": ["Results are reported on [[CoNLL-2003]]."]},
  {"id": 6, "term": "part-of-speech tagging", "extracted_as": "Method", "examples": ["We add [[part-of-speech tagging]] before parsing."]}
]
Answer:
[
  {"id": 1, "reason": "named problem with stable name", "verdict": "TASK"},
  {"id": 2, "reason": "specific named model", "verdict": "METHOD"},
  {"id": 3, "reason": "broad model family", "verdict": "FAMILY"},
  {"id": 4, "reason": "anaphoric, names nothing", "verdict": "REJECT"},
  {"id": 5, "reason": "benchmark dataset", "verdict": "REJECT"},
  {"id": 6, "reason": "named problem used as a step", "verdict": "TASK"}
]

### 8. STOP CONDITION
Output only the JSON array, then stop. No notes, no markdown fences.

### INPUT
<<INPUT>>
"""


_REASON_KEY = re.compile(r'"reason": "[^"]*", ')


def render_admission_prompt(reason: bool = True) -> str:
    """The shipped prompt (`reason` before the verdict) or the variant without the `reason` key (ablation, DEC-EVAL-23).

    The variant removes only the key from the schema, from every worked answer and from the verification line."""
    if reason:
        return ADMISSION_PROMPT
    text = ADMISSION_PROMPT
    for old, new in (
        ("that each reason is at most eight words, and that the verdict follows the reason", "and that every verdict is one of the four values"),
        ("one object per id, the reason before the verdict:", "one object per id:"),
        ('{"id": <int>, "reason": "<at most 8 words>", "verdict"', '{"id": <int>, "verdict"'),
    ):
        if old not in text:
            raise ValueError(f"admission prompt changed: {old!r} not found")
        text = text.replace(old, new)
    text, changed = _REASON_KEY.subn("", text)
    if changed != 6:
        raise ValueError("admission prompt changed: the reason key was not removed from the six answers")
    return text


class _Judgement(BaseModel):
    id: Union[int, str]
    reason: str = ""
    verdict: str


class _Judgements(BaseModel):
    judgements: list[_Judgement] = Field(default_factory=list)


class _Payload(RootModel[Union[list[_Judgement], _Judgements]]):
    pass


@dataclass
class _Candidate:
    extracted_as: str
    key: str
    term: str
    examples: list[str] = field(default_factory=list)
    papers: set = field(default_factory=set)


class AdmissionResult(BaseModel):
    units: list[SentenceUnit] = Field(default_factory=list)  # copies of the input units with the mentions admitted
    decisions: dict[str, str] = Field(default_factory=dict)  # "<extracted_as>|<key>" -> TASK | METHOD | FAMILY | REJECT
    warnings: list[str] = Field(default_factory=list)
    diagnostics: dict = Field(default_factory=dict)


def term_key(text: str) -> str:
    """Case- and punctuation-insensitive key of a term; strings that differ only in that share one judgement."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _example(unit: SentenceUnit, start: int, end: int) -> str:
    left = unit.text[max(0, start - _CONTEXT_CHARS) : start]
    right = unit.text[end : end + _CONTEXT_CHARS]
    return f"{left}[[{unit.text[start:end]}]]{right}".replace("\n", " ")


def _collect(units: list[SentenceUnit]) -> list[_Candidate]:
    found: dict[tuple[str, str], _Candidate] = {}
    for unit in units:
        for mention in unit.mentions:
            if mention.entity_type not in ("Task", "Method"):
                continue
            candidate = found.setdefault(
                (mention.entity_type, term_key(mention.text)),
                _Candidate(mention.entity_type, term_key(mention.text), mention.text),
            )
            if len(candidate.examples) < ADMISSION_EXAMPLES and unit.paper_id not in candidate.papers:
                candidate.papers.add(unit.paper_id)
                candidate.examples.append(_example(unit, *mention.span))
    return list(found.values())


def _prompt(question: str, batch: list[_Candidate], reason: bool = True) -> str:
    payload = [
        {"id": number, "term": c.term, "extracted_as": c.extracted_as, "examples": c.examples}
        for number, c in enumerate(batch, start=1)
    ]
    return render_admission_prompt(reason).replace("<<QUESTION>>", question.strip() or "(not given)").replace(
        "<<INPUT>>", json.dumps(payload, ensure_ascii=False, indent=2)
    )


def _judge(question: str, batch: list[_Candidate], llm: LLMCall, reason: bool = True) -> dict[int, str]:
    """Verdict per candidate number (1..len(batch)); raises when no attempt gives a usable answer."""
    prompt = _prompt(question, batch, reason)
    last_error: Optional[Exception] = None
    for _ in range(ADMISSION_ATTEMPTS):
        try:
            parsed = parse_json_payload(llm(prompt), _Payload).root
            items = parsed if isinstance(parsed, list) else parsed.judgements
            verdicts: dict[int, str] = {}
            for item in items:
                try:
                    number = int(str(item.id).strip())
                except ValueError:
                    continue
                verdict = item.verdict.strip().upper()
                if 1 <= number <= len(batch) and (verdict in _VERDICT_TYPE or verdict == "REJECT"):
                    verdicts.setdefault(number, verdict)
            if not verdicts:
                raise ValueError("the answer holds no usable verdict")
            return verdicts
        except Exception as exc:  # bad JSON / schema / empty answer / transient LLM error: counts as an attempt
            last_error = exc
    raise ValueError(f"unusable after {ADMISSION_ATTEMPTS} attempts: {last_error}")


def admit_mentions(
    units: list[SentenceUnit], question: str, settings: Settings, llm: Optional[LLMCall] = None
) -> AdmissionResult:
    """Judge the distinct Method/Task strings of all papers once and apply the verdicts (DEC-ARCH-31, design 2.4).

    TASK / METHOD keep the mention with that type, FAMILY retypes it to `Family` (kept for the hierarchy, ignored by
    the concept graph), REJECT drops it. A term the model did not judge, or a batch that stays unusable, keeps the
    first-pass type (counted, with a warning) so a failure never removes concepts. Every kept mention keeps its span.
    Synchronous: callers run it in a thread."""

    candidates = _collect(units)
    if llm is None:
        call_settings = settings.model_copy(
            update={
                "llm_model": settings.mentions_admission_model or settings.mentions_model or settings.llm_model,
                "llm_temperature": 0.0,
            }
        )

        def llm(prompt: str) -> str:
            return complete_text(call_settings, prompt)

    decisions: dict[str, str] = {}
    warnings: list[str] = []
    unjudged = failed_batches = 0
    for start in range(0, len(candidates), ADMISSION_BATCH_SIZE):
        batch = candidates[start : start + ADMISSION_BATCH_SIZE]
        try:
            verdicts = _judge(question, batch, llm, settings.mentions_admission_reason)
        except ValueError as exc:
            failed_batches += 1
            unjudged += len(batch)
            warnings.append(f"Mention admission: batch {start // ADMISSION_BATCH_SIZE + 1} {exc}; its terms keep their first-pass type.")
            continue
        for number, candidate in enumerate(batch, start=1):
            if number in verdicts:
                decisions[f"{candidate.extracted_as}|{candidate.key}"] = verdicts[number]
            else:
                unjudged += 1
    if unjudged and not failed_batches:
        warnings.append(f"Mention admission: {unjudged} terms were not judged and keep their first-pass type.")

    counts: dict[str, int] = defaultdict(int)
    admitted_units: list[SentenceUnit] = []
    for unit in units:
        kept = []
        for mention in unit.mentions:
            verdict = decisions.get(f"{mention.entity_type}|{term_key(mention.text)}") if mention.entity_type in ("Task", "Method") else None
            if verdict is None:
                kept.append(mention)
                continue
            counts[verdict] += 1
            if verdict == "REJECT":
                continue
            new_type = _VERDICT_TYPE[verdict]
            kept.append(mention if new_type == mention.entity_type else mention.model_copy(update={"entity_type": new_type}))
        admitted_units.append(unit.model_copy(update={"mentions": kept}))

    diagnostics = {
        "candidates": len(candidates),
        "calls": -(-len(candidates) // ADMISSION_BATCH_SIZE),
        "unjudged": unjudged,
        "failed_batches": failed_batches,
        "mentions_by_verdict": dict(counts),
        "terms_by_verdict": {v: sum(1 for d in decisions.values() if d == v) for v in ("TASK", "METHOD", "FAMILY", "REJECT")},
    }
    return AdmissionResult(units=admitted_units, decisions=decisions, warnings=warnings, diagnostics=diagnostics)
