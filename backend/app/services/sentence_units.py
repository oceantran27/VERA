from __future__ import annotations

import json
import re
from typing import Callable, Optional, Union

from pydantic import BaseModel, Field

from app.config import Settings
from app.llm import complete_text
from app.models import SentenceUnit
from app.utils.sentence_splitter import SplitSentence, split_abstract_into_sentences

# Bump when the prompt below changes (DEC-ARCH-20, DEC-ARCH-25); the P1-P3 caches key on unit text, not on this.
UNITS_PROMPT_VERSION = "v6"
UNITS_ATTEMPTS = 2

PRONOUNS = frozenset("it its they their them this these those he she his her".split())
COMPOUND_CUES = re.compile(r";|,\s+and\b|,\s+which\b|\bwhile\b|\bwhereas\b", re.IGNORECASE)
_TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[a-z]+")
# Legacy tag regex for backward-compatibility fallback
_UNIT_TAG = re.compile(r"\[(\d+)\.(\d+)\]\s*(.*?)(?=\s*\[\d+\.\d+\]|\Z)", re.DOTALL)

# (prompt) -> raw answer text. Synchronous; tests inject fakes.
LLMCall = Callable[[str], str]

UNITS_PROMPT = """### 1. ROLE
You are a Senior Computational Linguist and Discourse Syntactician specializing in propositional segmentation and scientific text decontextualization.

### 2. TASK
Decompose each numbered sentence from the academic text under INPUT into one or more standalone, self-contained proposition units.
- Each unit must represent exactly ONE independent semantic proposition derived from its parent sentence.
- Each unit must be fully understandable in isolation while preserving the exact factual assertion of the original sentence.
- If a sentence expresses only a single proposition, return it as ONE unit without altering its meaning.

### 3. CONTEXT
- Input: An ordered list of sentences from a scientific research text provided as a JSON list under INPUT.
- Input Structure: Each element contains an integer identifier "id" (1, 2, ..., N) and the corresponding original sentence "text".
- Scope: Units are self-contained factual statements with resolved anaphora, preserved technical precision, and eliminated clausal dependencies.

### 4. INSTRUCTIONS
DO:
1. [Predicate-Level Splitting]: Split a sentence only when clauses have their own independent predicates (coordinate clauses, relative clauses with "which"/"that", subordinate clauses with "while", "although", "because").
2. [Subject Restatement]: Repeat the shared subject in coordinate clauses so every unit forms a grammatically complete, self-contained sentence.
3. [Intra-Abstract Anaphora & Reference Resolution]: Ensure every unit is fully self-contained by resolving all context-dependent referring expressions (including pronouns, possessive forms, demonstrative noun phrases, and unspecified references) to the explicit antecedent concept, method, or entity they denote from the local sentence or earlier abstract context. Do not leave any technical subject, object, or finding dependent on surrounding sentences to be understood.
4. [Drop Discourse Connectives]: Omit sentence-initial transition connectives ("However", "Additionally", "Furthermore") from the unit text.
5. [Verbatim Technical Lexicon]: Preserve all domain terminology, model architectures, dataset names, and numerical values exactly as written.

DO NOT:
1. [NO Coordinated Phrasal Splitting]: NEVER split coordinated noun phrases or prepositional phrases without distinct verbs (e.g., "we evaluate precision and recall" remains ONE unit).
2. [NO Loss of Modality or Framing]: NEVER drop or weaken numbers, negations ("not", "never", "without"), epistemic hedges ("may", "can", "potentially"), or attribution frames ("results indicate that", "we demonstrate that"); maintain the framing across all dependent units.
3. [NO Extraneous Knowledge]: NEVER introduce outside facts, ungrounded definitions, or speculative content not asserted in the input text.
4. [NO Cross-Sentence Information Bleed]: NEVER migrate independent assertions or propositions across sentence boundaries. Resolving context-dependent referring expressions by borrowing their explicit antecedent noun phrases from the abstract is explicitly permitted and required.
5. [NO Duplicate Units]: NEVER output identical units for the same sentence.

### 5. REASONING
Decompose sentences silently. Do NOT output any chain-of-thought, notes, or explanations: produce ONLY the valid JSON list.

### 6. OUTPUT FORMAT
Output ONLY a JSON list of objects matching this schema:
[
  {
    "id": 1,
    "units": [
      "<first standalone proposition>",
      "<second standalone proposition>"
    ]
  },
  {
    "id": 2,
    "units": [
      "<standalone proposition>"
    ]
  }
]
- Every sentence "id" present in INPUT must appear in the output list.
- Each sentence must contain a non-empty list of string "units".

### 7. EXAMPLES
Input:
[
  {"id": 1, "text": "We introduce SciBERT, which outperforms standard BERT by 3.2% on biomedical benchmarks."},
  {"id": 2, "text": "This framework optimizes memory efficiency and can scale up to 100M parameters."},
  {"id": 3, "text": "We evaluate accuracy and latency on mobile devices."}
]
Output:
[
  {
    "id": 1,
    "units": [
      "We introduce SciBERT.",
      "SciBERT outperforms standard BERT by 3.2% on biomedical benchmarks."
    ]
  },
  {
    "id": 2,
    "units": [
      "SciBERT optimizes memory efficiency.",
      "SciBERT can scale up to 100M parameters."
    ]
  },
  {
    "id": 3,
    "units": [
      "We evaluate accuracy and latency on mobile devices."
    ]
  }
]

### 8. STOP CONDITION
Output only the valid JSON list, then stop immediately.

### INPUT
<<INPUT>>
"""


class UnitsResult(BaseModel):
    units: list[SentenceUnit] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    diagnostics: dict = Field(default_factory=dict)


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _build_prompt(sentences: list[SplitSentence]) -> str:
    payload = [{"id": s.sentence_id, "text": s.text} for s in sentences]
    return UNITS_PROMPT.replace("<<INPUT>>", json.dumps(payload, ensure_ascii=False, indent=2))


def _parse_answer(raw: str, expected: set[int]) -> tuple[dict[int, list[str]], list[str]]:
    """Unit texts per original sentence number, and notes about what was ignored. Checks ids only, never wording."""
    by_sentence: dict[int, list[str]] = {}
    notes: list[str] = []
    seen: set[int] = set()

    text = raw.strip()
    if "```" in text:
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
        if match:
            text = match.group(1).strip()

    start_list = text.find("[")
    end_list = text.rfind("]")
    start_obj = text.find("{")
    end_obj = text.rfind("}")

    if start_list != -1 and end_list != -1 and (start_obj == -1 or start_list < start_obj):
        json_str = text[start_list : end_list + 1]
    elif start_obj != -1 and end_obj != -1:
        json_str = text[start_obj : end_obj + 1]
    else:
        json_str = text

    payload = None
    try:
        payload = json.loads(json_str, strict=False)
    except Exception:
        try:
            import json_repair

            payload = json_repair.loads(json_str)
        except Exception:
            payload = None

    items: list[dict] = []
    if isinstance(payload, list):
        items = [x for x in payload if isinstance(x, dict)]
    elif isinstance(payload, dict):
        for val in payload.values():
            if isinstance(val, list):
                items = [x for x in val if isinstance(x, dict)]
                break

    for item in items:
        raw_id = item.get("id", item.get("sentence_id"))
        try:
            item_id = int(str(raw_id).strip())
        except (ValueError, TypeError):
            notes.append(f"invalid sentence id in item: {item}")
            continue

        if item_id not in expected:
            notes.append(f"unknown sentence id {item_id}")
            continue
        if item_id in seen:
            notes.append(f"repeated sentence id {item_id}")
            continue

        seen.add(item_id)
        raw_units = item.get("units")
        if raw_units is None and "text" in item and isinstance(item["text"], str):
            raw_units = [item["text"]]
        elif isinstance(raw_units, str):
            raw_units = [raw_units]
        elif not isinstance(raw_units, list):
            raw_units = []

        valid_texts: list[str] = []
        for u in raw_units:
            if isinstance(u, str):
                t = " ".join(u.split())
                if t:
                    valid_texts.append(t)
                else:
                    notes.append(f"empty unit for sentence {item_id}")
            elif isinstance(u, dict) and "text" in u and isinstance(u["text"], str):
                t = " ".join(u["text"].split())
                if t:
                    valid_texts.append(t)
                else:
                    notes.append(f"empty unit for sentence {item_id}")

        if not valid_texts:
            notes.append(f"empty units list for sentence {item_id}")
        else:
            by_sentence[item_id] = valid_texts

    # Fallback to legacy [k.j] tag parsing if JSON parser produced nothing
    if not by_sentence and raw:
        seen_tags: set[tuple[int, int]] = set()
        for match in _UNIT_TAG.finditer(raw):
            number, index = int(match.group(1)), int(match.group(2))
            t = " ".join(match.group(3).split())
            if number not in expected:
                notes.append(f"unknown sentence number in [{number}.{index}]")
            elif (number, index) in seen_tags:
                notes.append(f"repeated tag [{number}.{index}]")
            elif not t:
                notes.append(f"empty unit [{number}.{index}]")
            else:
                seen_tags.add((number, index))
                by_sentence.setdefault(number, []).append(t)

    return by_sentence, notes


def _unit(paper_id: str, sentence: SplitSentence, index: int, text: str) -> SentenceUnit:
    return SentenceUnit(
        unit_id=f"s{sentence.sentence_id}.{index}",
        paper_id=paper_id,
        sentence_id=sentence.sentence_id,
        parent_start=sentence.start_char,
        parent_end=sentence.end_char,
        text=text,
    )


def sentences_as_units(paper_id: str, abstract: str) -> list[SentenceUnit]:
    """One unit per original sentence, no LLM (refactor plan, mode "lean"): the unit text is the sentence itself, so
    the trace to the parent sentence is exact. Roles and mentions stay empty."""
    return [_unit(paper_id, sentence, 1, sentence.text) for sentence in split_abstract_into_sentences(abstract)]


def decompose_abstract(
    paper_id: str,
    abstract: str,
    settings: Settings,
    llm: Optional[LLMCall] = None,
) -> UnitsResult:
    """Rewrite one abstract into sentence units (DEC-ARCH-20, design §2.1).

    One LLM call per abstract, answered as plain `[k.j] text` lines. The only checks are on ids: when a sentence has no
    unit the call is repeated once, and a sentence that still has none becomes one unit equal to the original sentence
    with a warning. The abstract itself is never modified. Synchronous: callers run it in a thread.
    """
    sentences = split_abstract_into_sentences(abstract)
    if not sentences:
        return UnitsResult(diagnostics=_diagnostics([], [], 0, 0))

    if llm is None:
        call_settings = settings.model_copy(
            update={"llm_model": settings.units_model or settings.llm_model, "llm_temperature": 0.0}
        )

        def llm(prompt: str) -> str:
            return complete_text(call_settings, prompt)

    prompt = _build_prompt(sentences)
    expected = {s.sentence_id for s in sentences}
    best: Optional[tuple[dict[int, list[str]], list[str]]] = None
    last_error: Optional[Exception] = None
    attempts = 0
    for _ in range(UNITS_ATTEMPTS):
        attempts += 1
        try:
            parsed, notes = _parse_answer(llm(prompt), expected)
        except Exception as exc:  # transient LLM error: retry, then use the original sentences
            last_error = exc
            continue
        if best is None or len(parsed) > len(best[0]):
            best = (parsed, notes)
        if len(parsed) == len(expected):
            break

    warnings: list[str] = []
    by_sentence, notes = best if best is not None else ({}, [])
    if best is None:
        warnings.append(f"Sentence units for paper {paper_id}: LLM call failed, using original sentences: {last_error}")
    warnings.extend(f"Sentence units for paper {paper_id}: ignored {note}." for note in notes)

    units: list[SentenceUnit] = []
    missing = 0
    for sentence in sentences:
        texts = by_sentence.get(sentence.sentence_id)
        if not texts:
            missing += 1
            texts = [sentence.text]
            if best is not None:
                warnings.append(
                    f"Sentence units for paper {paper_id}, s{sentence.sentence_id}: no unit in the answer, "
                    "using the original sentence."
                )
        units.extend(_unit(paper_id, sentence, index, text) for index, text in enumerate(texts, start=1))

    return UnitsResult(units=units, warnings=warnings, diagnostics=_diagnostics(sentences, units, missing, attempts))


def _diagnostics(sentences: list[SplitSentence], units: list[SentenceUnit], missing: int, attempts: int) -> dict:
    total = len(sentences)
    seen: set[tuple[int, str]] = set()
    duplicates = 0
    for unit in units:
        key = (unit.sentence_id, unit.text.lower())
        duplicates += key in seen
        seen.add(key)
    return {
        "sentence_count": total,
        "unit_count": len(units),
        "units_per_sentence": round(len(units) / total, 2) if total else 0.0,
        "compound_sentence_rate": round(sum(bool(COMPOUND_CUES.search(s.text)) for s in sentences) / total, 3)
        if total
        else 0.0,  # rule-based cues, design §6.3
        "units_with_pronoun": sum(bool(PRONOUNS & set(_tokens(u.text))) for u in units),
        "missing_sentences": missing,
        "duplicate_units": duplicates,
        "attempts": attempts,
    }
