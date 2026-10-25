from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path
from typing import Callable, Optional

from pydantic import BaseModel, Field

from app.config import Settings
from app.llm import complete_text, parse_json_payload
from app.models import SentenceUnit, UnitDraft, UnitLink, UnitsDraft
from app.utils.sentence_splitter import SplitSentence, split_abstract_into_sentences

# Bump when the prompt below or the gate changes: it invalidates cached units (DEC-ARCH-20, DEC-ARCH-25).
UNITS_PROMPT_VERSION = "v3"
UNITS_ATTEMPTS = 2

# Closed relation list in the style of DisSim; the label is low-trust and never used for decisions (design §2.1).
UNIT_RELATIONS = frozenset({"Elaboration", "Contrast", "Condition", "Background", "List"})

# Function words the gate tolerates in unit text and in the part of a parent sentence that no unit quotes.
# Negations and hedges (not, no, may, can, up, only) are deliberately absent so that dropping them fails the gate.
FUNCTION_WORDS = frozenset(
    """a an the of in on at to for and or but nor with without by from as into onto over under about
    is are was were be been being am do does did has have had it its this that these those which who whom whose
    while whereas when where whether than then so such we our us they their them he she his her there
    also both either each however moreover furthermore therefore thus hence additionally finally overall
    specifically instead firstly secondly thirdly""".split()
)
PRONOUNS = frozenset("it its they their them this these those he she his her".split())
COMPOUND_CUES = re.compile(r";|,\s+and\b|,\s+which\b|\bwhile\b|\bwhereas\b", re.IGNORECASE)
_TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[a-z]+")

# (prompt) -> raw answer text. Synchronous; tests inject fakes.
LLMCall = Callable[[str], str]

UNITS_PROMPT = """### 1. ROLE (Persona)
You are an expert computational linguist and precise scientific editor specializing in academic discourse parsing, molecular proposition decomposition, and sentence decontextualization.

### 2. TASK
Decompose every numbered sentence [s1], [s2], ... in the provided scientific abstract into one or more standalone "sentence units".
- A sentence unit is a "molecular fact" representing a single clause-level proposition derived from exactly ONE parent sentence.
- It must be independently understandable out of context while strictly preserving the truth-conditional meaning of the source abstract.
- If a sentence is already atomic or lacks independent sub-predicates, return exactly ONE unit identical to that sentence.

### 3. CONTEXT
You serve as the evidence extraction gateway for VERA, a verifiable scientific literature synthesis system.
- Downstream NLI verification engines rely on your units as atomic ground truth for scientific claims.
- Every unit is verified by a strict programmatic Deterministic Gate inspecting word-level vocabulary containment and verbatim substring offsets.
- Introducing hallucinated words, altering technical terms, or dropping epistemic hedges/negations violates the system invariant and causes the verification gate to reject the sentence.

### 4. INSTRUCTIONS (Do's & Don'ts - Grounded in Decomposition Literature)

DO'S (Permitted Transformations):
1. [Molecular Clause Splitting]: Split complex sentences only at coordinating conjunctions (and, but), subordinating conjunctions (although, because), and relative pronouns (which, that, who) where EACH resulting clause has its own distinct predicate (verb phrase).
2. [Intra-Abstract Ambiguity Resolution]: Replace ambiguous pronouns (it, they, this, these) or undefined acronyms with the explicit, unambiguous noun phrase defined within the SAME abstract (Minimality Principle).
3. [Shared Subject Propagation]: Repeat the elided or shared subject across coordinated predicates so each unit forms a syntactically complete standalone proposition.
4. [Discourse Marker Decoupling]: Remove discourse markers and transition connectives from the unit text and record them verbatim in "link.marker" (preserving rhetorical relations).
5. [Verbatim Substring Anchoring]: Ensure every unit specifies exact, copy-pasted substring fragments in "from" that cover all non-function words in the unit.

DON'TS (Strictly Forbidden Failure Modes - Hu et al. 2025):
1. [NO Over-Decomposition]: NEVER split prepositional phrases or coordinated noun phrases (e.g., "we evaluate precision and recall" must NEVER be split into two units). Split ONLY when there is an independent predicate.
2. [NO Alteration of Meaning]: NEVER modify domain content words, change terminology, or omit numerical metrics.
3. [NO Dropping Hedges or Negation]: NEVER drop epistemic hedges (may, might, can, could, up to, approximately) or negative polarity items (not, no, never, without).
4. [NO Outside Hallucination]: NEVER introduce external background knowledge or vocabulary absent from the abstract.
5. [NO Propositional Leakage]: NEVER import facts or content from one sentence into another, except for resolving anaphoric noun phrases.

### 5. CHAIN OF THOUGHT (CoT Reasoning & Self-Verification)
Before writing the JSON output, conduct a brief, 3-step syntactic analysis for each sentence:
1. Predicate Count: Count the independent finite verb phrases/predicates. If count = 1, output as a single unit without splitting.
2. Boundary & Connective Identification: Identify clause boundaries, extract the linking connective into "link.marker", and classify the rhetorical relation into one of {Elaboration, Contrast, Condition, Background, List}.
3. Verification Against Dilemmas: Confirm that: (a) no hedges/numbers/negations were dropped; (b) pronouns are resolved using abstract entities; (c) "from" fragments are exact substrings.

### 6. OUTPUT FORMAT
Provide the brief analysis first, followed by exactly ONE valid JSON object conforming to this schema:
{"sentences": [{"id": "s<k>", "units": [{"id": "s<k>.<j>", "text": "<string>", "from": ["<exact verbatim substring from parent sentence>", ...], "link": null or {"to": "<string>", "marker": "<exact connective from parent>", "relation": "<Elaboration|Contrast|Condition|Background|List|null>"}}]}]}

### 7. EXAMPLES

Example 1: Complex Sentence with Relative Clause (Preserving Connective & Shared Entity)
Input:
[s1] We introduce SciBERT, which outperforms standard BERT by 3.2% on biomedical benchmarks.
Analysis: Two predicates ("introduce" and "outperforms"). "which" is the connective linking an Elaboration clause.
JSON:
{"sentences": [{"id": "s1", "units": [
 {"id": "s1.1", "text": "We introduce SciBERT.", "from": ["We introduce SciBERT"], "link": null},
 {"id": "s1.2", "text": "SciBERT outperforms standard BERT by 3.2% on biomedical benchmarks.", "from": ["outperforms standard BERT by 3.2% on biomedical benchmarks"],
  "link": {"to": "s1.1", "marker": "which", "relation": "Elaboration"}}]}]}

Example 2: Sentence with Coordinated Predicates & Epistemic Hedges (Preventing Over-Decomposition & Alteration)
Input:
[s2] The proposed architecture optimizes memory efficiency and can scale up to 100M parameters.
Analysis: Two predicates ("optimizes" and "can scale"). Epistemic hedge "can" and upper bound "up to" must be preserved. The coordinated NP "memory efficiency" must not be broken.
JSON:
{"sentences": [{"id": "s2", "units": [
 {"id": "s2.1", "text": "The proposed architecture optimizes memory efficiency.", "from": ["The proposed architecture optimizes memory efficiency"], "link": null},
 {"id": "s2.2", "text": "The proposed architecture can scale up to 100M parameters.", "from": ["can scale up to 100M parameters"],
  "link": {"to": "s2.1", "marker": "and", "relation": "List"}}]}]}

Example 3: Atomic Sentence with Coordinated Nouns (Must NOT be split)
Input:
[s3] We evaluate accuracy and latency on mobile devices.
Analysis: Single predicate "evaluate" with coordinated object nouns ("accuracy and latency"). No independent clause. Must remain a single unit.
JSON:
{"sentences": [{"id": "s3", "units": [
 {"id": "s3.1", "text": "We evaluate accuracy and latency on mobile devices.", "from": ["We evaluate accuracy and latency on mobile devices."], "link": null}]}]}

### 8. STOP CONDITION
After the brief analysis, output only the single JSON object starting with "{" and ending with "}". Stop immediately after the closing brace. Do not include markdown commentary, polite remarks, or explanations outside the JSON object.

### ABSTRACT
<<SENTENCES>>
"""


class UnitsResult(BaseModel):
    units: list[SentenceUnit] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    diagnostics: dict = Field(default_factory=dict)


# --- Word matching (heuristic, design §2.1 gate b/c) ---


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _forms(word: str) -> set[str]:
    """The word plus its likely base forms after stripping a common suffix (s, es, ed, ing). A heuristic, not a lemmatizer."""
    forms = {word}
    if word[0].isdigit():
        return forms
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            stem = word[: -len(suffix)]
            forms.update({stem, stem + "e"})
    if word.endswith("ies") and len(word) > 4:
        forms.add(word[:-3] + "y")
    return forms


def _vocabulary(text: str) -> set[str]:
    vocabulary: set[str] = set()
    for word in _tokens(text):
        vocabulary |= _forms(word)
    return vocabulary


# --- Gate ---


def _locate(parent: str, fragment: str) -> Optional[tuple[int, int]]:
    """First occurrence of `fragment` in `parent`, ignoring differences in whitespace (the LLM turns hard line breaks
    into spaces). Returns the exact offsets in `parent`, so provenance still points at the original characters."""
    words = fragment.split()
    if not words:
        return None
    match = re.search(r"\s+".join(re.escape(word) for word in words), parent)
    return (match.start(), match.end()) if match else None


def check_sentence_gate(
    parent: str, abstract: str, units: list[UnitDraft]
) -> tuple[list[str], list[list[tuple[int, int]]]]:
    """Deterministic gate of one sentence (design §2.1.7). Returns (failure reasons, fragment spans per unit).

    Spans are offsets inside `parent`. An empty reason list means the decomposition passed.
    """
    reasons: list[str] = []
    all_spans: list[list[tuple[int, int]]] = []
    covered = [False] * len(parent)
    vocabulary = _vocabulary(abstract)

    if not units:
        return ["no units"], []

    for unit in units:
        spans: list[tuple[int, int]] = []
        if not unit.from_:
            reasons.append(f"{unit.id}: no 'from' fragment")
        for fragment in unit.from_:
            span = _locate(parent, fragment)
            if span is None:
                reasons.append(f"{unit.id}: fragment not in sentence: {fragment!r}")
                continue
            spans.append(span)
            for index in range(*span):
                covered[index] = True
        all_spans.append(spans)

        if unit.link is not None:
            marker_span = _locate(parent, unit.link.marker)
            if marker_span is None:
                reasons.append(f"{unit.id}: marker not in sentence: {unit.link.marker!r}")
            else:
                for index in range(*marker_span):
                    covered[index] = True

        for word in _tokens(unit.text):
            if word in FUNCTION_WORDS:
                continue
            if not (_forms(word) & vocabulary):
                reasons.append(f"{unit.id}: word not in abstract: {word!r}")

    # Parent text that no unit quotes must be function words only (no dropped content).
    leftover = "".join(ch if not covered[i] else " " for i, ch in enumerate(parent))
    dropped = [word for word in _tokens(leftover) if word not in FUNCTION_WORDS]
    if dropped:
        reasons.append(f"content of the sentence is not covered: {dropped}")
    return reasons, all_spans


def _link_reasons(units: list[UnitDraft]) -> list[str]:
    """A link must point to an earlier unit of the same sentence and carry a marker."""
    reasons: list[str] = []
    seen: list[str] = []
    for unit in units:
        if unit.link is not None:
            if unit.link.to not in seen:
                reasons.append(f"{unit.id}: link target is not an earlier unit: {unit.link.to!r}")
            if not unit.link.marker.strip():
                reasons.append(f"{unit.id}: link without marker")
        seen.append(unit.id)
    return reasons


# --- Prompt and LLM answer ---


def _build_prompt(sentences: list[SplitSentence]) -> str:
    body = "\n".join(f"[s{s.sentence_id}] {s.text}" for s in sentences)
    return UNITS_PROMPT.replace("<<SENTENCES>>", body)


def _parse_answer(raw: str, sentences: list[SplitSentence]) -> dict[int, list[UnitDraft]]:
    """Validate the answer against the sentence ids: each id exactly once, each with at least one unit."""
    draft = parse_json_payload(raw, UnitsDraft)
    expected = {s.sentence_id for s in sentences}
    by_sentence: dict[int, list[UnitDraft]] = {}
    for sentence in draft.sentences:
        match = re.fullmatch(r"s(\d+)", sentence.id.strip())
        if match is None or int(match.group(1)) not in expected:
            raise ValueError(f"unknown sentence id: {sentence.id!r}")
        number = int(match.group(1))
        if number in by_sentence:
            raise ValueError(f"duplicate sentence id: {sentence.id!r}")
        if not sentence.units:
            raise ValueError(f"sentence {sentence.id} has no units")
        by_sentence[number] = sentence.units
    missing = sorted(expected - set(by_sentence))
    if missing:
        raise ValueError(f"missing sentence ids: {missing}")
    return by_sentence


def _fallback_unit(paper_id: str, sentence: SplitSentence) -> SentenceUnit:
    return SentenceUnit(
        unit_id=f"s{sentence.sentence_id}.1",
        paper_id=paper_id,
        sentence_id=sentence.sentence_id,
        parent_start=sentence.start_char,
        parent_end=sentence.end_char,
        text=sentence.text,
        from_spans=[(sentence.start_char, sentence.end_char)],
        fallback=True,
    )


def _units_for_sentence(
    paper_id: str, abstract: str, sentence: SplitSentence, drafts: list[UnitDraft]
) -> tuple[Optional[list[SentenceUnit]], list[str], dict]:
    """Gate one sentence; returns (units or None when it failed, failure reasons, diagnostics)."""
    reasons, spans = check_sentence_gate(sentence.text, abstract, drafts)
    reasons += _link_reasons(drafts)
    if reasons:
        return None, reasons, {}

    canonical = {draft.id: f"s{sentence.sentence_id}.{index}" for index, draft in enumerate(drafts, start=1)}
    units: list[SentenceUnit] = []
    pronoun_units = 0
    for index, (draft, draft_spans) in enumerate(zip(drafts, spans), start=1):
        link = None
        if draft.link is not None:
            relation = draft.link.relation if draft.link.relation in UNIT_RELATIONS else None
            link = UnitLink(to=canonical[draft.link.to], marker=draft.link.marker, relation=relation)
        units.append(
            SentenceUnit(
                unit_id=f"s{sentence.sentence_id}.{index}",
                paper_id=paper_id,
                sentence_id=sentence.sentence_id,
                parent_start=sentence.start_char,
                parent_end=sentence.end_char,
                text=draft.text.strip(),
                from_spans=[(sentence.start_char + a, sentence.start_char + b) for a, b in draft_spans],
                link=link,
            )
        )
        if PRONOUNS & set(_tokens(draft.text)):
            pronoun_units += 1

    flat = sorted(span for draft_spans in spans for span in draft_spans)
    overlapping = any(flat[i][1] > flat[i + 1][0] for i in range(len(flat) - 1)) and len(drafts) > 1
    return units, [], {"pronoun_units": pronoun_units, "overlapping": overlapping}


# --- Cache (same pattern as outline.py) ---

_CACHE_LOCK = threading.Lock()


def _units_cache_key(model: str, abstract: str) -> str:
    digest = hashlib.sha1(abstract.encode("utf-8")).hexdigest()
    return hashlib.sha1(f"{UNITS_PROMPT_VERSION}|{model}|{digest}".encode("utf-8")).hexdigest()


def _load_cached(path: Optional[str], key: str) -> Optional[UnitsResult]:
    if not path or not os.path.exists(path):
        return None
    with _CACHE_LOCK, open(path, "r", encoding="utf-8") as handle:
        record = json.load(handle).get(key)
    return UnitsResult.model_validate(record["result"]) if record else None


def _store_cached(path: Optional[str], key: str, model: str, result: UnitsResult) -> None:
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
        cache[key] = {"model": model, "prompt_version": UNITS_PROMPT_VERSION, "result": result.model_dump()}
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(target)


# --- Entry point ---


def _rate(count: int, total: int) -> float:
    return round(count / total, 3) if total else 0.0


def decompose_abstract(
    paper_id: str,
    abstract: str,
    settings: Settings,
    llm: Optional[LLMCall] = None,
) -> UnitsResult:
    """Decompose one abstract into gated sentence units (DEC-ARCH-20, design §2.1).

    One LLM call per abstract (one retry on invalid JSON or wrong sentence ids). Each sentence is checked by the
    deterministic gate; a sentence that fails it, or every sentence when both attempts fail, becomes one unit equal to
    the original sentence with a warning. The abstract itself is never modified. Synchronous: callers run it in a thread.
    """
    sentences = split_abstract_into_sentences(abstract)
    if not sentences:
        return UnitsResult(diagnostics=_diagnostics([], 0, 0, 0, 0, 0))

    model = settings.units_model or settings.llm_model
    warnings: list[str] = []
    key = _units_cache_key(model, abstract)
    try:
        cached = _load_cached(settings.units_cache_path, key)
    except (OSError, ValueError) as exc:  # unreadable or corrupt cache: treat as a miss
        cached = None
        warnings.append(f"Sentence-unit cache unreadable, regenerating: {exc}")
    if cached is not None:
        for unit in cached.units:
            unit.paper_id = paper_id
        return cached

    if llm is None:
        call_settings = settings.model_copy(update={"llm_model": model, "llm_temperature": 0.0})

        def llm(prompt: str) -> str:
            return complete_text(call_settings, prompt)

    prompt = _build_prompt(sentences)
    answer: Optional[dict[int, list[UnitDraft]]] = None
    last_error: Optional[Exception] = None
    for _ in range(UNITS_ATTEMPTS):
        try:
            answer = _parse_answer(llm(prompt), sentences)
            break
        except Exception as exc:  # bad JSON / schema / sentence ids / transient LLM error: retry, then fall back
            last_error = exc
    if answer is None:
        warnings.append(f"Sentence units for paper {paper_id}: LLM answer unusable, using original sentences: {last_error}")

    units: list[SentenceUnit] = []
    passed = pronoun_units = overlapping = 0
    for sentence in sentences:
        gated: Optional[list[SentenceUnit]] = None
        if answer is not None:
            gated, reasons, extra = _units_for_sentence(paper_id, abstract, sentence, answer[sentence.sentence_id])
            if gated is None:
                warnings.append(
                    f"Sentence units for paper {paper_id}, s{sentence.sentence_id}: gate failed, "
                    f"using the original sentence ({'; '.join(reasons)})."
                )
            else:
                passed += 1
                pronoun_units += extra["pronoun_units"]
                overlapping += int(extra["overlapping"])
        units.extend(gated if gated is not None else [_fallback_unit(paper_id, sentence)])

    cue_count = sum(bool(COMPOUND_CUES.search(s.text)) for s in sentences)
    result = UnitsResult(
        units=units,
        warnings=warnings,
        diagnostics=_diagnostics(sentences, len(units), passed, cue_count, pronoun_units, overlapping),
    )
    try:
        _store_cached(settings.units_cache_path, key, model, result)
    except OSError as exc:
        result.warnings.append(f"Sentence-unit cache not written: {exc}")
    return result


def _diagnostics(
    sentences: list[SplitSentence], unit_count: int, passed: int, cue_count: int, pronoun_units: int, overlapping: int
) -> dict:
    total = len(sentences)
    return {
        "sentence_count": total,
        "unit_count": unit_count,
        "gate_pass_rate": _rate(passed, total),
        "units_per_sentence": round(unit_count / total, 2) if total else 0.0,
        "compound_sentence_rate": _rate(cue_count, total),  # rule-based cues, design §6.3
        "units_with_pronoun": pronoun_units,
        "overlapping_sentences": overlapping,
    }
