from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional, get_args

from pydantic import BaseModel, Field

from app.config import Settings
from app.llm import complete_text, parse_json_payload
from app.models import EntityMention, EntityType, MentionsDraft, SentenceUnit

# Bump when the prompt below or the locating rules change: it invalidates cached mentions (DEC-ARCH-23, DEC-ARCH-25).
MENTIONS_PROMPT_VERSION = "v2"
MENTIONS_ATTEMPTS = 2

_TYPES = set(get_args(EntityType))
_DROPPED_TYPE = "Generic"  # kept in the label set so "this approach" is not typed Method, dropped after parsing

# (prompt) -> raw answer text. Synchronous; tests inject fakes.
LLMCall = Callable[[str], str]

MENTIONS_PROMPT = """### 1. ROLE (Persona)
You are an expert computational linguist and scientific information extraction specialist specializing in scientific Named Entity Recognition (NER) and entity typing in computer science research abstracts (grounded in the SciERC taxonomy and guidelines, Luan et al., EMNLP 2018).

### 2. TASK
Extract all scientific entity mentions from the sentence units under UNITS below.
- Each unit is a self-contained proposition derived from a parent sentence [s1], [s2], ...
- Group mentions by the verbatim unit ID ("unit") where they occur.
- Assign each mention exactly ONE label from the closed SciERC schema: {Task, Method, Metric, Material, OtherScientificTerm, Generic}.

### 3. CONTEXT
You serve as the scientific entity extractor for VERA, an evidence-grounded literature synthesis system.
- Downstream synthesis engines directly use your extracted mentions:
  * "Method" and "Task" mentions are clustered into the cross-document Concept Graph (P3, grounded in SciCo, Cattan et al., 2021) and form the Method × Task Coverage Grid (P7).
  * If a machine learning model, architecture, or baseline is misclassified as "Material", it will be completely excluded from the Method hierarchy, corrupting research gap detection.
- Programmatic string locators in the backend verify that every extracted mention is an EXACT verbatim substring of the unit text. Any modified, lemmatized, or hallucinated text fails the verification gate and is dropped.

### 4. INSTRUCTIONS (Do's & Don'ts - Grounded in SciERC & ScienceIE Guidelines)

CLOSED TAXONOMY DEFINITIONS:
- Task: A problem, application, goal, or benchmark challenge being addressed (e.g., "named entity recognition", "semantic segmentation of webpages", "machine translation").
- Method: A technique, algorithm, neural architecture, statistical model, pretrained model, pipeline, or baseline system used to solve a task (e.g., "BiLSTM-CRF", "Indonesian BERT", "nucleus sampling", "contrastive learning", "ResNet-50", "LoRA").
- Metric: A quantitative evaluation metric, score, or measurement of performance (e.g., "F1 score", "accuracy", "perplexity", "latency", "BLEU").
- Material: Data artifacts, datasets, corpora, raw texts, knowledge bases, hardware/physical resources, or experimental benchmarks (e.g., "CoNLL-2003", "ImageNet", "Wikipedia dump", "NVIDIA A100 GPU").
- OtherScientificTerm: Any scientific concept, physical property, theoretical entity, or phenomenon that is not a Task, Method, Metric, or Material (e.g., "attention weights", "overfitting", "vanishing gradients", "inductive bias").
- Generic: An anaphoric or vague phrase that refers to a technical entity without naming it explicitly (e.g., "this approach", "our model", "the proposed architecture", "the baseline system"). Tag these as Generic so they are NOT misclassified as Method; they will be filtered automatically downstream.

DO'S:
1. [Exact Verbatim Extraction]: Copy each term EXACTLY character-for-character as it appears in the unit text: preserve original capitalization, spelling, hyphens, and whitespace. NEVER expand acronyms, normalize plurals, or fix typos.
2. [Complete Term Boundaries (Maximal Noun Phrase)]: Extract the maximal meaningful scientific term/noun phrase (e.g., "hybrid deep learning architecture", NOT just "deep" or "architecture").
3. [Pretrained Models & Baselines are METHOD (Crucial for OQ-20)]: Strictly classify all named models, pretrained language models, checkpoints, and baselines as METHOD (e.g., "BERT", "RoBERTa-base", "IndoBERT", "ResNet", "SVM baseline"), NEVER as Material.
4. [Datasets & Corpora are MATERIAL]: Classify named datasets, corpora, or benchmark collections as MATERIAL (e.g., "CIFAR-10", "GLUE benchmark", "Kaggle dataset").
5. [Anaphoric Phrases as GENERIC]: Label phrases such as "our method", "this framework", "the proposed model" strictly as Generic.
6. [Multi-Unit Retention]: If a term appears in multiple units, list it under each unit where it occurs.

DON'TS:
1. [NO Misclassifying Models as Material]: NEVER label a neural model, pretrained checkpoint, or algorithm as Material simply because it is used as an experimental foundation or resource.
2. [NO Bare Generic Nouns]: DO NOT extract bare, isolated common nouns like "word", "dataset", "image", "model", "metrics", "approach", or "system" unless they form an integral part of a specific named concept (e.g., "ImageNet" or "attention model").
3. [NO Bare Verbs or Adjectives]: DO NOT extract isolated verbs (e.g., "fine-tuned", "evaluated") or adjectives (e.g., "deep", "neural") alone. Only extract nominalized methods (e.g., "fine-tuning").
4. [NO Numbers, Dates, or Author Names]: Skip raw numbers, percentages, years, publication venues, and author names.
5. [NO Hallucinated Entities]: NEVER introduce concepts or terms that do not appear verbatim in the unit text.

### 5. CHAIN OF THOUGHT (CoT Reasoning & Self-Verification)
Before writing the JSON output, conduct a brief 3-step analysis for each unit:
1. Candidate Identification: Scan the unit for technical noun phrases representing scientific artifacts, applications, or metrics.
2. Taxonomic Disambiguation:
   - Is it a model, architecture, or algorithm? -> METHOD (verify it is NOT tagged Material).
   - Is it an application, problem, or objective? -> TASK.
   - Is it a dataset, corpus, or hardware? -> MATERIAL.
   - Is it a vague referring phrase ("this method")? -> GENERIC.
3. Verbatim & Boundary Check: Verify that every candidate term is an exact substring of the unit text and represents a complete concept, avoiding bare isolated nouns.

### 6. OUTPUT FORMAT
Provide the brief analysis first, followed by exactly ONE valid JSON object conforming to this schema:
{"mentions": [{"unit": "s<k>.<j>", "text": "<exact verbatim string>", "type": "<Task|Method|Metric|Material|OtherScientificTerm|Generic>"}]}

If no units contain any scientific terms, return:
{"mentions": []}

### 7. EXAMPLES

Example 1: Disambiguating Pretrained Models, Tasks, Metrics, and Materials
Units:
[s1]
  s1.1: We fine-tune Indonesian BERT models for named entity recognition.
  s1.2: This approach reaches an F1 score of 91.2% on the Indo4B dataset.
Analysis:
- "Indonesian BERT models": Pretrained neural model variant -> Method (NOT Material).
- "named entity recognition": Target NLP problem -> Task.
- "This approach": Vague anaphoric reference -> Generic.
- "F1 score": Quantitative performance measure -> Metric.
- "Indo4B dataset": Named corpus/dataset -> Material.
JSON:
{"mentions": [
  {"unit": "s1.1", "text": "Indonesian BERT models", "type": "Method"},
  {"unit": "s1.1", "text": "named entity recognition", "type": "Task"},
  {"unit": "s1.2", "text": "This approach", "type": "Generic"},
  {"unit": "s1.2", "text": "F1 score", "type": "Metric"},
  {"unit": "s1.2", "text": "Indo4B dataset", "type": "Material"}
]}

Example 2: Maximal Noun Phrases vs. Bare Generic Nouns & OtherScientificTerm
Units:
[s1]
  s1.1: Multi-head attention mechanisms suffer from attention weights collapse and severe overfitting.
Analysis:
- "Multi-head attention mechanisms": Specific architectural technique -> Method. Avoid extracting bare noun "mechanisms".
- "attention weights collapse": Specific degradation phenomenon -> OtherScientificTerm.
- "overfitting": General machine learning phenomenon -> OtherScientificTerm.
JSON:
{"mentions": [
  {"unit": "s1.1", "text": "Multi-head attention mechanisms", "type": "Method"},
  {"unit": "s1.1", "text": "attention weights collapse", "type": "OtherScientificTerm"},
  {"unit": "s1.1", "text": "overfitting", "type": "OtherScientificTerm"}
]}

### 8. STOP CONDITION
After the brief analysis, output strictly the single JSON object starting with "{" and ending with "}". Do not include any explanations, markdown notes, or conversational text after the final "}".

### UNITS
<<UNITS>>
"""


class MentionsResult(BaseModel):
    units: list[SentenceUnit] = Field(default_factory=list)  # copies of the input with `mentions` set
    warnings: list[str] = Field(default_factory=list)
    diagnostics: dict = Field(default_factory=dict)


def _build_prompt(units: list[SentenceUnit]) -> str:
    lines: list[str] = []
    current: Optional[int] = None
    for unit in units:
        if unit.sentence_id != current:
            current = unit.sentence_id
            lines.append(f"[s{current}]")
        lines.append(f"  {unit.unit_id}: {unit.text}")
    return MENTIONS_PROMPT.replace("<<UNITS>>", "\n".join(lines))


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


def _place(units: list[SentenceUnit], draft: MentionsDraft) -> tuple[dict[str, list[EntityMention]], dict]:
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

    for item in draft.mentions:
        key = (item.unit.strip(), item.text)
        if key in seen:  # the same term listed twice for one unit: the second listing adds nothing
            continue
        seen.add(key)
        counters["drafts"] += 1
        unit = by_id.get(item.unit.strip())
        if unit is None:
            counters["unknown_unit"] += 1
            continue
        if item.type not in _TYPES:
            counters["unknown_type"] += 1
            continue
        spans = _occurrences(unit.text, item.text) if item.text.strip() else []
        if not spans:
            counters["unplaced"] += 1
            counters["unplaced_terms"].append(f"{item.unit}:{item.text}")
            continue
        if item.type == _DROPPED_TYPE:
            counters["generic"] += 1
            continue
        labels_of[item.text].add(item.type)
        candidates[unit.unit_id].extend((start, end, item.type, unit.text[start:end]) for start, end in spans)

    located: dict[str, list[EntityMention]] = {}
    for unit_id, found in candidates.items():
        kept, dropped = _resolve_overlaps(found)
        counters["overlap_dropped"] += dropped
        located[unit_id] = [
            EntityMention(text=text, entity_type=kind, span=(start, end)) for start, end, kind, text in kept
        ]
    counters["two_type_strings"] = sorted(text for text, kinds in labels_of.items() if len(kinds) > 1)
    return located, counters


# --- Cache ---

_CACHE_LOCK = threading.Lock()


def _mentions_cache_key(model: str, units: list[SentenceUnit]) -> str:
    payload = json.dumps([[u.unit_id, u.text] for u in units], ensure_ascii=False)
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()
    return hashlib.sha1(f"{MENTIONS_PROMPT_VERSION}|{model}|{digest}".encode("utf-8")).hexdigest()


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
        cache[key] = {"model": model, "prompt_version": MENTIONS_PROMPT_VERSION, **record}
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(target)


# --- Entry point ---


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

    One LLM call over all units; the LLM returns unit ids and verbatim strings, code locates them. At most
    `MENTIONS_ATTEMPTS` attempts; after that the paper has no mentions, with a warning. Every kept mention is a verbatim
    substring of its unit text. Synchronous: callers run it in a thread.
    """
    if not units:
        return MentionsResult(diagnostics=_diagnostics([], {}))

    model = settings.mentions_model or settings.llm_model
    warnings: list[str] = []
    key = _mentions_cache_key(model, units)
    try:
        cached = _load_cached(settings.mentions_cache_path, key)
    except (OSError, ValueError) as exc:  # unreadable or corrupt cache: treat as a miss
        cached = None
        warnings.append(f"Sentence-mention cache unreadable, regenerating: {exc}")
    if cached is not None:
        try:
            located = {
                unit_id: [EntityMention(text=t, entity_type=k, span=(s, e)) for t, k, s, e in rows]
                for unit_id, rows in cached["mentions"].items()
            }
            attached = _attach(units, paper_id, located)
            return MentionsResult(units=attached, warnings=warnings, diagnostics=cached["diagnostics"])
        except (KeyError, TypeError, ValueError) as exc:
            warnings.append(f"Sentence-mention cache entry unusable, regenerating: {exc}")

    if llm is None:
        call_settings = settings.model_copy(update={"llm_model": model, "llm_temperature": 0.0})

        def llm(prompt: str) -> str:
            return complete_text(call_settings, prompt)

    prompt = _build_prompt(units)
    located: Optional[dict[str, list[EntityMention]]] = None
    counters: dict = {}
    last_error: Optional[Exception] = None
    for _ in range(MENTIONS_ATTEMPTS):
        try:
            located, counters = _place(units, parse_json_payload(llm(prompt), MentionsDraft))
            break
        except Exception as exc:  # bad JSON / schema / transient LLM error: counts as an attempt
            last_error = exc

    if located is None:
        warnings.append(f"Sentence mentions for paper {paper_id}: LLM answer unusable, no mentions: {last_error}")
        return MentionsResult(units=_attach(units, paper_id, {}), warnings=warnings, diagnostics=_diagnostics(units, {}))

    attached = _attach(units, paper_id, located)
    diagnostics = _diagnostics(attached, counters)
    if diagnostics["dropped_rate"] > 0:
        warnings.append(
            f"Sentence mentions for paper {paper_id}: dropped {diagnostics['unknown_unit']} unknown-unit, "
            f"{diagnostics['unknown_type']} unknown-type and {diagnostics['unplaced']} unplaced mentions."
        )
    result = MentionsResult(units=attached, warnings=warnings, diagnostics=diagnostics)
    record = {
        "mentions": {
            unit.unit_id: [[m.text, m.entity_type, m.span[0], m.span[1]] for m in unit.mentions]
            for unit in attached
            if unit.mentions
        },
        "diagnostics": diagnostics,
    }
    try:
        _store_cached(settings.mentions_cache_path, key, model, record)
    except OSError as exc:
        result.warnings.append(f"Sentence-mention cache not written: {exc}")
    return result
