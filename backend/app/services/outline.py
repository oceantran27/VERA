from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Awaitable, Callable, Optional

from app.config import Settings
from app.llm import complete_text, parse_json_payload
from app.models import (
    BACKGROUND_SECTION_DEFINITION,
    BACKGROUND_SECTION_NAME,
    Outline,
    OutlineDraft,
    OutlineSection,
    Paper,
    RhetoricalType,
    SentenceUnit,
)

# Bump when the prompt below changes: it invalidates cached outlines (DEC-ARCH-25, DEC-ARCH-32).
OUTLINE_PROMPT_VERSION = "v14"
OUTLINE_ATTEMPTS = 3  # the first answer plus two more asks (unreadable answer, bound violation or papers left out)
MIN_PAPERS_FOR_OUTLINE = 4  # the paragraph bound is N // 2 and a bound below 2 leaves no outline to draw
EXCLUDED_ROLES = (RhetoricalType.BACKGROUND, RhetoricalType.OTHER)  # roles that add nothing to the grouping

# (question, paper cards, max paragraphs, correction text or None) -> OutlineDraft. Synchronous, runs in a worker
# thread; tests inject answers saved from real runs.
Drafter = Callable[[str, list[dict], int, Optional[str]], OutlineDraft]


class OutlineCoverageError(ValueError):
    """The outline still leaves papers out after every ask (DEC-ARCH-32): the report gets no outline."""


OutlineBuilder = Callable[[str, list[Paper], list[SentenceUnit], Settings], Awaitable[Outline]]

OUTLINE_PROMPT = """### 1. ROLE
You are a Senior Academic Literature Editor who plans the paragraph structure of the related-work section of a research paper.

### 2. TASK
Given a research question and N candidate papers (title and the key sentences of the abstract), propose an ordered outline of paragraphs and place EVERY paper. Paragraph 1 is always the Background and is already defined. First define the other paragraphs: each answers ONE sub-question derived from the research question. Then go through the papers one by one and state, for each, which paragraphs it belongs to.

### 3. CONTEXT
- Input: a research question, an integer `max_paragraphs`, and the candidate papers as a JSON list under INPUT. Each paper has an integer "id" (1 to N), a "title" and "sentences": the sentences of its abstract that state its objective, method or result. A paper with an empty "sentences" list is judged from its title alone.
- Downstream use: each paragraph is written as a synthesized paragraph that cites the papers placed in it, so the papers of a paragraph must be able to answer its sub-question together.
- Every candidate paper is relevant to the research question: an earlier stage already selected it. You organise the papers; you never judge or filter them. Every paper belongs to at least one paragraph.
- Paragraph 1 is always the Background: "<<BACKGROUND_QUESTION>>" It is already defined, so it is NOT listed in `paragraphs`. The paragraphs you define are numbered from 2, in the order you list them, and `max_paragraphs` limits only those.

### 4. INSTRUCTIONS (Do's & Don'ts)
DO'S:
1. [Question-Driven Paragraphs]: Derive every paragraph's `question` from the research question and the papers. It must be specific enough that some of the papers answer it and others do not (not a generic question such as "What approaches exist?").
2. [Self-Chosen Number]: Choose the number of paragraphs that the papers need. Use at most `max_paragraphs`. A paragraph with a single paper is allowed when that paper alone answers a sub-question.
3. [Evidence from the Paper Itself]: Decide membership from what the paper itself proposes, studies or finds, as stated in its title and sentences. Ignore incidental mentions of other methods, baselines and datasets.
4. [One Entry per Paper]: `papers` has exactly one entry for each id from 1 to N, in increasing order, and each entry lists at least one paragraph number. Never skip an id.
5. [Multiple Membership]: List a paper in every paragraph whose sub-question its own content answers; do not list it in a paragraph that it touches only incidentally.
6. [Background]: Paragraph 1 must hold at least one paper. Put there the papers that the other candidate papers build on most, and the papers that introduce the models, methods, theory, tools or resources the topic uses. A paper may be in paragraph 1 and in other paragraphs.
7. [Paper Notes]: For every paper write one `note`: one short clause saying what this paper contributes. When a paper fits only loosely, write a short neutral note that says what the paper proposes.
8. [Reading Order]: List the paragraphs from general or foundational to specific or derived, so that they read as one text. The first paragraph you list is number 2, the next number 3, and so on.
9. [Names]: `name` is a concise academic title of 2 to 6 words.

DON'TS:
1. [NO Orthogonal Grouping]: NEVER group papers by dataset, application domain, model size or evaluation metric unless the research question asks for it.
2. [NO Invented Numbers]: Use only the paper ids 1 to N, the paragraph number 1 and the paragraph numbers you defined, verbatim.
3. [NO Catch-All Names]: NEVER name a paragraph after a paper or an author, or "Background", "Introduction", "Related Work", "Other" or "Miscellaneous".
4. [NO Repetition]: NEVER list the same paragraph number twice for one paper.
5. [NO Unsupported Notes]: NEVER state in a note more than the paper's title and sentences say.

### 5. CHAIN OF THOUGHT (CoT Reasoning)
Reason silently in these steps and do NOT write the reasoning in the output:
1. Decompose the research question into the sub-questions that the candidate papers can answer.
2. For each paper, extract what it proposes, studies or finds, ignoring baselines and datasets it only mentions.
3. Choose the papers of the Background. Define the other paragraphs. For a paper that matches no topic sub-question and is not a Background paper, add or widen a paragraph about the role it plays for the topic. Keep their number within `max_paragraphs` and order them.
4. Go through the papers from 1 to N and assign each to every paragraph its own content answers; check that no id is skipped.
5. Write each note.

### 6. OUTPUT FORMAT
Output exactly ONE valid JSON object with this schema:
{
  "paragraphs": [
    {"name": "<2 to 6 words>", "question": "<the sub-question this paragraph answers>"}
  ],
  "papers": [
    {"id": <paper id>, "paragraphs": [<paragraph numbers, 1 for the Background>], "note": "<what this paper contributes>"}
  ]
}

### 7. EXAMPLES
Example 1: One paper in three paragraphs, one paper in the Background
Question: How do parameter-efficient methods adapt large language models?
Max paragraphs: 3
Papers:
[
  {"id": 1, "title": "Low-Rank Adaptation of Large Language Models", "sentences": ["We freeze the pre-trained weights and inject trainable low-rank matrices into attention layers.", "The method matches full fine-tuning quality with far fewer trainable parameters."]},
  {"id": 2, "title": "Adapter Modules for Transfer Learning", "sentences": ["We insert small bottleneck adapter layers into a frozen transformer.", "Adapters reach near full fine-tuning accuracy while training few parameters."]},
  {"id": 3, "title": "Prefix-Tuning: Optimizing Continuous Prompts", "sentences": ["We prepend trainable continuous vectors to the keys and values of every layer and keep the language model frozen."]},
  {"id": 4, "title": "Combining Low-Rank and Adapter Updates", "sentences": ["We combine low-rank updates with bottleneck adapters in one framework.", "The combination improves accuracy over either alone on language understanding benchmarks."]},
  {"id": 5, "title": "Quantized Low-Rank Finetuning of Large Models", "sentences": ["We quantize the frozen model to four bits and train low-rank matrices on top of it."]},
  {"id": 6, "title": "Attention Is All You Need", "sentences": ["We propose the Transformer, a network architecture based solely on attention mechanisms."]}
]
Answer:
{
  "paragraphs": [
    {"name": "Placement of Trainable Parameters", "question": "At which points of a frozen pretrained model do methods add trainable parameters?"},
    {"name": "Low-Rank Weight Updates", "question": "How are weight updates parameterized as low-rank matrices and what do they save?"},
    {"name": "Bottleneck Adapter Layers", "question": "How do bottleneck adapters trade trainable parameters against accuracy?"}
  ],
  "papers": [
    {"id": 1, "paragraphs": [2, 3], "note": "adds low-rank matrices to attention layers and matches full fine-tuning"},
    {"id": 2, "paragraphs": [2, 4], "note": "inserts bottleneck layers and reaches near full fine-tuning accuracy"},
    {"id": 3, "paragraphs": [2], "note": "prepends trainable vectors to keys and values"},
    {"id": 4, "paragraphs": [2, 3, 4], "note": "combines low-rank updates with adapters for higher accuracy"},
    {"id": 5, "paragraphs": [3], "note": "trains low-rank matrices on a four-bit quantized model"},
    {"id": 6, "paragraphs": [1], "note": "proposes the attention-based Transformer architecture"}
  ]
}
Note: Paper 4 is in three paragraphs because its own method answers each question; paper 6 does not study adaptation, so it goes to the Background (paragraph 1) as the architecture the methods build on.

Example 2: A paragraph with a single paper
Question: How do dense retrievers use negative examples?
Max paragraphs: 3
Papers:
[
  {"id": 1, "title": "Dense Passage Retrieval for Open-Domain Question Answering", "sentences": ["We train a dual encoder with in-batch negative passages."]},
  {"id": 2, "title": "Hard Negative Mining for Dense Retrieval", "sentences": ["We mine hard negatives iteratively with the current encoder.", "Hard negatives improve recall over random negatives."]},
  {"id": 3, "title": "Cross-Batch Memory for Contrastive Retrieval", "sentences": ["We keep a queue of negative embeddings from earlier batches to enlarge the pool of negatives."]},
  {"id": 4, "title": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", "sentences": ["We pre-train deep bidirectional representations that are fine-tuned for many tasks."]},
  {"id": 5, "title": "Approximate Nearest Neighbor Negative Contrastive Learning for Dense Text Retrieval", "sentences": ["We select negatives from an asynchronously refreshed index of the encoder's own embeddings."]},
  {"id": 6, "title": "RoBERTa: A Robustly Optimized BERT Pretraining Approach", "sentences": ["We show that careful pre-training choices improve BERT on downstream benchmarks."]}
]
Answer:
{
  "paragraphs": [
    {"name": "Sources of Negative Passages", "question": "Where do the negative passages used to train a dense retriever come from?"},
    {"name": "Enlarging the Negative Pool", "question": "How can the pool of negatives grow beyond a single batch?"}
  ],
  "papers": [
    {"id": 1, "paragraphs": [2], "note": "uses the other passages of the batch as negatives"},
    {"id": 2, "paragraphs": [2], "note": "mines hard negatives with the current encoder"},
    {"id": 3, "paragraphs": [3], "note": "keeps a queue of negative embeddings from earlier batches"},
    {"id": 4, "paragraphs": [1], "note": "pre-trains a bidirectional transformer that is then fine-tuned"},
    {"id": 5, "paragraphs": [2], "note": "draws negatives from a refreshed index of its own embeddings"},
    {"id": 6, "paragraphs": [1], "note": "improves BERT through better pre-training choices"}
  ]
}
Note: Papers 4 and 6 are only in the Background. The last paragraph has a single paper because that paper alone answers its sub-question.

### 8. STOP CONDITION
Output only the single JSON object starting with "{" and ending with "}". Stop immediately after the closing brace. Do not include markdown commentary, notes or explanations outside the JSON object.

### INPUT
Question: <<QUESTION>>
Max paragraphs: <<MAX_PARAGRAPHS>>
Papers:
<<PAPERS>>
"""


def build_paper_cards(papers: list[Paper], units: list[SentenceUnit]) -> list[dict]:
    """The outline input of each paper: its title and the original sentences of the abstract that carry at least one
    unit whose role is not BACKGROUND or OTHER (a unit without a role is kept). The sentence is cut from the original
    abstract by the offsets of its parent sentence, so nothing is rewritten. A paper without such a sentence has an
    empty list and is judged from its title. Cards are numbered 1..N in the order of `papers`."""

    kept: dict[str, dict[int, tuple[int, int]]] = {}
    for unit in units:
        if unit.role in EXCLUDED_ROLES:
            continue
        kept.setdefault(unit.paper_id, {}).setdefault(unit.sentence_id, (unit.parent_start, unit.parent_end))
    cards: list[dict] = []
    for index, paper in enumerate(papers, start=1):
        abstract = paper.abstract or ""
        sentences = [abstract[start:end].strip() for _, (start, end) in sorted(kept.get(paper.id, {}).items())]
        cards.append({"id": index, "title": paper.title, "sentences": [text for text in sentences if text]})
    return cards


def _build_prompt(question: str, cards: list[dict], max_paragraphs: int, correction: Optional[str] = None) -> str:
    prompt = (
        OUTLINE_PROMPT
        .replace("<<QUESTION>>", question)
        .replace("<<MAX_PARAGRAPHS>>", str(max_paragraphs))
        .replace("<<BACKGROUND_QUESTION>>", BACKGROUND_SECTION_DEFINITION)
        .replace("<<PAPERS>>", json.dumps(cards, ensure_ascii=False, indent=2))
    )
    return f"{prompt}\n{correction}\n" if correction else prompt


def _correction_text(draft: OutlineDraft, missing: list[int], no_background: bool) -> str:
    """Appended to the prompt when an answer is incomplete: the previous answer and what it lacks (papers in no
    paragraph, a Background paragraph without a paper)."""
    previous = json.dumps(draft.model_dump(), ensure_ascii=False, indent=2)
    faults = []
    if missing:
        numbers = ", ".join(str(number) for number in missing)
        faults.append(f"it gives paper(s) {numbers} no valid paragraph, but every paper must belong to at least one paragraph")
    if no_background:
        faults.append("it places no paper in paragraph 1 (Background), but Background must hold at least one paper")
    return (
        "### CORRECTION\n"
        f"Your previous answer was:\n{previous}\n"
        f"It is incomplete: {'; '.join(faults)}. "
        "Return the COMPLETE answer again as one JSON object: keep what fits, correct the fault(s), include one entry "
        "for every id from 1 to N, and stay within `max_paragraphs`."
    )


def _outline_settings(settings: Settings) -> Settings:
    return settings.model_copy(
        update={"llm_model": settings.outline_model or settings.llm_model, "llm_temperature": 0.0}
    )


def _llm_drafter(settings: Settings, raw_log: Optional[list[dict]] = None) -> Drafter:
    outline_settings = _outline_settings(settings)

    def draft(question: str, cards: list[dict], max_paragraphs: int, correction: Optional[str] = None) -> OutlineDraft:
        raw = complete_text(outline_settings, _build_prompt(question, cards, max_paragraphs, correction))
        if raw_log is not None:
            raw_log.append({"step": "outline", "raw": raw})
        return parse_json_payload(raw, OutlineDraft)

    return draft


def repair_outline(
    draft: OutlineDraft, papers: list[Paper]
) -> tuple[list[OutlineSection], list[str], list[str]]:
    """Make the model's answer valid by code. Paragraph 1 is the fixed Background; the paragraphs the model lists are
    numbered from 2. Paper numbers outside 1..N and paragraph numbers outside 1..K+1 are dropped, a paper listed twice
    has its entries merged, a listed paragraph left without a valid paper or without a sub-question is dissolved, a
    repeated name gets a numeric suffix (a listed paragraph named like the Background too) and notes are
    whitespace-normalised. Within a section the papers keep the search-rank order. The Background section, when it
    holds a paper, comes first. A paper that no section holds, or an empty Background, is not repaired here:
    `build_outline` asks again. Returns (sections, dissolved names, one warning per repair)."""

    warnings: list[str] = []
    dissolved: list[str] = []
    names: set[str] = {BACKGROUND_SECTION_NAME.lower()}
    sections: list[OutlineSection] = []
    paragraph_count = len(draft.paragraphs)
    members: dict[int, set[str]] = {number: set() for number in range(1, paragraph_count + 2)}
    note_of: dict[str, str] = {}
    listed: set[str] = set()
    for item in draft.papers:
        if not 1 <= item.id <= len(papers):
            warnings.append(f"Outline: unknown paper number {item.id} dropped.")
            continue
        paper_id = papers[item.id - 1].id
        if paper_id in listed:
            warnings.append(f"Outline: paper number {item.id} listed twice; entries merged.")
        listed.add(paper_id)
        for number in item.paragraphs:
            if number in members:
                members[number].add(paper_id)
            else:
                warnings.append(f"Outline: paragraph number {number} of paper {item.id} does not exist; dropped.")
        note = " ".join(item.note.split())
        if note and paper_id not in note_of:
            note_of[paper_id] = note
    background_ids = [paper.id for paper in papers if paper.id in members[1]]
    if background_ids:
        sections.append(
            OutlineSection(
                name=BACKGROUND_SECTION_NAME,
                definition=BACKGROUND_SECTION_DEFINITION,
                paper_ids=background_ids,
                paper_notes={paper_id: note_of[paper_id] for paper_id in background_ids if paper_id in note_of},
            )
        )
    for number, raw in enumerate(draft.paragraphs, start=2):
        ids = [paper.id for paper in papers if paper.id in members[number]]
        notes = {paper_id: note_of[paper_id] for paper_id in ids if paper_id in note_of}
        question = " ".join(raw.question.split())
        if not ids or not question:
            dissolved.append(raw.name)
            warnings.append(f"Outline: paragraph '{raw.name}' has no valid paper or no sub-question; dissolved.")
            continue
        name = " ".join(raw.name.split()) or "Paragraph"
        base, suffix = name, 2
        while name.lower() in names:
            name, suffix = f"{base} ({suffix})", suffix + 1
        names.add(name.lower())
        sections.append(OutlineSection(name=name, definition=question, paper_ids=ids, paper_notes=notes))
    return sections, dissolved, warnings


def background_empty(sections: list[OutlineSection]) -> bool:
    """True when the outline has no Background section (paragraph 1 holds no paper)."""
    return not sections or sections[0].name != BACKGROUND_SECTION_NAME


def missing_numbers(sections: list[OutlineSection], papers: list[Paper]) -> list[int]:
    """The numbers (1..N) of the papers that no section holds."""
    placed = {paper_id for section in sections for paper_id in section.paper_ids}
    return [number for number, paper in enumerate(papers, start=1) if paper.id not in placed]


def _outline_cache_key(question: str, model: str, paper_ids: list[str], cards: list[dict]) -> str:
    digest = hashlib.sha1(json.dumps(cards, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    raw = f"{OUTLINE_PROMPT_VERSION}|{model}|{question}|{'|'.join(sorted(paper_ids))}|{digest}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _load_cached_outline(path: Optional[str], key: str) -> Optional[Outline]:
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        record = json.load(handle).get(key)
    return Outline.model_validate(record["outline"]) if record else None


def _store_cached_outline(path: Optional[str], key: str, question: str, outline: Outline) -> None:
    if not path:
        return
    target = Path(path)
    cache: dict = {}
    if target.exists():
        try:
            cache = json.loads(target.read_text(encoding="utf-8"))
        except ValueError:  # corrupt cache file (already reported as a warning on load): start a fresh one
            cache = {}
    cache[key] = {
        "question": question,
        "model": outline.model,
        "prompt_version": outline.prompt_version,
        "outline": outline.model_dump(),
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)


def _rate(count: int, total: int) -> float:
    return round(count / total, 3) if total else 0.0


async def build_outline(
    question: str,
    papers: list[Paper],
    units: list[SentenceUnit],
    settings: Settings,
    drafter: Optional[Drafter] = None,
) -> Outline:
    """Generate (or load from cache) the paragraph outline in one LLM call (DEC-ARCH-32).

    The model sees the question and every paper (title plus the abstract sentences that state an objective, method or
    result) and returns paragraphs: a name, the sub-question the paragraph answers and the papers that help answer it,
    each with a short note. Paragraph 1 is the fixed Background (the papers the topic builds on) and must hold a paper;
    the model chooses the other paragraphs, up to N // 2 of them; every paper must be in at least one paragraph and
    may be in several. An answer above the bound, unreadable, without a usable paragraph, leaving papers out or leaving
    the Background empty is asked for again (with the previous answer and the missing numbers) up to OUTLINE_ATTEMPTS answers in all;
    after that it raises (`OutlineCoverageError` when papers are still left out or the Background is empty).
    """
    paper_ids = [paper.id for paper in papers]
    if len(set(paper_ids)) != len(paper_ids):
        raise ValueError("paper ids must be unique")
    if len(papers) < MIN_PAPERS_FOR_OUTLINE:
        raise ValueError(f"an outline needs at least {MIN_PAPERS_FOR_OUTLINE} papers, got {len(papers)}")
    max_paragraphs = len(papers) // 2

    cards = build_paper_cards(papers, units)
    model = settings.outline_model or settings.llm_model
    warnings: list[str] = []
    key = _outline_cache_key(question, model, paper_ids, cards)
    try:
        cached = _load_cached_outline(settings.outline_cache_path, key)
    except (OSError, ValueError) as exc:  # unreadable or corrupt cache: treat as a miss
        cached = None
        warnings.append(f"Outline cache unreadable, regenerating: {exc}")
    if cached is not None:
        return cached

    raw_log: list[dict] = []  # the raw answers of the default LLM call (kept in diagnostics to audit the parsing)
    drafter = drafter or _llm_drafter(settings, raw_log)
    last_error: Optional[Exception] = None
    attempts = 0
    correction: Optional[str] = None
    first_answer_missing: Optional[int] = None  # papers the first readable answer left out
    first_answer_no_background = False  # whether the first readable answer left the Background empty
    for _ in range(OUTLINE_ATTEMPTS):
        attempts += 1
        try:
            draft = await asyncio.to_thread(drafter, question, cards, max_paragraphs, correction)
            if len(draft.paragraphs) > max_paragraphs:
                raise ValueError(f"the outline has {len(draft.paragraphs)} paragraphs, above the bound of {max_paragraphs}")
            sections, dissolved, repair_warnings = repair_outline(draft, papers)
            if not sections:
                raise ValueError("the outline has no usable paragraph")
            missing = missing_numbers(sections, papers)
            no_background = background_empty(sections)
            if first_answer_missing is None:
                first_answer_missing = len(missing)
                first_answer_no_background = no_background
            if missing or no_background:
                correction = _correction_text(draft, missing, no_background)
                raise OutlineCoverageError(
                    f"the outline leaves out paper number(s) {missing}" if missing else "the Background paragraph holds no paper"
                )
            break
        except Exception as exc:  # bad JSON / schema / bound / papers left out / transient LLM error: ask again, then raise
            last_error = exc
    else:
        assert last_error is not None
        last_error.raw_answers = raw_log  # the failure keeps every raw answer, so a failed report can be read afterwards
        raise last_error

    warnings.extend(repair_warnings)
    if attempts > 1:
        warnings.append(f"Outline: {attempts} LLM answers were needed; the first left {first_answer_missing} paper(s) out.")
    total = len(papers)
    membership = {paper.id: sum(paper.id in section.paper_ids for section in sections) for paper in papers}
    outline = Outline(
        sections=sections,
        diagnostics={
            "paper_count": total,
            "attempts": attempts,
            "sections_planned": len(draft.paragraphs),
            "sections_final": len(sections),
            "sections_removed": dissolved,
            "papers_per_section": [len(section.paper_ids) for section in sections],
            "first_answer_missing_count": first_answer_missing or 0,
            "first_answer_missing_rate": _rate(first_answer_missing or 0, total),
            "first_answer_background_empty": first_answer_no_background,
            "background_size": len(sections[0].paper_ids),
            "background_only_papers": [paper.id for paper in papers if membership[paper.id] == 1 and paper.id in sections[0].paper_ids],
            "multi_membership_rate": _rate(sum(count >= 2 for count in membership.values()), total),
            "title_only_papers": [paper.id for paper, card in zip(papers, cards) if not card["sentences"]],
            **({"raw_answers": raw_log} if raw_log else {}),
        },
        warnings=warnings,
        prompt_version=OUTLINE_PROMPT_VERSION,
        model=model,
    )
    try:
        _store_cached_outline(settings.outline_cache_path, key, question, outline)
    except OSError as exc:
        outline.warnings.append(f"Outline cache not written: {exc}")
    return outline
