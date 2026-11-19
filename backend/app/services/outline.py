"""P2 OutlineAgent: group the papers into outline sections (DEC-ARCH-34).

Papers are embedded as title plus abstract with the local model, linked to their nearest neighbours and split into
communities by Louvain (`group_papers`); a repair step joins one-paper groups to their closest group and caps the number
of groups. One model call names each group and states its sub-question (`build_cluster_outline`); a faulty answer is asked
again, and `fallback_group_names` gives code-made names if the model keeps failing.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Awaitable, Callable, Optional

import numpy as np

from app.config import Settings
from app.llm import complete_text, parse_json_payload
from app.models import (
    Outline,
    OutlineGroupsDraft,
    OutlineSection,
    Paper,
    SentenceUnit,
)

from app.services.query_frame_prompts import ASPECT_NAMING_ADDENDUM

MIN_PAPERS_FOR_OUTLINE = 4
OutlineBuilder = Callable[..., Awaitable[Outline]]  # (question, papers, units, settings[, aspects=...]) -> Outline


def _outline_settings(settings: Settings) -> Settings:
    return settings.model_copy(
        update={"llm_model": settings.outline_model or settings.llm_model, "llm_temperature": 0.0}
    )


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
        except ValueError:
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


# --- Algorithmic paper grouping (DEC-ARCH-34; local embeddings + Louvain) -----------------------------
CLUSTER_NEIGHBOURS = 3
CLUSTER_RESOLUTION = 1.2
CLUSTER_SEED = 0


def paper_embedding_texts(papers: list[Paper]) -> list[str]:
    return [f"{paper.title}. {paper.abstract or ''}".strip() for paper in papers]


def embed_papers(papers: list[Paper], settings: Settings) -> np.ndarray:
    """Unit-length embeddings of title + abstract from the local model, so the grouping is free and reproducible
    whatever the remote embedding settings are."""
    from app.embeddings import load_local_embedding_model

    model = load_local_embedding_model(settings.local_embedding_model)
    return np.asarray(model.encode(paper_embedding_texts(papers), normalize_embeddings=True), dtype=float)


def _mean_similarity(similarity: np.ndarray, left: list[int], right: list[int]) -> float:
    return float(similarity[np.ix_(left, right)].mean())


def _merge_into_closest(groups: list[list[int]], index: int, similarity: np.ndarray) -> None:
    """Merge group `index` into the group with the highest mean similarity to it (ties: the earlier group)."""
    others = [other for other in range(len(groups)) if other != index]
    best = max(others, key=lambda other: (_mean_similarity(similarity, groups[index], groups[other]), -other))
    groups[best] = sorted(groups[best] + groups[index])
    del groups[index]


def group_papers(
    similarity: np.ndarray,
    years: list[Optional[int]],
    neighbours: int = CLUSTER_NEIGHBOURS,
    resolution: float = CLUSTER_RESOLUTION,
    seed: int = CLUSTER_SEED,
) -> tuple[list[list[int]], dict]:
    """Group the papers by the communities of their nearest-neighbour similarity graph. Returns (groups of paper
    indices, diagnostics). Every paper is in exactly one group; code then merges a one-paper group into its most
    similar group and merges the smallest groups until there are at most N // 2 (at least 1). Groups are ordered by
    mean publication year ascending (papers without a year last), then larger first. `similarity` is a symmetric N x N
    matrix; the answer depends on nothing else, so it is the same for the same input and seed."""
    import networkx as nx

    count = similarity.shape[0]
    if count == 0:
        return [], {}
    # Similarity graph: each paper is linked to its `neighbours` most similar papers. The edge weight is the similarity (an edge
    # that both papers propose keeps the larger weight); a pair with no positive similarity gets no edge. The ranking breaks
    # ties by index so that the same matrix always gives the same graph.
    graph = nx.Graph()
    graph.add_nodes_from(range(count))
    for i in range(count):
        ranked = sorted((j for j in range(count) if j != i), key=lambda j: (-similarity[i, j], j))
        for j in ranked[:neighbours]:
            weight = float(similarity[i, j])
            if weight > 0:
                graph.add_edge(i, j, weight=max(weight, graph[i][j]["weight"]) if graph.has_edge(i, j) else weight)
    # Louvain is randomised; a fixed seed makes the grouping reproducible. Sorting makes the group order independent of the library.
    communities = nx.community.louvain_communities(graph, weight="weight", resolution=resolution, seed=seed)
    groups = sorted((sorted(community) for community in communities), key=lambda group: group[0])
    diagnostics: dict = {
        "neighbours": neighbours,
        "resolution": resolution,
        "seed": seed,
        "communities": [len(group) for group in groups],
    }
    # Repair 1: a one-paper group cannot be a paragraph, so it joins the group it is most similar to.
    singletons_merged = 0
    while len(groups) > 1 and any(len(group) == 1 for group in groups):
        _merge_into_closest(groups, next(i for i, group in enumerate(groups) if len(group) == 1), similarity)
        singletons_merged += 1
    # Repair 2: at most N // 2 groups, so that an average group has two papers or more; the smallest group is merged first.
    cap_merges = 0
    bound = max(1, count // 2)
    while len(groups) > bound:
        smallest = min(range(len(groups)), key=lambda i: (len(groups[i]), groups[i][0]))
        _merge_into_closest(groups, smallest, similarity)
        cap_merges += 1

    # Reading order of the paragraphs: older groups first (mean year; no year last), larger first on ties, then by first index.
    def order_key(group: list[int]) -> tuple[float, int, int]:
        known = [years[i] for i in group if years[i] is not None]
        return (sum(known) / len(known) if known else float("inf"), -len(group), group[0])

    groups.sort(key=order_key)
    diagnostics.update(singletons_merged=singletons_merged, cap_merges=cap_merges, groups=[len(group) for group in groups])
    return groups, diagnostics


# --- Cluster outline: the groups above plus one LLM call that names them (DEC-ARCH-34) -----------------
CLUSTER_OUTLINE_PROMPT_VERSION = "v1"
CLUSTER_OUTLINE_ATTEMPTS = 2
CLUSTER_CARD_SENTENCES = 2
CLUSTER_FALLBACK_QUESTION = "How do these papers address the research question?"

GroupNamer = Callable[[str, list[dict], Optional[str]], OutlineGroupsDraft]

CLUSTER_OUTLINE_PROMPT = """### 1. ROLE
You are a Senior Academic Literature Editor who names the paragraphs of the related-work section of a research paper.

### 2. TASK
Given a research question and G groups of candidate papers, write for EACH group a paragraph name and the ONE sub-question that the paragraph answers. The groups are final: an algorithm already placed every paper in exactly one group by the similarity of the papers.

### 3. CONTEXT
- Input: a research question and the groups as a JSON list under INPUT. Each group has an integer "id" (1 to G) and its "papers"; each paper has a "title" and "sentences": the first sentences of its abstract.
- Downstream use: each group is written as one paragraph that cites the papers of the group, so the sub-question must be one that the papers of the group answer together. The groups are listed in reading order, so the names should read as one text.
- Every paper is relevant to the research question: an earlier stage already selected it. You never move, drop or judge a paper, and you never add or remove a group.

### 4. INSTRUCTIONS (Do's & Don'ts)
DO'S:
1. [One Entry per Group]: `groups` has exactly one entry for each id from 1 to G, in increasing order.
2. [Question-Driven]: Derive each `question` from the research question and from what the papers of that group share. It must be specific to the group (not a generic question such as "What approaches exist?").
3. [Evidence from the Papers]: Decide the shared theme from the titles and sentences of the group's papers. Ignore incidental mentions of other methods, baselines and datasets.
4. [Mixed Groups]: When the papers of a group share little, name the role they play for the topic (for example the models or theory it builds on) and ask the sub-question about that role.
5. [Names]: `name` is a concise academic title of 2 to 6 words that is different for every group.

DON'TS:
1. [NO Regrouping]: NEVER mention or move a paper to another group, and never ask a question that only one paper of the group answers when the group has several papers.
2. [NO Catch-All Names]: NEVER name a group after a paper or an author, or "Background", "Introduction", "Related Work", "Other" or "Miscellaneous".
3. [NO Invented Numbers]: Use only the group ids 1 to G, verbatim.
4. [NO Unsupported Content]: NEVER state in a name or a question more than the titles and sentences of the group's papers support.

### 5. CHAIN OF THOUGHT (CoT Reasoning)
Reason silently in these steps and do NOT write the reasoning in the output:
1. For each group, extract what its papers propose, study or find, ignoring baselines and datasets they only mention.
2. Find the theme the papers of the group share, or the role they play for the topic.
3. Write the sub-question that the group answers, then a short name for it.
4. Check that no id from 1 to G is skipped, that every name is different and that the names read in the order given.

### 6. OUTPUT FORMAT
Output exactly ONE valid JSON object with this schema:
{
  "groups": [
    {"id": <group id>, "name": "<2 to 6 words>", "question": "<the sub-question this paragraph answers>"}
  ]
}

### 7. EXAMPLES
Example 1: Three groups
Question: How do parameter-efficient methods adapt large language models?
Groups:
[
  {"id": 1, "papers": [
    {"title": "Attention Is All You Need", "sentences": ["We propose the Transformer, a network architecture based solely on attention mechanisms."]},
    {"title": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", "sentences": ["We pre-train deep bidirectional representations that are fine-tuned for many tasks."]}
  ]},
  {"id": 2, "papers": [
    {"title": "Low-Rank Adaptation of Large Language Models", "sentences": ["We freeze the pre-trained weights and inject trainable low-rank matrices into attention layers."]},
    {"title": "Quantized Low-Rank Finetuning of Large Models", "sentences": ["We quantize the frozen model to four bits and train low-rank matrices on top of it."]}
  ]},
  {"id": 3, "papers": [
    {"title": "Adapter Modules for Transfer Learning", "sentences": ["We insert small bottleneck adapter layers into a frozen transformer."]},
    {"title": "Prefix-Tuning: Optimizing Continuous Prompts", "sentences": ["We prepend trainable continuous vectors to the keys and values of every layer and keep the language model frozen."]}
  ]}
]
Answer:
{
  "groups": [
    {"id": 1, "name": "Pretrained Transformer Foundations", "question": "Which pretrained transformer models do parameter-efficient methods adapt?"},
    {"id": 2, "name": "Low-Rank Weight Updates", "question": "How are weight updates parameterized as low-rank matrices, and what do they save?"},
    {"id": 3, "name": "Added Trainable Modules", "question": "How do methods add small trainable modules to a frozen model?"}
  ]
}
Note: Group 1 holds papers that do not study adaptation, so it is named after the role they play for the topic.

### 8. STOP CONDITION
Output only the single JSON object starting with "{" and ending with "}". Stop immediately after the closing brace. Do not include markdown commentary, notes or explanations outside the JSON object.

### INPUT
Question: <<QUESTION>>
Groups:
<<GROUPS>>
"""


def build_group_cards(groups: list[list[int]], papers: list[Paper]) -> list[dict]:
    """The naming input of each group (numbered 1..G in the given order): per paper its title and the first
    `CLUSTER_CARD_SENTENCES` sentences of the original abstract, cut by the sentence splitter so nothing is rewritten."""
    from app.utils.sentence_splitter import split_abstract_into_sentences

    cards: list[dict] = []
    for number, group in enumerate(groups, start=1):
        members = []
        for index in group:
            paper = papers[index]
            sentences = [s.text.strip() for s in split_abstract_into_sentences(paper.abstract or "")][:CLUSTER_CARD_SENTENCES]
            members.append({"title": paper.title, "sentences": [text for text in sentences if text]})
        cards.append({"id": number, "papers": members})
    return cards


ASPECT_PROMPT_SUFFIX = "-aspect"  # version suffix of the naming prompt when the aspects of the query are given (DEC-ARCH-37)
STOP_CONDITION_HEADING = "### 8. STOP CONDITION"


def aspect_naming_prompt(aspects: list[str]) -> str:
    """`CLUSTER_OUTLINE_PROMPT` with the aspect block inserted before its STOP CONDITION; the measured prompt is not edited."""
    assert STOP_CONDITION_HEADING in CLUSTER_OUTLINE_PROMPT
    listed = chr(10).join(f"- {label}" for label in aspects)
    block = ASPECT_NAMING_ADDENDUM.replace("<ASPECTS>", listed)
    return CLUSTER_OUTLINE_PROMPT.replace(STOP_CONDITION_HEADING, block + STOP_CONDITION_HEADING, 1)


def _group_prompt(question: str, cards: list[dict], correction: Optional[str] = None, aspects: Optional[list[str]] = None) -> str:
    template = aspect_naming_prompt(aspects) if aspects else CLUSTER_OUTLINE_PROMPT
    prompt = template.replace("<<QUESTION>>", question).replace(
        "<<GROUPS>>", json.dumps(cards, ensure_ascii=False, indent=2)
    )
    return f"{prompt}\n{correction}\n" if correction else prompt


def group_name_faults(draft: OutlineGroupsDraft, group_count: int) -> list[str]:
    """What is wrong with a naming answer: ids that are not exactly 1..G, an empty name or question, a repeated name."""
    faults: list[str] = []
    ids = [item.id for item in draft.groups]
    expected = list(range(1, group_count + 1))
    if sorted(ids) != expected:
        faults.append(f"it must have exactly one entry for each id from 1 to {group_count}, but its ids are {ids}")
    named = [item for item in draft.groups if item.id in expected]
    empty = [item.id for item in named if not " ".join(item.name.split()) or not " ".join(item.question.split())]
    if empty:
        faults.append(f"group(s) {empty} have an empty name or question")
    seen: dict[str, int] = {}
    repeated = sorted({item.id for item in named if seen.setdefault(" ".join(item.name.lower().split()), item.id) != item.id})
    if repeated:
        faults.append(f"group(s) {repeated} repeat the name of another group")
    return faults


def _group_correction(draft: OutlineGroupsDraft, faults: list[str]) -> str:
    previous = json.dumps(draft.model_dump(), ensure_ascii=False, indent=2)
    return (
        "### CORRECTION\n"
        f"Your previous answer was:\n{previous}\n"
        f"It is faulty: {'; '.join(faults)}. "
        "Return the COMPLETE answer again as one JSON object with one entry per group, a different name for every group."
    )


def fallback_group_names(groups: list[list[int]], similarity: np.ndarray, papers: list[Paper]) -> list[tuple[str, str]]:
    """Names without the LLM: the title of the paper most similar to the rest of its group, and a generic question."""
    names: list[tuple[str, str]] = []
    for group in groups:
        centre = max(group, key=lambda i: (float(similarity[i, group].mean()), -i))
        names.append((papers[centre].title, CLUSTER_FALLBACK_QUESTION))
    return names


def _llm_namer(settings: Settings, raw_log: Optional[list[dict]] = None, aspects: Optional[list[str]] = None) -> GroupNamer:
    outline_settings = _outline_settings(settings)

    def name(question: str, cards: list[dict], correction: Optional[str] = None) -> OutlineGroupsDraft:
        raw = complete_text(outline_settings, _group_prompt(question, cards, correction, aspects))
        if raw_log is not None:
            raw_log.append({"step": "cluster_outline", "raw": raw})
        return parse_json_payload(raw, OutlineGroupsDraft)

    return name


def _cluster_cache_key(question: str, model: str, paper_ids: list[str], cards: list[dict], aspects: Optional[list[str]] = None) -> str:
    digest = hashlib.sha1(json.dumps(cards, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    version = CLUSTER_OUTLINE_PROMPT_VERSION + (ASPECT_PROMPT_SUFFIX + "|" + "|".join(aspects) if aspects else "")
    raw = f"cluster|{version}|{model}|{question}|{'|'.join(paper_ids)}|{digest}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


async def build_cluster_outline(
    question: str,
    papers: list[Paper],
    units: list[SentenceUnit],
    settings: Settings,
    namer: Optional[GroupNamer] = None,
    aspects: Optional[list[str]] = None,
) -> Outline:
    """Paragraph outline without LLM grouping (DEC-ARCH-34): the papers are grouped by the communities of their similarity graph
    (`group_papers`, no paper left out, no empty group) and one LLM call names each group and states its sub-question.
    The answer is checked by code and asked for again once with the faults listed; if it is still faulty the groups get
    deterministic names and the outline records that in `warnings` and `diagnostics`. Cached like the legacy outline."""
    paper_ids = [paper.id for paper in papers]
    if len(set(paper_ids)) != len(paper_ids):
        raise ValueError("paper ids must be unique")
    if len(papers) < MIN_PAPERS_FOR_OUTLINE:
        raise ValueError(f"an outline needs at least {MIN_PAPERS_FOR_OUTLINE} papers, got {len(papers)}")

    embeddings = await asyncio.to_thread(embed_papers, papers, settings)
    similarity = embeddings @ embeddings.T
    groups, grouping = group_papers(similarity, [paper.year for paper in papers])
    cards = build_group_cards(groups, papers)
    model = settings.outline_model or settings.llm_model
    warnings: list[str] = []
    key = _cluster_cache_key(question, model, paper_ids, cards, aspects)
    try:
        cached = _load_cached_outline(settings.outline_cache_path, key)
    except (OSError, ValueError) as exc:
        cached = None
        warnings.append(f"Outline cache unreadable, regenerating: {exc}")
    if cached is not None:
        return cached

    raw_log: list[dict] = []
    namer = namer or _llm_namer(settings, raw_log, aspects)
    correction: Optional[str] = None
    draft: Optional[OutlineGroupsDraft] = None
    last_faults: list[str] = []
    attempts = 0
    for _ in range(CLUSTER_OUTLINE_ATTEMPTS):
        attempts += 1
        try:
            answer = await asyncio.to_thread(namer, question, cards, correction)
        except Exception as exc:
            last_faults = [f"the answer was not usable: {exc}"]
            continue
        last_faults = group_name_faults(answer, len(groups))
        if not last_faults:
            draft = answer
            break
        correction = _group_correction(answer, last_faults)
    if draft is not None:
        named = {item.id: (" ".join(item.name.split()), " ".join(item.question.split())) for item in draft.groups}
        names = [named[number] for number in range(1, len(groups) + 1)]
    else:
        names = fallback_group_names(groups, similarity, papers)
        warnings.append(f"Cluster outline: naming failed after {attempts} answer(s) ({'; '.join(last_faults)}); groups use fallback names.")
    if attempts > 1 and draft is not None:
        warnings.append(f"Cluster outline: {attempts} LLM answers were needed.")

    used: set[str] = set()
    sections: list[OutlineSection] = []
    for group, (name, sub_question) in zip(groups, names):
        base, suffix, unique = name, 2, name
        while unique.lower() in used:
            unique, suffix = f"{base} ({suffix})", suffix + 1
        used.add(unique.lower())
        sections.append(OutlineSection(name=unique, definition=sub_question, paper_ids=[papers[i].id for i in group]))
    outline = Outline(
        sections=sections,
        diagnostics={
            "mode": "cluster",
            "paper_count": len(papers),
            "attempts": attempts,
            "naming_fallback": draft is None,
            "sections_final": len(sections),
            "papers_per_section": [len(section.paper_ids) for section in sections],
            "grouping": grouping,
            "embedding_model": settings.local_embedding_model,
            **({"raw_answers": raw_log} if raw_log else {}),
        },
        warnings=warnings,
        prompt_version=CLUSTER_OUTLINE_PROMPT_VERSION + (ASPECT_PROMPT_SUFFIX if aspects else ""),
        model=model,
    )
    try:
        _store_cached_outline(settings.outline_cache_path, key, question, outline)
    except OSError as exc:
        outline.warnings.append(f"Outline cache not written: {exc}")
    return outline


build_outline = build_cluster_outline

