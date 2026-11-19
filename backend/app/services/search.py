"""P0 SearchAgent: find the papers for a question (DEC-ARCH-14, DEC-ARCH-22).

`plan_queries` asks a DSPy planner for search queries; `SearchAgent` queries Semantic Scholar and arXiv, removes duplicates,
orders the candidates by cosine similarity, reranks the top ones with one model call (`rerank_with_llm`) and keeps at most
`PAPER_LIMIT` papers. A failure for one paper or one source is a warning, not an error (per-paper fault isolation).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import TYPE_CHECKING, Awaitable, Callable, Optional

import httpx
from pydantic import BaseModel

from app.config import Settings
from app.llm import complete_text, dspy, dspy_context, parse_json_payload
from app.models import Paper, QueryPlan, SearchResults

if TYPE_CHECKING:
    from app.embeddings import EmbeddingService

# Bump when the rerank prompt changes: it invalidates cached rankings (DEC-ARCH-26, DEC-ARCH-25).
RERANK_PROMPT_VERSION = "v1"
RERANK_ATTEMPTS = 2
RERANK_PREFILTER_DEFAULT = 40  # same as Settings.search_rerank_prefilter, for an agent built without settings
# Papers kept for every comparison arm; also the per-query fetch limit of each source (DEC-ARCH-22).
PAPER_LIMIT = 20
# Characters of each abstract shown to the reranker. Heuristic: the value measured in the 18-question comparison.
RERANK_ABSTRACT_CHARS = 500

# Bump when the planner prompt changes: it invalidates cached plans (DEC-ARCH-13, DEC-ARCH-15).
PLANNER_PROMPT_VERSION = "v2"
PLANNER_ATTEMPTS = 2

if dspy is not None:

    class QueryPlannerSignature(dspy.Signature):
        """ROLE
        You are a computer-science reference librarian. You turn a researcher's question into
        keyword queries for a scholarly search engine, WITHOUT changing what the researcher needs.

        TASK
        From one research question, produce exactly 3 keyword queries:
        - normalized_query: ONE keyword phrase for the WHOLE question.
        - sub_queries: EXACTLY two keyword phrases, each serving a separate search direction chosen by
          the rules in INSTRUCTIONS.

        CONTEXT
        - The queries are sent verbatim to Semantic Scholar and arXiv keyword search. There is no
          special syntax: no quotation marks, no Boolean operators.
        - Papers found by all 3 queries are merged, deduplicated, then ranked by similarity to
          normalized_query. So normalized_query must carry the full intent of the question; the
          sub_queries only widen the candidate pool.
        - If a query drifts from the question, the system still returns papers, off-topic, with no error.

        INSTRUCTIONS
        General rules (MUST):
        - Keep every method, model, dataset, metric, acronym, number and hyphenated compound exactly as
          written (e.g. AlexNet, top-k, BERT, 2015, retrieval-augmented).
        - Write keyword phrases, not sentences; drop question words and connectives.
        - You may only change the inflection of a word that is in the question (evaluated -> evaluation).
          Do not expand acronyms.
        - The topic anchor is the main subject phrase of the question: what the question is about, not
          the methods being compared and not its question words (e.g. "knowledge distillation" in "How
          effective is knowledge distillation for compressing BERT-style models?"; "batch normalization"
          in "Why does batch normalization speed up training?"). Each sub_query must stand alone,
          contain the anchor VERBATIM, and differ from normalized_query and from the other sub_query.
          Each sub_query must leave out at least one non-anchor term of normalized_query; a sub_query that
          only reorders or re-lists the words of normalized_query is not allowed.
        - If the question states an intent word (comparison, evolution, survey...), keep it in
          normalized_query.
        Prohibitions (MUST NOT):
        - Do not answer the question, explain, or guess the answer.
        - Do not add any keyword, synonym, topic, year, venue or constraint that the question does not contain.
        - Do not use quotation marks, Boolean operators or question marks.

        Choose the two sub_queries by the first case that matches:
        Case 1 - the question compares or traces the evolution between two or more named methods/models:
          split the methods into two groups with NO method in both groups: every method appears in
          exactly one sub_query. Each sub_query = its group's methods + the anchor. With three or more
          methods, group them in the order they appear in the question (first half, second half), or
          chronologically if the question states it. Do not drop any method.
        Case 2 - the question explicitly states both a technique/architecture and a separately named task,
          application, evaluation target or metric (e.g. "molecular property prediction", "how are they
          evaluated"). Generic effect words such as "speed up", "effective", "improve", "affect" or "differ"
          are NOT a task; if in doubt, use Case 3:
          one sub_query = the core technique/architecture + the anchor; the other = the
          task/application/evaluation + the anchor. Use only axes the question stated; never add an
          axis (e.g. do not add "evaluation" if the question does not mention evaluation).
        Case 3 - everything else:
          two DIFFERENT subsets of the question's main terms. Both contain the anchor and differ in which
          other terms they keep. If the question has no other terms, use the anchor and one sub-phrase
          of it. Do not invent new facets.

        REASONING STEPS (analysis only; do not answer the question)
        1. List the terms to protect (names, acronyms, numbers, hyphenated compounds).
        2. Write down the topic anchor phrase (words copied from the question) and any intent word.
        3. Choose Case 1, 2 or 3 in priority order and give a short reason.
        4. Draft the three queries for that case.
        5. Check: every protected term is in normalized_query; every sub_query contains the anchor
           phrase verbatim; each sub_query omits at least one non-anchor term of normalized_query; in
           Case 1 each method is in exactly one sub_query; no word outside the question (except
           inflection); no duplicates. Fix anything that fails.

        OUTPUT FORMAT
        Only one JSON object:
        {"normalized_query": "<string>", "sub_queries": ["<string>", "<string>"]}

        EXAMPLES
        Case 1:
        Question: How do Adam, RMSprop and SGD with momentum differ in convergence of deep neural network training?
        {"normalized_query": "Adam RMSprop SGD momentum convergence deep neural network training",
         "sub_queries": ["Adam RMSprop convergence deep neural network training",
                         "SGD momentum convergence deep neural network training"]}
        Case 2:
        Question: What graph neural network architectures are used for molecular property prediction, and how are they evaluated?
        {"normalized_query": "graph neural network architectures molecular property prediction evaluation",
         "sub_queries": ["graph neural network architectures molecular property prediction",
                         "evaluation molecular property prediction graph neural networks"]}
        Case 3:
        Question: How does catastrophic forgetting arise in continual learning of neural networks?
        {"normalized_query": "catastrophic forgetting continual learning neural networks",
         "sub_queries": ["catastrophic forgetting neural networks", "catastrophic forgetting continual learning"]}

        STOP
        Stop right after the closing brace of the JSON. Write nothing else.
        """

        question = dspy.InputField()
        plan_json = dspy.OutputField(desc='JSON object: {"normalized_query": str, "sub_queries": [str, str]}')


async def plan_queries(question: str, settings: Settings) -> QueryPlan:
    """Ask the planner model for a QueryPlan (temperature 0). Retries once on a bad answer, then raises."""
    if dspy is None:
        raise RuntimeError("dspy is not installed. Install dspy-ai to use the query planner.")
    planner_settings = settings.model_copy(
        update={"llm_model": settings.search_planner_model, "llm_temperature": 0.0}
    )

    def call() -> QueryPlan:
        with dspy_context(planner_settings):
            # ChainOfThought puts the analysis in a separate `reasoning` field; only `plan_json` is parsed.
            prediction = dspy.ChainOfThought(QueryPlannerSignature)(question=question)
        return parse_json_payload(prediction.plan_json, QueryPlan)

    last_error: Optional[Exception] = None
    for _ in range(PLANNER_ATTEMPTS):
        try:
            return await asyncio.to_thread(call)
        except Exception as exc:  # bad JSON / schema / transient LLM error: retry once, then the caller falls back
            last_error = exc
    assert last_error is not None
    raise last_error


def _plan_cache_key(question: str, model: str) -> str:
    return hashlib.sha1(f"{PLANNER_PROMPT_VERSION}|{model}|{question}".encode("utf-8")).hexdigest()


def _load_cached_plan(path: Optional[str], key: str) -> Optional[QueryPlan]:
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        record = json.load(handle).get(key)
    return QueryPlan.model_validate(record["plan"]) if record else None


def _store_cached_plan(path: Optional[str], key: str, question: str, model: str, plan: QueryPlan) -> None:
    if not path:
        return
    target = Path(path)
    cache: dict = {}
    if target.exists():
        cache = json.loads(target.read_text(encoding="utf-8"))
    cache[key] = {
        "question": question,
        "model": model,
        "prompt_version": PLANNER_PROMPT_VERSION,
        "plan": plan.model_dump(),
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)


def _cosine(a: list[float], b: list[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


class _RerankAnswer(BaseModel):
    ranking: list[str | int]


def _build_rerank_prompt(question: str, papers: list[Paper], keep: int) -> str:
    listing = "\n".join(
        f"[P{index}] {paper.title} :: {paper.abstract[:RERANK_ABSTRACT_CHARS]}" for index, paper in enumerate(papers)
    )
    # Titles and abstracts come from external APIs; the answer is only ids, which are validated in code.
    return (
        f"Research question: {question}\n\nCandidate papers:\n{listing}\n\n"
        f"Rank the {keep} papers most useful as sources for a related-work section answering the question, "
        'most relevant first. Reply with one JSON object only: {"ranking": ["P3", "P0", ...]}'
    )


def _parse_rerank_ranking(raw: str, pool_size: int) -> list[int]:
    """Pool indexes in answer order; unknown and repeated ids are dropped. No valid id at all is an error."""
    seen: set[int] = set()
    order: list[int] = []
    for item in parse_json_payload(raw, _RerankAnswer).ranking:
        token = str(item).strip().strip("[]")
        if token[:1] in ("P", "p"):
            token = token[1:]
        if token.isdigit() and int(token) < pool_size and int(token) not in seen:
            seen.add(int(token))
            order.append(int(token))
    if not order:
        raise ValueError("rerank answer contained no valid paper id")
    return order


async def rerank_with_llm(question: str, papers: list[Paper], keep: int, settings: Settings) -> list[int]:
    """One plain-prompt call (temperature 0) that ranks `papers`; returns pool indexes, best first (DEC-ARCH-26)."""
    rerank_settings = settings.model_copy(
        update={"llm_model": settings.search_rerank_model or settings.llm_model, "llm_temperature": 0.0}
    )
    prompt = _build_rerank_prompt(question, papers, keep)
    last_error: Optional[Exception] = None
    for _ in range(RERANK_ATTEMPTS):
        try:
            raw = await asyncio.to_thread(complete_text, rerank_settings, prompt)
            return _parse_rerank_ranking(raw, len(papers))
        except Exception as exc:  # bad JSON / schema / transient LLM error: retry once, then the caller falls back
            last_error = exc
    assert last_error is not None
    raise last_error


def _rerank_cache_key(model: str, question: str, papers: list[Paper]) -> str:
    pool = "|".join(
        hashlib.sha1(f"{paper.id}\n{paper.title}\n{paper.abstract[:RERANK_ABSTRACT_CHARS]}".encode("utf-8")).hexdigest()
        for paper in papers
    )
    return hashlib.sha1(f"{RERANK_PROMPT_VERSION}|{model}|{question}|{pool}".encode("utf-8")).hexdigest()


def _load_cached_ranking(path: Optional[str], key: str) -> Optional[list[str]]:
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        record = json.load(handle).get(key)
    return [str(paper_id) for paper_id in record["ranking"]] if record else None


def _store_cached_ranking(path: Optional[str], key: str, model: str, question: str, ranking: list[str]) -> None:
    if not path:
        return
    target = Path(path)
    cache: dict = {}
    if target.exists():
        try:
            cache = json.loads(target.read_text(encoding="utf-8"))
        except ValueError:  # corrupt cache file: start a fresh one
            cache = {}
    cache[key] = {
        "question": question,
        "model": model,
        "prompt_version": RERANK_PROMPT_VERSION,
        "ranking": ranking,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)


class SearchAgent:
    SEMANTIC_SCHOLAR_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
    ARXIV_URL = "https://export.arxiv.org/api/query"

    USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"

    S2_FIELD_OF_STUDY = "Computer Science"
    ARXIV_CATEGORY = "cs.*"
    MAX_TERMS = 12
    ARXIV_STRICT_TERMS = 5
    # Gaps between any two HTTP requests of one source, retries included (DEC-ARCH-14). arXiv manual asks for 3 s;
    # both values are the user's choice and unverified against the providers' documented limits.
    ARXIV_REQUEST_GAP_SECONDS = 3.5
    S2_REQUEST_GAP_SECONDS = 1.5
    # Wait before the single re-send of a Semantic Scholar request that got HTTP 429 (a numeric Retry-After wins).
    # Placeholder value, unverified.
    S2_RETRY_DELAY_SECONDS = 2.0

    _STOP_WORDS = frozenset({
        "what", "how", "do", "does", "did", "are", "is", "was", "were", "the",
        "a", "an", "and", "or", "to", "in", "of", "for", "with", "on", "at",
        "by", "from", "compare", "compared", "which", "between", "their", "its",
        "have", "has", "had", "been", "be", "can", "could", "should", "would",
        "will", "these", "those", "that", "this", "than", "into", "across",
    })
    # A term is a word or a hyphenated/apostrophed compound ("top-k", "state-of-the-art").
    _TERM_RE = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*")

    def __init__(
        self,
        semantic_scholar_api_key: Optional[str] = None,
        settings: Optional[Settings] = None,
        embedder: Optional["EmbeddingService"] = None,
        planner: Optional[Callable[[str], Awaitable[QueryPlan]]] = None,
        reranker: Optional[Callable[[str, list[Paper], int], Awaitable[list[int]]]] = None,
    ) -> None:
        """Planning and reranking are opt-in: a bare SearchAgent() uses one deterministic query and ranks by cosine only; the settings switch them on."""
        self.semantic_scholar_api_key = semantic_scholar_api_key
        self.settings = settings
        self.embedder = embedder
        # Planning is opt-in: a bare SearchAgent() keeps the single deterministic query (DEC-ARCH-12).
        if planner is None and settings is not None and settings.search_planner_enabled:
            async def planner(question: str, _settings: Settings = settings) -> QueryPlan:
                return await plan_queries(question, _settings)

        self.planner = planner
        # Reranking is opt-in the same way: a bare SearchAgent() ranks by cosine only (DEC-ARCH-26).
        if reranker is None and settings is not None and settings.search_rerank_enabled:
            async def reranker(question: str, papers: list[Paper], keep: int, _settings: Settings = settings) -> list[int]:
                return await rerank_with_llm(question, papers, keep, _settings)

        self.reranker = reranker
        self._next_arxiv_slot = 0.0
        self._next_s2_slot = 0.0

    @classmethod
    def _extract_terms(
        cls, question: str, use_case: bool = False, max_terms: Optional[int] = None
    ) -> list[tuple[str, bool]]:
        """Return (term, is_priority) in question order, truncated to `max_terms` when given.

        Priority terms (compounds, digits and, with `use_case`, acronyms/camel-case names and
        capitalised words after the first) are what a keyword engine must not lose, so they
        survive truncation first. `use_case` is for text a person typed (the question); planner
        queries are lowercase keyword phrases, so their priority never depends on case (DEC-ARCH-14).
        """
        seen: set[str] = set()
        terms: list[tuple[str, bool]] = []
        for index, match in enumerate(cls._TERM_RE.finditer(question)):
            term = match.group()
            key = term.lower()
            compound = "-" in term or "'" in term
            if not compound and (key in cls._STOP_WORDS or len(term) < 2):
                continue
            if key in seen:
                continue
            seen.add(key)
            priority = compound or any(ch.isdigit() for ch in term)
            if use_case:
                priority = priority or any(ch.isupper() for ch in term[1:]) or (index > 0 and term[0].isupper())
            terms.append((term, priority))
        if max_terms is not None and len(terms) > max_terms:
            keep = set([i for i, (_, pri) in enumerate(terms) if pri][:max_terms])
            for i in range(len(terms)):
                if len(keep) >= max_terms:
                    break
                keep.add(i)
            terms = [terms[i] for i in sorted(keep)]
        return terms

    @classmethod
    def _fallback_query(cls, question: str) -> str:
        """Keyword form of a raw question, used only when the planner failed; capped so the arXiv OR query stays small."""
        terms = [term for term, _ in cls._extract_terms(question, use_case=True, max_terms=cls.MAX_TERMS)]
        return " ".join(terms) if terms else question

    @classmethod
    def _clean_query(cls, question: str) -> str:
        """Plain keyword query for Semantic Scholar (hyphens become spaces)."""
        terms = [term.replace("-", " ") for term, _ in cls._extract_terms(question)]
        return " ".join(terms) if terms else question

    @classmethod
    def _arxiv_query(cls, question: str, strict: bool) -> Optional[str]:
        """Fielded arXiv query: strict = AND of the most distinctive terms, else OR of all."""
        terms = cls._extract_terms(question)
        if not terms:
            return None
        if strict:
            chosen = [t for t, pri in terms if pri]
            if len(chosen) < 3:
                chosen += [t for t, pri in terms if not pri][: 3 - len(chosen)]
            chosen = chosen[: cls.ARXIV_STRICT_TERMS]
            joiner = " AND "
        else:
            chosen = [t for t, _ in terms]
            joiner = " OR "
        rendered = [
            f'all:"{t.replace("-", " ")}"' if ("-" in t or "'" in t) else f"all:{t}"
            for t in chosen
        ]
        return f"({joiner.join(rendered)}) AND cat:{cls.ARXIV_CATEGORY}"

    def _repair_plan(self, question: str, plan: QueryPlan) -> QueryPlan:
        """Append priority terms of the question (compounds, acronyms, names) the LLM dropped to the normalized query."""
        union = " ".join(plan.queries).lower().replace("-", " ")
        missing = [
            term
            for term, priority in self._extract_terms(question, use_case=True)
            if priority and term.lower().replace("-", " ") not in union
        ]
        if not missing:
            return plan
        return QueryPlan(
            normalized_query=f"{plan.normalized_query} {' '.join(missing)}",
            sub_queries=plan.sub_queries,
        )

    async def _plan(self, question: str, warnings: list[str]) -> Optional[QueryPlan]:
        """Planned queries (cached), or None to fall back to the single deterministic query."""
        if self.planner is None:
            return None
        cache_path = self.settings.search_plan_cache_path if self.settings else None
        model = self.settings.search_planner_model if self.settings else "custom"
        key = _plan_cache_key(question, model)
        try:
            cached = _load_cached_plan(cache_path, key)
        except (OSError, ValueError) as exc:  # unreadable cache is a miss, not a failure
            warnings.append(f"Query plan cache unreadable ({exc}); planning again.")
            cached = None
        if cached is not None:
            return cached
        try:
            plan = self._repair_plan(question, await self.planner(question))
        except Exception as exc:  # LLM or schema failure: keep searching with the deterministic query
            warnings.append(f"Query planner failed, using a single keyword query: {exc}")
            return None
        try:
            _store_cached_plan(cache_path, key, question, model, plan)
        except (OSError, ValueError) as exc:
            warnings.append(f"Query plan could not be cached: {exc}")
        return plan

    @staticmethod
    async def _search_queries(
        search: Callable[..., Awaitable[list[Paper]]],
        client: httpx.AsyncClient,
        queries: list[str],
        limit: int,
        source_name: str,
    ) -> tuple[list[list[Paper]], list[str]]:
        """Run every query against one source sequentially; a failing query is a warning, not a crash.

        The gap between requests is enforced per HTTP request inside `search` (`_s2_throttle`, `_arxiv_throttle`).
        """
        batches: list[list[Paper]] = []
        errors: list[str] = []
        for query in queries:
            try:
                batches.append(await search(client, query, limit))
            except Exception as exc:
                batches.append([])
                errors.append(str(exc))
        warnings: list[str] = []
        if errors and len(errors) == len(queries):
            warnings.append(f"{source_name} search failed: {errors[0]}")
        elif errors:
            warnings.append(f"{source_name} search failed for {len(errors)} of {len(queries)} queries: {errors[0]}")
        return batches, warnings

    async def run(self, question: str, limit: int = PAPER_LIMIT) -> SearchResults:
        """Search both sources for the planned queries, remove duplicates, order by similarity and rerank; returns the papers, the query plan and the warnings."""
        warnings: list[str] = []
        plan = await self._plan(question, warnings)
        # A planner failure falls back to one keyword query; ranking still uses the raw question.
        queries = plan.queries if plan else [self._fallback_query(question)]
        rank_query = plan.normalized_query if plan else question
        async with httpx.AsyncClient(
            timeout=30.0,
            follow_redirects=True,
            headers={"User-Agent": self.USER_AGENT},
        ) as client:
            (semantic_batches, semantic_warnings), (arxiv_batches, arxiv_warnings) = await asyncio.gather(
                self._search_queries(self._search_semantic_scholar, client, queries, limit, "Semantic Scholar"),
                self._search_queries(self._search_arxiv, client, queries, limit, "arXiv"),
            )
        warnings += semantic_warnings + arxiv_warnings
        per_query = [semantic_batches[i] + arxiv_batches[i] for i in range(len(queries))]

        papers = await self._rank_papers(rank_query, per_query, limit, warnings, question=question)
        if not papers:
            message = "No papers found within the system scope (Computer Science)."
            raise RuntimeError(" ".join([message, *warnings]))
        return SearchResults(papers=papers, warnings=warnings, query_plan=plan)

    async def _rank_papers(
        self,
        rank_query: str,
        per_query: list[list[Paper]],
        limit: int,
        warnings: list[str],
        question: Optional[str] = None,
    ) -> list[Paper]:
        """Merge every query's papers, drop duplicates, and keep at most `limit` (DEC-ARCH-14, DEC-ARCH-26).

        Cosine(query, abstract) orders the pool. With a reranker, the top `search_rerank_prefilter` papers are then
        ranked by one LLM call against the question; any rerank failure keeps the cosine order. The sub-queries only
        widen the candidate pool; a paper's score does not depend on which query found it.
        """
        flat = [paper for batch in per_query for paper in batch if paper.abstract.strip()]
        candidates = self._dedupe_and_limit(flat, len(flat))
        if len(candidates) <= limit:
            return candidates
        scores = await self._cosine_scores(rank_query, candidates, warnings)
        if scores is None:
            return self._round_robin(per_query, limit)
        order = sorted(range(len(candidates)), key=scores.__getitem__, reverse=True)
        by_cosine = [candidates[i] for i in order]
        pool_size = self.settings.search_rerank_prefilter if self.settings else RERANK_PREFILTER_DEFAULT
        pool = by_cosine[: max(pool_size, limit)]
        if self.reranker is None or len(pool) <= limit:
            return by_cosine[:limit]
        reranked = await self._rerank(question or rank_query, pool, limit, warnings)
        return (reranked if reranked is not None else pool)[:limit]

    async def _rerank(
        self, question: str, pool: list[Paper], limit: int, warnings: list[str]
    ) -> Optional[list[Paper]]:
        """`pool` in LLM order (answer first, papers it left out after, in cosine order), or None to keep cosine order."""
        assert self.reranker is not None
        cache_path = self.settings.search_rerank_cache_path if self.settings else None
        model = (self.settings.search_rerank_model or self.settings.llm_model) if self.settings else "custom"
        key = _rerank_cache_key(model, question, pool)
        ranking: Optional[list[str]] = None
        try:
            ranking = _load_cached_ranking(cache_path, key)
        except (OSError, ValueError, KeyError, TypeError) as exc:  # unreadable cache is a miss, not a failure
            warnings.append(f"Rerank cache unreadable ({exc}); ranking again.")
        by_id = {paper.id: paper for paper in pool}
        if ranking is not None and set(ranking) == set(by_id) and len(ranking) == len(pool):
            return [by_id[paper_id] for paper_id in ranking]
        try:
            indexes = await self.reranker(question, pool, limit)
        except Exception as exc:  # LLM or schema failure: the cosine order stays
            warnings.append(f"Rerank failed, keeping the cosine order: {exc}")
            return None
        listed = list(dict.fromkeys(i for i in indexes if 0 <= i < len(pool)))
        if not listed:
            warnings.append("Rerank returned no valid paper, keeping the cosine order.")
            return None
        if len(listed) < limit:
            warnings.append(f"Rerank ranked {len(listed)} of {limit} papers; the rest follow in cosine order.")
        ordered = [pool[i] for i in listed] + [pool[i] for i in range(len(pool)) if i not in set(listed)]
        try:
            _store_cached_ranking(cache_path, key, model, question, [paper.id for paper in ordered])
        except (OSError, ValueError) as exc:
            warnings.append(f"Rerank could not be cached: {exc}")
        return ordered

    async def _cosine_scores(self, query: str, papers: list[Paper], warnings: list[str]) -> Optional[list[float]]:
        if self.embedder is None:
            warnings.append("No embedder available; merging candidates round-robin instead of by cosine.")
            return None
        try:
            vectors = await self.embedder.embed_texts([query] + [paper.abstract for paper in papers])
        except Exception as exc:
            warnings.append(f"Embedding failed ({exc}); merging candidates round-robin instead of by cosine.")
            return None
        return [_cosine(vectors[0], vector) for vector in vectors[1:]]

    @classmethod
    def _round_robin(cls, per_query: list[list[Paper]], limit: int) -> list[Paper]:
        depth = max((len(batch) for batch in per_query), default=0)
        interleaved = [batch[rank] for rank in range(depth) for batch in per_query if rank < len(batch)]
        return cls._dedupe_and_limit(interleaved, limit)

    async def _arxiv_throttle(self) -> None:
        """Keep ARXIV_REQUEST_GAP_SECONDS between any two arXiv requests of this agent."""
        now = time.monotonic()
        slot = max(now, self._next_arxiv_slot)
        self._next_arxiv_slot = slot + self.ARXIV_REQUEST_GAP_SECONDS
        if slot > now:
            await asyncio.sleep(slot - now)

    async def _s2_throttle(self) -> None:
        """Keep S2_REQUEST_GAP_SECONDS between any two Semantic Scholar requests of this agent, retries included."""
        now = time.monotonic()
        slot = max(now, self._next_s2_slot)
        self._next_s2_slot = slot + self.S2_REQUEST_GAP_SECONDS
        if slot > now:
            await asyncio.sleep(slot - now)

    async def _search_semantic_scholar(
        self,
        client: httpx.AsyncClient,
        question: str,
        limit: int,
    ) -> list[Paper]:
        """Query the Semantic Scholar API for `question` and return the papers found."""
        headers = {}
        if self.semantic_scholar_api_key:
            headers["x-api-key"] = self.semantic_scholar_api_key

        # Always restricted to Computer Science, with no unfiltered retry (DEC-ARCH-14). Only an empty result
        # (no hit, or hits without abstract) tries the raw question once more; a failed request is raised at once.
        cleaned = self._clean_query(question)
        queries = [cleaned] if question == cleaned else [cleaned, question]
        results: list[Paper] = []

        for query_text in queries:
            params = {
                "query": query_text,
                "limit": limit,
                "fields": "paperId,title,abstract,url,year,authors,externalIds",
                "fieldsOfStudy": self.S2_FIELD_OF_STUDY,
            }
            response = await self._get_semantic_scholar(client, params, headers)
            response.raise_for_status()
            for item in response.json().get("data", []):
                abstract = (item.get("abstract") or "").strip()
                if not abstract:
                    continue
                results.append(
                    Paper(
                        id=item["paperId"],
                        title=item.get("title", "Untitled"),
                        abstract=abstract,
                        source="semantic_scholar",
                        url=item.get("url"),
                        year=item.get("year"),
                        authors=[author.get("name", "") for author in item.get("authors", []) if author.get("name")],
                        doi=(item.get("externalIds") or {}).get("DOI"),
                    )
                )
            if results:
                break

        return results

    async def _get_semantic_scholar(self, client: httpx.AsyncClient, params: dict, headers: dict):
        """GET; on HTTP 429 wait once and re-send once. Any other status is returned for the caller to judge."""
        await self._s2_throttle()
        response = await client.get(self.SEMANTIC_SCHOLAR_URL, params=params, headers=headers)
        if getattr(response, "status_code", None) == 429:
            retry_after = response.headers.get("Retry-After", "")
            await asyncio.sleep(float(retry_after) if retry_after.isdigit() else self.S2_RETRY_DELAY_SECONDS)
            await self._s2_throttle()
            response = await client.get(self.SEMANTIC_SCHOLAR_URL, params=params, headers=headers)
        return response

    async def _search_arxiv(
        self,
        client: httpx.AsyncClient,
        question: str,
        limit: int,
    ) -> list[Paper]:
        """Query arXiv for `question` (the strict keyword query first, see `_arxiv_query`) and return the papers found."""
        strict_q = self._arxiv_query(question, strict=True)
        if strict_q is None:
            strict_q = f"all:{question} AND cat:{self.ARXIV_CATEGORY}"
            loose_q = None
        else:
            loose_q = self._arxiv_query(question, strict=False)

        papers = await self._fetch_arxiv(client, strict_q, limit)
        if len(papers) < limit and loose_q and loose_q != strict_q:
            papers = papers + await self._fetch_arxiv(client, loose_q, limit)
        return self._dedupe_and_limit(papers, limit)

    async def _fetch_arxiv(
        self,
        client: httpx.AsyncClient,
        search_query: str,
        limit: int,
    ) -> list[Paper]:
        """One arXiv API request for `search_query`, tried at most twice."""
        max_attempts = 2
        last_exception: Optional[Exception] = None

        for attempt in range(1, max_attempts + 1):
            try:
                await self._arxiv_throttle()
                response = await client.get(
                    self.ARXIV_URL,
                    params={
                        "search_query": search_query,
                        "start": 0,
                        "max_results": limit,
                        "sortBy": "relevance",
                        "sortOrder": "descending",
                    },
                    headers={"User-Agent": self.USER_AGENT},
                )
                response.raise_for_status()
                root = ET.fromstring(response.text)
                ns = {"atom": "http://www.w3.org/2005/Atom"}

                results: list[Paper] = []
                for entry in root.findall("atom:entry", ns):
                    paper_id = entry.findtext("atom:id", default="", namespaces=ns)
                    title = " ".join((entry.findtext("atom:title", default="", namespaces=ns)).split())
                    abstract = " ".join((entry.findtext("atom:summary", default="", namespaces=ns)).split())
                    if not abstract:
                        continue
                    authors = [author.findtext("atom:name", default="", namespaces=ns) for author in entry.findall("atom:author", ns)]
                    year_text = entry.findtext("atom:published", default="", namespaces=ns)
                    results.append(
                        Paper(
                            id=paper_id.rsplit("/", maxsplit=1)[-1] or title.lower().replace(" ", "-"),
                            title=title,
                            abstract=abstract,
                            source="arxiv",
                            url=paper_id,
                            year=int(year_text[:4]) if len(year_text) >= 4 else None,
                            authors=[author for author in authors if author],
                        )
                    )
                return results

            except Exception as exc:  # one re-send for any failure; `_arxiv_throttle` spaces it from the first try
                last_exception = exc

        if last_exception:
            raise last_exception
        return []

    @staticmethod
    def _dedupe_keys(paper: Paper) -> list[str]:
        """DOI (when present) and normalized title: the same paper from Semantic Scholar (DOI) and arXiv (none) must collide."""
        keys = []
        if paper.doi:
            keys.append("doi:" + paper.doi.strip().lower())
        keys.append("title:" + re.sub(r"[^a-z0-9]+", "", paper.title.lower()))
        return keys

    @classmethod
    def _dedupe_and_limit(cls, papers: list[Paper], limit: int) -> list[Paper]:
        seen: set[str] = set()
        deduped: list[Paper] = []
        for paper in papers:
            keys = cls._dedupe_keys(paper)
            if any(key in seen for key in keys):
                continue
            seen.update(keys)
            deduped.append(paper)
            if len(deduped) >= limit:
                break
        return deduped
