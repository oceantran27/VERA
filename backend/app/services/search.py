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

from app.config import Settings
from app.llm import dspy, dspy_context, parse_json_payload
from app.models import Paper, QueryPlan, SearchResults

if TYPE_CHECKING:
    from app.embeddings import EmbeddingService

# Bump when the planner prompt changes: it invalidates cached plans (DEC-ARCH-13).
PLANNER_PROMPT_VERSION = "v1"
PLANNER_ATTEMPTS = 2

if dspy is not None:

    class QueryPlannerSignature(dspy.Signature):
        """You prepare search queries for a scholarly search engine (Semantic Scholar, arXiv) from a computer-science research question.
        Return JSON only: {"normalized_query": str, "sub_queries": [str, str]}.
        1. normalized_query: ONE concise keyword-style phrase for the WHOLE question. Drop filler words and question syntax.
           Keep every named method, model, dataset, metric and acronym exactly as written (e.g. AlexNet, top-k, BERT).
           Add no term the question does not imply.
        2. sub_queries: EXACTLY two keyword-style phrases, each covering a DIFFERENT facet that the question itself states
           (e.g. one named method or one sub-question each). Each must stand alone, stay on the question's topic,
           reuse the question's named entities, and differ from normalized_query. Introduce no new topics.
        3. No quotation marks, boolean operators or question marks.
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
            prediction = dspy.Predict(QueryPlannerSignature)(question=question)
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


class SearchAgent:
    SEMANTIC_SCHOLAR_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
    ARXIV_URL = "https://export.arxiv.org/api/query"

    USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"

    S2_FIELD_OF_STUDY = "Computer Science"
    ARXIV_CATEGORY = "cs.*"
    MAX_TERMS = 12
    ARXIV_STRICT_TERMS = 5
    ARXIV_REQUEST_GAP_SECONDS = 3.0  # arXiv API manual: "incorporate a 3 second delay" between repeated calls
    # Conservative placeholder between sequential Semantic Scholar queries; the real limit with a key is
    # unverified (unauthenticated calls returned HTTP 429 in testing). Tune after a live run.
    S2_REQUEST_GAP_SECONDS = 1.0
    # Waits before re-sending a Semantic Scholar request that got HTTP 429 (a numeric Retry-After header wins).
    # Placeholder values, unverified against Semantic Scholar's documented limits.
    S2_RETRY_DELAYS = (2.0, 5.0)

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
        restrict_to_cs: bool = True,
        settings: Optional[Settings] = None,
        embedder: Optional["EmbeddingService"] = None,
        planner: Optional[Callable[[str], Awaitable[QueryPlan]]] = None,
    ) -> None:
        self.semantic_scholar_api_key = semantic_scholar_api_key
        self.restrict_to_cs = restrict_to_cs
        self.settings = settings
        self.embedder = embedder
        # Planning is opt-in: a bare SearchAgent() keeps the single deterministic query (DEC-ARCH-12).
        if planner is None and settings is not None and settings.search_planner_enabled:
            async def planner(question: str, _settings: Settings = settings) -> QueryPlan:
                return await plan_queries(question, _settings)

        self.planner = planner
        self._next_arxiv_slot = 0.0

    @classmethod
    def _extract_terms(cls, question: str) -> list[tuple[str, bool]]:
        """Return (term, is_priority) in question order, at most MAX_TERMS.

        Priority terms (compounds, acronyms/camel-case names, digits, capitalised
        words after the first) are what a keyword engine must not lose, so they
        survive truncation first.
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
            priority = (
                compound
                or any(ch.isupper() for ch in term[1:])
                or any(ch.isdigit() for ch in term)
                or (index > 0 and term[0].isupper())
            )
            terms.append((term, priority))
        if len(terms) > cls.MAX_TERMS:
            keep = set([i for i, (_, pri) in enumerate(terms) if pri][: cls.MAX_TERMS])
            for i in range(len(terms)):
                if len(keep) >= cls.MAX_TERMS:
                    break
                keep.add(i)
            terms = [terms[i] for i in sorted(keep)]
        return terms

    @classmethod
    def _clean_query(cls, question: str) -> str:
        """Plain keyword query for Semantic Scholar (hyphens become spaces)."""
        terms = [term.replace("-", " ") for term, _ in cls._extract_terms(question)]
        return " ".join(terms) if terms else question

    @classmethod
    def _arxiv_query(cls, question: str, strict: bool, restrict_to_cs: bool = True) -> Optional[str]:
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
        body = f"({joiner.join(rendered)})"
        return f"{body} AND cat:{cls.ARXIV_CATEGORY}" if restrict_to_cs else body

    def _repair_plan(self, question: str, plan: QueryPlan) -> QueryPlan:
        """Append priority terms of the question (compounds, acronyms, names) the LLM dropped to the normalized query."""
        union = " ".join(plan.queries).lower().replace("-", " ")
        missing = [
            term
            for term, priority in self._extract_terms(question)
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
        gap_seconds: float,
    ) -> tuple[list[list[Paper]], list[str]]:
        """Run every query against one source sequentially; a failing query is a warning, not a crash."""
        batches: list[list[Paper]] = []
        errors: list[str] = []
        for index, query in enumerate(queries):
            if index and gap_seconds:
                await asyncio.sleep(gap_seconds)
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

    async def run(self, question: str, limit: int = 10) -> SearchResults:
        warnings: list[str] = []
        plan = await self._plan(question, warnings)
        queries = plan.queries if plan else [question]
        async with httpx.AsyncClient(
            timeout=30.0,
            follow_redirects=True,
            headers={"User-Agent": self.USER_AGENT},
        ) as client:
            (semantic_batches, semantic_warnings), (arxiv_batches, arxiv_warnings) = await asyncio.gather(
                self._search_queries(
                    self._search_semantic_scholar, client, queries, limit, "Semantic Scholar", self.S2_REQUEST_GAP_SECONDS
                ),
                self._search_queries(self._search_arxiv, client, queries, limit, "arXiv", 0.0),
            )
        warnings += semantic_warnings + arxiv_warnings
        per_query = [semantic_batches[i] + arxiv_batches[i] for i in range(len(queries))]

        if plan is None:
            papers = self._dedupe_and_limit([paper for batch in per_query for paper in batch], limit)
        else:
            papers = await self._select_papers(plan, per_query, limit, warnings)
        if not papers:
            warning_text = "; ".join(warnings) if warnings else "No papers with abstracts were found."
            raise RuntimeError(f"SearchAgent could not retrieve papers. {warning_text}")
        return SearchResults(papers=papers, warnings=warnings, query_plan=plan)

    async def _select_papers(
        self,
        plan: QueryPlan,
        per_query: list[list[Paper]],
        limit: int,
        warnings: list[str],
    ) -> list[Paper]:
        """Pick `limit` papers: cosine to the normalized query, with one guaranteed slot per sub-query."""
        candidates: dict[str, Paper] = {}
        found_by: dict[str, set[int]] = {}
        canonical: dict[str, str] = {}  # any dedupe key of a paper -> the key of the candidate kept
        for index, batch in enumerate(per_query):
            for paper in batch:
                keys = self._dedupe_keys(paper)
                kept = next((canonical[key] for key in keys if key in canonical), keys[0])
                candidates.setdefault(kept, paper)
                for key in keys:
                    canonical.setdefault(key, kept)
                found_by.setdefault(kept, set()).add(index)
        if len(candidates) <= limit:
            return list(candidates.values())

        keys = list(candidates)
        scores = await self._cosine_scores(plan.normalized_query, [candidates[key] for key in keys], warnings)
        if scores is None:
            return self._round_robin(per_query, limit)
        score = dict(zip(keys, scores))

        chosen: list[str] = []
        for sub_index in (1, 2):  # query 0 is the normalized query; 1 and 2 are the sub-queries
            if len(chosen) >= limit:
                break
            pool = [key for key in keys if sub_index in found_by[key] and key not in chosen]
            if pool:
                chosen.append(max(pool, key=score.__getitem__))
        remaining = sorted((key for key in keys if key not in chosen), key=score.__getitem__, reverse=True)
        chosen += remaining[: limit - len(chosen)]
        chosen.sort(key=score.__getitem__, reverse=True)
        return [candidates[key] for key in chosen]

    async def _cosine_scores(self, query: str, papers: list[Paper], warnings: list[str]) -> Optional[list[float]]:
        if self.embedder is None:
            warnings.append("No embedder available; merging candidates round-robin instead of by cosine.")
            return None
        try:
            vectors = await self.embedder.embed_texts([query] + [f"{p.title}. {p.abstract}" for p in papers])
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

    async def _search_semantic_scholar(
        self,
        client: httpx.AsyncClient,
        question: str,
        limit: int,
    ) -> list[Paper]:
        headers = {}
        if self.semantic_scholar_api_key:
            headers["x-api-key"] = self.semantic_scholar_api_key

        cleaned = self._clean_query(question)
        field = self.S2_FIELD_OF_STUDY if self.restrict_to_cs else None
        attempts: list[tuple[str, Optional[str]]] = [(cleaned, field)]
        if question != cleaned:
            attempts.append((question, field))
        if field:
            attempts.append((cleaned, None))
        results: list[Paper] = []

        for query_text, fos in attempts:
            try:
                params = {
                    "query": query_text,
                    "limit": limit,
                    "fields": "paperId,title,abstract,url,year,authors,externalIds",
                }
                if fos:
                    params["fieldsOfStudy"] = fos
                response = await self._get_semantic_scholar(client, params, headers)
                response.raise_for_status()
                payload = response.json()
                data = payload.get("data", [])

                for item in data:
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
            except Exception as exc:
                if (query_text, fos) == attempts[-1]:
                    raise exc

        return results

    async def _get_semantic_scholar(self, client: httpx.AsyncClient, params: dict, headers: dict):
        """GET with a short back-off on HTTP 429; any other status is returned for the caller to judge."""
        response = await client.get(self.SEMANTIC_SCHOLAR_URL, params=params, headers=headers)
        for delay in self.S2_RETRY_DELAYS:
            if getattr(response, "status_code", None) != 429:
                break
            retry_after = response.headers.get("Retry-After", "")
            await asyncio.sleep(float(retry_after) if retry_after.isdigit() else delay)
            response = await client.get(self.SEMANTIC_SCHOLAR_URL, params=params, headers=headers)
        return response

    async def _search_arxiv(
        self,
        client: httpx.AsyncClient,
        question: str,
        limit: int,
    ) -> list[Paper]:
        strict_q = self._arxiv_query(question, strict=True, restrict_to_cs=self.restrict_to_cs)
        if strict_q is None:
            strict_q = f"all:{question}"
            loose_q = None
        else:
            loose_q = self._arxiv_query(question, strict=False, restrict_to_cs=self.restrict_to_cs)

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

            except Exception as exc:
                last_exception = exc
                if attempt < max_attempts:
                    await asyncio.sleep(2.0)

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
