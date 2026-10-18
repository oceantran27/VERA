from __future__ import annotations

import asyncio
import re
import xml.etree.ElementTree as ET
from typing import Optional

import httpx

from app.models import Paper, SearchResults


class SearchAgent:
    SEMANTIC_SCHOLAR_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
    ARXIV_URL = "https://export.arxiv.org/api/query"

    USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"

    S2_FIELD_OF_STUDY = "Computer Science"
    ARXIV_CATEGORY = "cs.*"
    MAX_TERMS = 12
    ARXIV_STRICT_TERMS = 5
    ARXIV_REQUEST_GAP_SECONDS = 3.0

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
    ) -> None:
        self.semantic_scholar_api_key = semantic_scholar_api_key
        self.restrict_to_cs = restrict_to_cs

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

    async def run(self, question: str, limit: int = 10) -> SearchResults:
        async with httpx.AsyncClient(
            timeout=30.0,
            follow_redirects=True,
            headers={"User-Agent": self.USER_AGENT},
        ) as client:
            results = await asyncio.gather(
                self._search_semantic_scholar(client, question, limit),
                self._search_arxiv(client, question, limit),
                return_exceptions=True,
            )
        warnings: list[str] = []
        paper_batches: list[list[Paper]] = []
        source_names = ["Semantic Scholar", "arXiv"]

        for source_name, result in zip(source_names, results):
            if isinstance(result, Exception):
                warnings.append(f"{source_name} search failed: {result}")
            else:
                paper_batches.append(result)

        papers = self._dedupe_and_limit([paper for batch in paper_batches for paper in batch], limit)
        if not papers:
            warning_text = "; ".join(warnings) if warnings else "No papers with abstracts were found."
            raise RuntimeError(f"SearchAgent could not retrieve papers. {warning_text}")
        return SearchResults(papers=papers, warnings=warnings)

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
                response = await client.get(
                    self.SEMANTIC_SCHOLAR_URL,
                    params=params,
                    headers=headers,
                )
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
            await asyncio.sleep(self.ARXIV_REQUEST_GAP_SECONDS)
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
    def _dedupe_and_limit(papers: list[Paper], limit: int) -> list[Paper]:
        seen: set[str] = set()
        deduped: list[Paper] = []
        for paper in papers:
            key = (paper.doi or paper.title).strip().lower()
            if key in seen:
                continue
            seen.add(key)
            deduped.append(paper)
            if len(deduped) >= limit:
                break
        return deduped
