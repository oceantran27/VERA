"""
Step 2: Evidence Retriever.
Retrieves top-k (default 3) sentence-level passages from raw paper abstracts and matching structured comparison table entries.
"""
import re
import math
from typing import List, Dict, Any, Tuple, Optional

from app.modules.verification.schemas import (
    AtomicClaim,
    EvidencePassage,
    StructuredEvidenceRef,
    ProcessContext
)
from app.infrastructure.vector_store.embedding_client import EmbeddingClient


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Computes cosine similarity between two vector embeddings."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class EvidenceRetriever:
    """
    Retrieves abstract sentence passages and structured comparison table refs for an atomic claim.
    """

    def __init__(self, embedding_client: Optional[EmbeddingClient] = None):
        self.embedding_client = embedding_client

    def split_abstract_sentences(self, abstract: str) -> List[str]:
        """
        Splits abstract prose into 0-indexed sentences.
        """
        if not abstract:
            return []
        # Split on sentence terminals .!? followed by space or end
        raw_sentences = re.split(r'(?<=[.!?])\s+', abstract.strip())
        return [s.strip() for s in raw_sentences if s.strip()]

    def _fallback_text_similarity(self, claim_text: str, sentence_text: str) -> float:
        """
        Lexical overlap fallback when vector embeddings are unavailable or 0-vector.
        """
        claim_words = set(re.findall(r'\w+', claim_text.lower()))
        sent_words = set(re.findall(r'\w+', sentence_text.lower()))
        if not claim_words or not sent_words:
            return 0.0
        intersection = claim_words.intersection(sent_words)
        return len(intersection) / math.sqrt(len(claim_words) * len(sent_words))

    def retrieve_evidence(
        self,
        claim: AtomicClaim,
        process_context: ProcessContext,
        section_relink_map: Optional[Any] = None,
        comparison_table: Optional[Any] = None,
        top_k: int = 3
    ) -> Tuple[List[EvidencePassage], Optional[StructuredEvidenceRef]]:
        """
        Retrieves top-k (default=3) highest scoring sentences per paper abstract and optional comparison table ref.

        Args:
            claim: AtomicClaim to retrieve evidence for.
            process_context: ProcessContext holding (process_id, paper_id) mappings and PaperModels.
            section_relink_map: Optional Layer 2 Phase D SectionRelinkMap.
            comparison_table: Optional Layer 2 Phase C ComparisonTable.
            top_k: Max sentences per paper abstract (default=3).

        Returns:
            Tuple of (passages, structured_evidence_ref)
        """
        passages: List[EvidencePassage] = []
        structured_ref: Optional[StructuredEvidenceRef] = None

        # 1. Retrieve abstract sentences per cited paper_id
        for p_id in claim.p_ids:
            paper = process_context.get_paper_by_ref(p_id)
            if not paper:
                continue

            abstract_text = getattr(paper, "abstract", None)
            if isinstance(paper, dict):
                abstract_text = paper.get("abstract")

            if not abstract_text:
                continue

            doi = process_context.get_doi_for_ref(p_id) or ""
            sentences = self.split_abstract_sentences(abstract_text)
            if not sentences:
                continue

            # Compute similarities for all sentences
            sentence_scores: List[Tuple[int, str, float]] = []

            if self.embedding_client:
                try:
                    claim_emb = self.embedding_client.get_embedding(claim.text, is_query=True)
                    sent_embs = self.embedding_client.get_embeddings(sentences)

                    for idx, (sent, emb) in enumerate(zip(sentences, sent_embs)):
                        score = cosine_similarity(claim_emb, emb)
                        if score == 0.0:
                            score = self._fallback_text_similarity(claim.text, sent)
                        sentence_scores.append((idx, sent, score))
                except Exception:
                    for idx, sent in enumerate(sentences):
                        score = self._fallback_text_similarity(claim.text, sent)
                        sentence_scores.append((idx, sent, score))
            else:
                for idx, sent in enumerate(sentences):
                    score = self._fallback_text_similarity(claim.text, sent)
                    sentence_scores.append((idx, sent, score))

            # Rank by score descending and take top_k
            sentence_scores.sort(key=lambda x: x[2], reverse=True)
            top_sentences = sentence_scores[:top_k]

            for s_idx, s_text, score in top_sentences:
                passages.append(
                    EvidencePassage(
                        sentence_id=s_idx,
                        text=s_text,
                        paper_doi=doi,
                        paper_id=p_id,
                        similarity_score=round(score, 4)
                    )
                )

        # 2. Schema-agnostic structured evidence retrieval from comparison table
        if comparison_table:
            structured_ref = self._lookup_comparison_table(claim, comparison_table, process_context)

        return passages, structured_ref

    def _lookup_comparison_table(
        self,
        claim: AtomicClaim,
        comparison_table: Any,
        process_context: ProcessContext
    ) -> Optional[StructuredEvidenceRef]:
        """
        Generic search over Layer 2 Phase C ComparisonTable for matching metric/dataset values.
        """
        claim_words = set(re.findall(r'\w+', claim.text.lower()))

        clusters = getattr(comparison_table, "clusters", []) or (
            comparison_table.get("clusters", []) if isinstance(comparison_table, dict) else []
        )

        for cluster in clusters:
            sub_groups = getattr(cluster, "sub_groups", []) or (
                cluster.get("sub_groups", []) if isinstance(cluster, dict) else []
            )

            for sg in sub_groups:
                metric_name = getattr(sg, "metric_name", "") or (sg.get("metric_name") if isinstance(sg, dict) else "")
                dataset = getattr(sg, "dataset", "") or (sg.get("dataset") if isinstance(sg, dict) else "")
                comparable = getattr(sg, "comparable", False) or (sg.get("comparable") if isinstance(sg, dict) else False)
                entries = getattr(sg, "entries", []) or (sg.get("entries") if isinstance(sg, dict) else [])

                # Match if metric name or dataset terms intersect claim words
                metric_words = set(re.findall(r'\w+', (metric_name or "").lower()))
                if metric_words and metric_words.intersection(claim_words):
                    for entry in entries:
                        doi = getattr(entry, "source_paper_doi", "") or (entry.get("source_paper_doi") if isinstance(entry, dict) else "")
                        p_id = getattr(entry, "public_paper_ref", "P1") or (entry.get("public_paper_ref") if isinstance(entry, dict) else "P1")
                        val = getattr(entry, "value", "") or (entry.get("value") if isinstance(entry, dict) else "")

                        if p_id in claim.p_ids or not claim.p_ids:
                            return StructuredEvidenceRef(
                                metric_name=metric_name,
                                dataset=dataset,
                                comparable=comparable,
                                value=val,
                                source_paper_doi=doi,
                                source_paper_id=p_id
                            )

        return None

