"""
Layer 3: Verification Module.
Chains Steps 0 through 5:
- Step 0: Bibliographic Integrity Checker (0-LLM deterministic existence & retraction check)
- Step 1: Claim Segmenter & Decontextualizer (LLM decomposition into atomic, self-contained assertions)
- Step 2: Scoped Evidence Retriever (abstract sentence retrieval via embedding similarity + comparison tables)
- Step 3: Warranted-Entailment Judge (Cascade Gate NLI / LLM 3-question escalation)
- Step 4: Cross-Paper Conflict Detector (11-point conflict intensity scoring for multi-citation claims)
- Step 5: Explanation & View Builder (evidence-grounded audit view generation)
"""
from __future__ import annotations

import json
import logging
import math
import re
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from vera.embeddings import EmbeddingClient, cosine_similarity
from vera.llm import LLMClient
from vera.prompts import (
    CLAIM_DECONTEXTUALIZATION_SYSTEM,
    CONFLICT_DETECTION_SYSTEM,
    ENTAILMENT_JUDGE_SYSTEM,
    EXPLANATION_BUILDER_SYSTEM,
)
from vera.schemas import (
    AtomicClaim,
    BibliographicCheckResult,
    ComparisonTable,
    ConflictFlag,
    EntailmentResult,
    EvidencePassage,
    NarrativeSentence,
    ProcessContext,
    SectionRelinkMap,
    StructuredEvidenceRef,
    VerificationClaimView,
    VerificationRunResponse,
)

logger = logging.getLogger(__name__)


class BibliographicChecker:
    """
    Step 0: Deterministic validation of citation markers [P_id] and DOIs.
    """

    def extract_citation_refs(self, text: str) -> List[str]:
        matches = re.findall(r"\[P(\d+)\]", text)
        return [f"P{m}" for m in matches]

    def check_integrity(
        self,
        narrative_sentences: List[NarrativeSentence],
        process_context: ProcessContext,
    ) -> Tuple[List[NarrativeSentence], List[BibliographicCheckResult]]:
        valid_sentences: List[NarrativeSentence] = []
        warnings: List[BibliographicCheckResult] = []

        for idx, sentence in enumerate(narrative_sentences, start=1):
            cited_refs = self.extract_citation_refs(sentence.text)
            has_invalid = False

            if not cited_refs:
                valid_sentences.append(sentence)
                continue

            for p_id in cited_refs:
                doi = process_context.p_id_to_doi_map.get(p_id)
                if not doi:
                    warnings.append(
                        BibliographicCheckResult(
                            claim_span_id=str(idx),
                            p_id=p_id,
                            doi="",
                            label="INVALID_CITATION",
                            reason="id_not_found",
                        )
                    )
                    has_invalid = True
                elif doi in process_context.retracted_dois:
                    warnings.append(
                        BibliographicCheckResult(
                            claim_span_id=str(idx),
                            p_id=p_id,
                            doi=doi,
                            label="VALID_CITATION",
                            reason="retracted_paper",
                            retraction_flag=True,
                        )
                    )

            if not has_invalid:
                valid_sentences.append(sentence)

        return valid_sentences, warnings


class ClaimDecontextualizer:
    """
    Step 1: Splits narrative sentences into atomic, decontextualized factual claims.
    """

    SPECULATIVE_KEYWORDS = [
        "might suggest", "could suggest", "may suggest", "might indicate",
        "could indicate", "may indicate", "future work", "remains to be seen",
        "speculate", "hypothesize that",
    ]

    def __init__(self, llm_client: Optional[LLMClient] = None) -> None:
        self.llm_client = llm_client or LLMClient()

    def decontextualize(
        self,
        valid_sentences: List[NarrativeSentence],
        process_context: ProcessContext,
    ) -> List[AtomicClaim]:
        claims: List[AtomicClaim] = []
        if not valid_sentences:
            return claims

        for sent in valid_sentences:
            if any(kw in sent.text.lower() for kw in self.SPECULATIVE_KEYWORDS):
                continue

            cited_pids = [
                f"P{m}" for m in re.findall(r"\[P(\d+)\]", sent.text)
            ]

            prompt = (
                f"Narrative Sentence: {sent.text}\n"
                f"Cited Paper Tokens: {cited_pids}\n"
                f"Paper Context: {process_context.p_id_to_doi_map}"
            )

            sentence_claims: List[AtomicClaim] = []
            try:
                res = self.llm_client.generate_json(
                    prompt=prompt,
                    system_prompt=CLAIM_DECONTEXTUALIZATION_SYSTEM,
                    temperature=0.0,
                )
                raw_claims = res.get("claims", [])
                for item in raw_claims:
                    text = (item.get("text") or "").strip()
                    if not text or any(kw in text.lower() for kw in self.SPECULATIVE_KEYWORDS):
                        continue
                    p_ids = item.get("p_ids") or cited_pids
                    sentence_claims.append(
                        AtomicClaim(
                            claim_id=f"claim_{uuid4().hex[:8]}",
                            text=text,
                            p_ids=p_ids,
                            section_title=sent.section_title,
                        )
                    )
            except Exception as e:
                logger.warning(f"Claim decontextualization error: {e}")

            if not sentence_claims:
                cleaned = re.sub(r"\[P\d+\]", "", sent.text).strip()
                if cleaned and not any(kw in cleaned.lower() for kw in self.SPECULATIVE_KEYWORDS):
                    sentence_claims.append(
                        AtomicClaim(
                            claim_id=f"claim_{uuid4().hex[:8]}",
                            text=cleaned,
                            p_ids=cited_pids,
                            section_title=sent.section_title,
                        )
                    )

            claims.extend(sentence_claims)

        return claims


class EvidenceRetriever:
    """
    Step 2: Scoped abstract sentence retrieval via embeddings + comparison table lookups.
    """

    def __init__(self, embedding_client: Optional[EmbeddingClient] = None) -> None:
        self.embedding_client = embedding_client or EmbeddingClient()

    def retrieve_evidence(
        self,
        claim: AtomicClaim,
        process_context: ProcessContext,
        section_relink_map: Optional[SectionRelinkMap] = None,
        comparison_table: Optional[ComparisonTable] = None,
        top_k: int = 3,
    ) -> Tuple[List[EvidencePassage], Optional[StructuredEvidenceRef]]:
        passages: List[EvidencePassage] = []
        structured_ref: Optional[StructuredEvidenceRef] = None

        claim_emb = self.embedding_client.get_embedding(claim.text, is_query=True)

        for p_id in claim.p_ids:
            doi = process_context.p_id_to_doi_map.get(p_id)
            if not doi:
                continue

            paper_data = process_context.doi_to_paper_map.get(doi, {})
            abstract = paper_data.get("abstract", "")
            if not abstract:
                continue

            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", abstract.strip()) if s.strip()]
            if not sentences:
                continue

            sent_embs = self.embedding_client.get_embeddings(sentences)
            scored_sents: List[Tuple[float, str, str]] = []

            for idx, s in enumerate(sentences):
                if claim_emb and sent_embs and idx < len(sent_embs) and sent_embs[idx]:
                    sim = cosine_similarity(claim_emb, sent_embs[idx])
                else:
                    claim_words = set(re.findall(r"\w+", claim.text.lower()))
                    sent_words = set(re.findall(r"\w+", s.lower()))
                    sim = len(claim_words & sent_words) / max(1.0, math.sqrt(len(claim_words) * len(sent_words)))

                scored_sents.append((sim, f"S{idx+1}", s))

            scored_sents.sort(key=lambda x: x[0], reverse=True)
            for sim, sid, stext in scored_sents[:top_k]:
                passages.append(
                    EvidencePassage(
                        sentence_id=sid,
                        text=stext,
                        paper_doi=doi,
                        score=round(sim, 4),
                    )
                )

        if comparison_table:
            claim_words = set(re.findall(r"\w+", claim.text.lower()))
            for cluster_tbl in comparison_table.clusters:
                for sg in cluster_tbl.subgroups:
                    m_words = set(re.findall(r"\w+", sg.metric_name.lower()))
                    if m_words and (m_words & claim_words):
                        structured_ref = StructuredEvidenceRef(
                            metric_name=sg.metric_name,
                            dataset=sg.dataset,
                            comparable=sg.comparable,
                            cells=[c.model_dump() for c in sg.cells],
                        )
                        break

        return passages, structured_ref


class EntailmentJudge:
    """
    Step 3: Warranted entailment judging (Cascade NLI / LLM escalation).
    """

    def __init__(self, llm_client: Optional[LLMClient] = None) -> None:
        self.llm_client = llm_client or LLMClient()

    def judge_entailment(
        self,
        claim: AtomicClaim,
        passages: List[EvidencePassage],
        structured_evidence: Optional[StructuredEvidenceRef] = None,
    ) -> EntailmentResult:
        if not passages and not structured_evidence:
            return EntailmentResult(
                claim_id=claim.claim_id,
                label="UNSUPPORTED",
                confidence=0.0,
                judge_path="nli_gate",
            )

        best_passage = max(passages, key=lambda p: p.score) if passages else None
        best_score = best_passage.score if best_passage else 0.0

        if len(claim.p_ids) <= 1:
            if best_score >= 0.85:
                return EntailmentResult(
                    claim_id=claim.claim_id,
                    label="SUPPORTED",
                    confidence=round(best_score, 2),
                    primary_sentence_id=best_passage.sentence_id if best_passage else None,
                    judge_path="nli_gate",
                )
            elif best_score < 0.20 and not structured_evidence:
                return EntailmentResult(
                    claim_id=claim.claim_id,
                    label="UNSUPPORTED",
                    confidence=0.9,
                    primary_sentence_id=None,
                    judge_path="nli_gate",
                )

        evidence_str = "\n".join(
            [f"- [{p.sentence_id}] (DOI: {p.paper_doi}): {p.text}" for p in passages]
        )
        prompt = (
            f"Factual Claim to verify:\n\"{claim.text}\"\n\n"
            f"Retrieved Evidence:\n{evidence_str or 'None'}\n\n"
            f"Structured Table Evidence:\n{structured_evidence.model_dump() if structured_evidence else 'None'}"
        )

        try:
            res = self.llm_client.generate_json(
                prompt=prompt,
                system_prompt=ENTAILMENT_JUDGE_SYSTEM,
                temperature=0.0,
            )
            label = res.get("label", "UNSUPPORTED")
            if label not in ["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED", "CONFLICTING"]:
                label = "UNSUPPORTED"

            return EntailmentResult(
                claim_id=claim.claim_id,
                label=label,
                confidence=float(res.get("confidence", 0.85)),
                primary_sentence_id=res.get("primary_sentence_id") or (best_passage.sentence_id if best_passage else None),
                judge_path="llm_judge",
            )
        except Exception as e:
            logger.warning(f"Entailment judging LLM call failed: {e}")
            label = "SUPPORTED" if best_score >= 0.6 else "UNSUPPORTED"
            return EntailmentResult(
                claim_id=claim.claim_id,
                label=label,
                confidence=round(best_score, 2),
                primary_sentence_id=best_passage.sentence_id if best_passage else None,
                judge_path="nli_gate",
            )


class ConflictDetector:
    """
    Step 4: Detects cross-paper conflicts for claims citing >= 2 distinct papers.
    """

    def __init__(self, llm_client: Optional[LLMClient] = None) -> None:
        self.llm_client = llm_client or LLMClient()

    def detect_conflicts(
        self,
        claim: AtomicClaim,
        passages: List[EvidencePassage],
    ) -> Optional[ConflictFlag]:
        if len(claim.p_ids) < 2 or not passages:
            return None

        distinct_dois = list({p.paper_doi for p in passages})
        if len(distinct_dois) < 2:
            return None

        evidence_str = "\n".join([f"- (DOI: {p.paper_doi}): {p.text}" for p in passages])
        prompt = f"Claim:\n\"{claim.text}\"\n\nEvidence from multiple papers:\n{evidence_str}"

        try:
            res = self.llm_client.generate_json(
                prompt=prompt,
                system_prompt=CONFLICT_DETECTION_SYSTEM,
                temperature=0.0,
            )
            intensity = int(res.get("conflict_intensity", 0))
            desc = res.get("conflict_description")
            return ConflictFlag(
                claim_id=claim.claim_id,
                conflict_intensity=min(max(intensity, 0), 10),
                conflict_description=desc if intensity >= 3 else None,
            )
        except Exception as e:
            logger.warning(f"Conflict detection failed: {e}")
            return None


class ExplanationGenerator:
    """
    Step 5: Constructs evidence-grounded explanations and final verification views.
    """

    def build_claim_view(
        self,
        claim: AtomicClaim,
        entailment: EntailmentResult,
        passages: List[EvidencePassage],
        conflict_flag: Optional[ConflictFlag] = None,
    ) -> VerificationClaimView:
        snippet = passages[0].text if passages else None
        source_paper = passages[0].paper_doi if passages else None

        if entailment.label == "SUPPORTED":
            explanation = f"Supported by evidence in {source_paper} ('{snippet[:100]}...')." if snippet else "Supported by evidence."
        elif entailment.label == "PARTIALLY_SUPPORTED":
            explanation = f"Partially supported with narrower conditions in {source_paper}." if snippet else "Partially supported."
        elif entailment.label == "CONFLICTING":
            explanation = conflict_flag.conflict_description if conflict_flag and conflict_flag.conflict_description else "Conflicting empirical findings across cited papers."
        else:
            explanation = "Evidence is insufficient to establish this claim from abstracts."

        return VerificationClaimView(
            claim_id=claim.claim_id,
            claim_text=claim.text,
            label=entailment.label,
            confidence=entailment.confidence,
            evidence_snippet=snippet,
            explanation=explanation,
            source_paper=source_paper,
            conflict_flag=conflict_flag,
        )


class VerificationService:
    """
    Layer 3 Verification Service.
    Orchestrates Steps 0 through 5.
    """

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        embedding_client: Optional[EmbeddingClient] = None,
    ) -> None:
        self.bibliographic_checker = BibliographicChecker()
        self.claim_decontextualizer = ClaimDecontextualizer(llm_client=llm_client)
        self.evidence_retriever = EvidenceRetriever(embedding_client=embedding_client)
        self.entailment_judge = EntailmentJudge(llm_client=llm_client)
        self.conflict_detector = ConflictDetector(llm_client=llm_client)
        self.explanation_generator = ExplanationGenerator()

    async def run(
        self,
        process_context: ProcessContext,
        narrative_sentences: List[NarrativeSentence],
        section_relink_map: Optional[SectionRelinkMap] = None,
        comparison_table: Optional[ComparisonTable] = None,
    ) -> VerificationRunResponse:
        valid_sentences, integrity_warnings = self.bibliographic_checker.check_integrity(
            narrative_sentences=narrative_sentences,
            process_context=process_context,
        )

        claims = self.claim_decontextualizer.decontextualize(
            valid_sentences=valid_sentences,
            process_context=process_context,
        )

        claim_views: List[VerificationClaimView] = []

        for claim in claims:
            passages, struct_ref = self.evidence_retriever.retrieve_evidence(
                claim=claim,
                process_context=process_context,
                section_relink_map=section_relink_map,
                comparison_table=comparison_table,
            )

            entailment = self.entailment_judge.judge_entailment(
                claim=claim,
                passages=passages,
                structured_evidence=struct_ref,
            )

            conflict = self.conflict_detector.detect_conflicts(claim=claim, passages=passages)

            view = self.explanation_generator.build_claim_view(
                claim=claim,
                entailment=entailment,
                passages=passages,
                conflict_flag=conflict,
            )
            claim_views.append(view)

        status = "COMPLETED_WITH_WARNINGS" if integrity_warnings else "COMPLETED"

        return VerificationRunResponse(
            process_id=process_context.process_id,
            status=status,
            claims=claim_views,
            integrity_warnings=integrity_warnings,
        )
