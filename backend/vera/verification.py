"""
Layer 3: Claim Verification Module.

Chains Steps 0 through 5:
- Step 0: Bibliographic Integrity Checker (0-LLM deterministic existence & retraction check)
- Step 1: Claim Segmenter & Decontextualizer (LLM decomposition into atomic, self-contained assertions)
- Step 2: Scoped Evidence Retriever (abstract sentence retrieval via embedding similarity + comparison tables)
- Step 3: Warranted-Entailment Judge (Cascade Gate NLI / LLM 3-question escalation)
- Step 4: Cross-Paper Conflict Detector (11-point conflict intensity scoring for multi-citation claims)
- Step 5: Explanation & View Builder (evidence-grounded audit view generation)
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any, Dict, List, Literal, Optional, Tuple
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
    BibliographicCheckLabel,
    BibliographicCheckResult,
    ComparisonTable,
    ConflictFlag,
    EntailmentLabel,
    EntailmentResult,
    EvidencePassage,
    JudgePath,
    NarrativeSentence,
    ProcessContext,
    SectionRelinkMap,
    StructuredEvidenceRef,
    VerificationClaimView,
    VerificationRunResponse,
    VerificationRunStatus,
)

logger = logging.getLogger(__name__)

SPECULATIVE_KEYWORDS: Tuple[str, ...] = (
    "might suggest",
    "could suggest",
    "may suggest",
    "might indicate",
    "could indicate",
    "may indicate",
    "future work",
    "remains to be seen",
    "speculate",
    "hypothesize that",
)


# ============================================================================
# Step 0: Bibliographic Integrity Check (0-LLM Deterministic)
# ============================================================================


def extract_citation_refs(text: str) -> List[str]:
    """
    Extract citation tokens (e.g. [P1], [P2]) from text.
    """
    matches = re.findall(r"\[P(\d+)\]", text)
    return [f"P{m}" for m in matches]


def check_bibliographic_integrity(
    narrative_sentences: List[NarrativeSentence],
    process_context: ProcessContext,
) -> Tuple[List[NarrativeSentence], List[BibliographicCheckResult]]:
    """
    Validate citation markers [P_id] and retraction status deterministically.
    """
    valid_sentences: List[NarrativeSentence] = []
    warnings: List[BibliographicCheckResult] = []

    for idx, sentence in enumerate(narrative_sentences, start=1):
        cited_refs = extract_citation_refs(sentence.text)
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
                        label=BibliographicCheckLabel.INVALID_CITATION,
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
                        label=BibliographicCheckLabel.VALID_CITATION,
                        reason="retracted_paper",
                        retraction_flag=True,
                    )
                )

        if not has_invalid:
            valid_sentences.append(sentence)

    return valid_sentences, warnings


# ============================================================================
# Step 1: Claim Segmentation & Decontextualization
# ============================================================================


def decontextualize_claims(
    valid_sentences: List[NarrativeSentence],
    process_context: ProcessContext,
    llm_client: Optional[LLMClient] = None,
) -> List[AtomicClaim]:
    """
    Split narrative sentences into atomic, decontextualized factual claims and prune speculation.
    """
    claims: List[AtomicClaim] = []
    if not valid_sentences:
        return claims

    client = llm_client or LLMClient()

    for sent in valid_sentences:
        if any(kw in sent.text.lower() for kw in SPECULATIVE_KEYWORDS):
            continue

        cited_pids = extract_citation_refs(sent.text)

        prompt = (
            f"Narrative Sentence: {sent.text}\n"
            f"Cited Paper Tokens: {cited_pids}\n"
            f"Paper Context: {process_context.p_id_to_doi_map}"
        )

        sentence_claims: List[AtomicClaim] = []
        try:
            res = client.generate_json(
                prompt=prompt,
                system_prompt=CLAIM_DECONTEXTUALIZATION_SYSTEM,
                temperature=0.0,
            )
            raw_claims = res.get("claims", [])
            for item in raw_claims:
                text = (item.get("text") or "").strip()
                if not text or any(kw in text.lower() for kw in SPECULATIVE_KEYWORDS):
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
            if cleaned and not any(
                kw in cleaned.lower() for kw in SPECULATIVE_KEYWORDS
            ):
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


# ============================================================================
# Step 2: Scoped Evidence Retrieval
# ============================================================================


def retrieve_scoped_evidence(
    claim: AtomicClaim,
    process_context: ProcessContext,
    section_relink_map: Optional[SectionRelinkMap] = None,
    comparison_table: Optional[ComparisonTable] = None,
    embedding_client: Optional[EmbeddingClient] = None,
    top_k: int = 3,
) -> Tuple[List[EvidencePassage], Optional[StructuredEvidenceRef]]:
    """
    Retrieve top-k relevant abstract sentences via embeddings and search structured comparison tables.
    """
    passages: List[EvidencePassage] = []
    structured_ref: Optional[StructuredEvidenceRef] = None
    emb_client = embedding_client or EmbeddingClient()

    claim_emb = emb_client.get_embedding(claim.text, is_query=True)

    for p_id in claim.p_ids:
        doi = process_context.p_id_to_doi_map.get(p_id)
        if not doi:
            continue

        paper_data = process_context.doi_to_paper_map.get(doi, {})
        abstract = paper_data.get("abstract", "")
        if not abstract:
            continue

        sentences = [
            s.strip() for s in re.split(r"(?<=[.!?])\s+", abstract.strip()) if s.strip()
        ]
        if not sentences:
            continue

        sent_embs = emb_client.get_embeddings(sentences)
        scored_sents: List[Tuple[float, str, str]] = []

        for idx, s in enumerate(sentences):
            if claim_emb and sent_embs and idx < len(sent_embs) and sent_embs[idx]:
                sim = cosine_similarity(claim_emb, sent_embs[idx])
            else:
                claim_words = set(re.findall(r"\w+", claim.text.lower()))
                sent_words = set(re.findall(r"\w+", s.lower()))
                sim = len(claim_words & sent_words) / max(
                    1.0, math.sqrt(len(claim_words) * len(sent_words))
                )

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


# ============================================================================
# Step 3: Warranted Entailment (Cascade Gate)
# ============================================================================


def judge_warranted_entailment(
    claim: AtomicClaim,
    passages: List[EvidencePassage],
    structured_evidence: Optional[StructuredEvidenceRef] = None,
    llm_client: Optional[LLMClient] = None,
) -> EntailmentResult:
    """
    Judge entailment using a strict Cascade Gate (NLI fast-path vs LLM escalation).
    """
    if not passages and not structured_evidence:
        return EntailmentResult(
            claim_id=claim.claim_id,
            label=EntailmentLabel.UNSUPPORTED,
            confidence=0.0,
            judge_path=JudgePath.NLI_GATE,
        )

    best_passage = max(passages, key=lambda p: p.score) if passages else None
    best_score = best_passage.score if best_passage else 0.0

    # Gate 1 & 2: Single-citation fast-paths
    if len(claim.p_ids) <= 1:
        if best_score >= 0.85:
            return EntailmentResult(
                claim_id=claim.claim_id,
                label=EntailmentLabel.SUPPORTED,
                confidence=round(best_score, 2),
                primary_sentence_id=best_passage.sentence_id if best_passage else None,
                judge_path=JudgePath.NLI_GATE,
            )
        elif best_score < 0.20 and not structured_evidence:
            return EntailmentResult(
                claim_id=claim.claim_id,
                label=EntailmentLabel.UNSUPPORTED,
                confidence=0.9,
                primary_sentence_id=None,
                judge_path=JudgePath.NLI_GATE,
            )

    # Gate 3: 3-question LLM escalation
    client = llm_client or LLMClient()
    evidence_str = "\n".join(
        [f"- [{p.sentence_id}] (DOI: {p.paper_doi}): {p.text}" for p in passages]
    )
    prompt = (
        f'Factual Claim to verify:\n"{claim.text}"\n\n'
        f"Retrieved Evidence:\n{evidence_str or 'None'}\n\n"
        f"Structured Table Evidence:\n{structured_evidence.model_dump() if structured_evidence else 'None'}"
    )

    try:
        res = client.generate_json(
            prompt=prompt,
            system_prompt=ENTAILMENT_JUDGE_SYSTEM,
            temperature=0.0,
        )
        raw_label = str(res.get("label", "UNSUPPORTED")).upper()
        label: EntailmentLabel
        if raw_label in EntailmentLabel._value2member_map_:
            label = EntailmentLabel(raw_label)
        else:
            label = EntailmentLabel.UNSUPPORTED

        return EntailmentResult(
            claim_id=claim.claim_id,
            label=label,
            confidence=float(res.get("confidence", 0.85)),
            primary_sentence_id=res.get("primary_sentence_id")
            or (best_passage.sentence_id if best_passage else None),
            judge_path=JudgePath.LLM_JUDGE,
        )
    except Exception as e:
        logger.warning(f"Entailment judging LLM call failed: {e}")
        fallback_label = (
            EntailmentLabel.SUPPORTED
            if best_score >= 0.6
            else EntailmentLabel.UNSUPPORTED
        )
        return EntailmentResult(
            claim_id=claim.claim_id,
            label=fallback_label,
            confidence=round(best_score, 2),
            primary_sentence_id=best_passage.sentence_id if best_passage else None,
            judge_path=JudgePath.NLI_GATE,
        )


# ============================================================================
# Step 4: Cross-Paper Conflict Detection
# ============================================================================


def detect_cross_paper_conflicts(
    claim: AtomicClaim,
    passages: List[EvidencePassage],
    llm_client: Optional[LLMClient] = None,
) -> Optional[ConflictFlag]:
    """
    Detect cross-paper empirical contradictions on an 11-point intensity scale (0-10).
    """
    if len(claim.p_ids) < 2 or not passages:
        return None

    distinct_dois = list({p.paper_doi for p in passages})
    if len(distinct_dois) < 2:
        return None

    client = llm_client or LLMClient()
    evidence_str = "\n".join([f"- (DOI: {p.paper_doi}): {p.text}" for p in passages])
    prompt = f'Claim:\n"{claim.text}"\n\nEvidence from multiple papers:\n{evidence_str}'

    try:
        res = client.generate_json(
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


# ============================================================================
# Step 5: Explanation & Audit View Generation
# ============================================================================


def build_verification_claim_view(
    claim: AtomicClaim,
    entailment: EntailmentResult,
    passages: List[EvidencePassage],
    conflict_flag: Optional[ConflictFlag] = None,
) -> VerificationClaimView:
    """
    Construct human-readable evidence justification and audit view for a verified claim.
    """
    snippet = passages[0].text if passages else None
    source_paper = passages[0].paper_doi if passages else None

    if entailment.label == EntailmentLabel.SUPPORTED:
        explanation = (
            f"Supported by evidence in {source_paper} ('{snippet[:100]}...')."
            if snippet
            else "Supported by evidence."
        )
    elif entailment.label == EntailmentLabel.PARTIALLY_SUPPORTED:
        explanation = (
            f"Partially supported with narrower conditions in {source_paper}."
            if snippet
            else "Partially supported."
        )
    elif entailment.label == EntailmentLabel.CONFLICTING:
        explanation = (
            conflict_flag.conflict_description
            if conflict_flag and conflict_flag.conflict_description
            else "Conflicting empirical findings across cited papers."
        )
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


# ============================================================================
# Backward-Compatible Class Shims
# ============================================================================


class BibliographicChecker:
    """Backward-compatible shim for Step 0 Bibliographic Integrity Check."""

    def extract_citation_refs(self, text: str) -> List[str]:
        return extract_citation_refs(text)

    def check_integrity(
        self,
        narrative_sentences: List[NarrativeSentence],
        process_context: ProcessContext,
    ) -> Tuple[List[NarrativeSentence], List[BibliographicCheckResult]]:
        return check_bibliographic_integrity(narrative_sentences, process_context)


class ClaimDecontextualizer:
    """Backward-compatible shim for Step 1 Claim Decontextualization."""

    SPECULATIVE_KEYWORDS = list(SPECULATIVE_KEYWORDS)

    def __init__(self, llm_client: Optional[LLMClient] = None) -> None:
        self.llm_client = llm_client

    def decontextualize(
        self,
        valid_sentences: List[NarrativeSentence],
        process_context: ProcessContext,
    ) -> List[AtomicClaim]:
        return decontextualize_claims(
            valid_sentences=valid_sentences,
            process_context=process_context,
            llm_client=self.llm_client,
        )


class EvidenceRetriever:
    """Backward-compatible shim for Step 2 Evidence Retrieval."""

    def __init__(self, embedding_client: Optional[EmbeddingClient] = None) -> None:
        self.embedding_client = embedding_client

    def retrieve_evidence(
        self,
        claim: AtomicClaim,
        process_context: ProcessContext,
        section_relink_map: Optional[SectionRelinkMap] = None,
        comparison_table: Optional[ComparisonTable] = None,
        top_k: int = 3,
    ) -> Tuple[List[EvidencePassage], Optional[StructuredEvidenceRef]]:
        return retrieve_scoped_evidence(
            claim=claim,
            process_context=process_context,
            section_relink_map=section_relink_map,
            comparison_table=comparison_table,
            embedding_client=self.embedding_client,
            top_k=top_k,
        )


class EntailmentJudge:
    """Backward-compatible shim for Step 3 Entailment Judging."""

    def __init__(self, llm_client: Optional[LLMClient] = None) -> None:
        self.llm_client = llm_client

    def judge_entailment(
        self,
        claim: AtomicClaim,
        passages: List[EvidencePassage],
        structured_evidence: Optional[StructuredEvidenceRef] = None,
    ) -> EntailmentResult:
        return judge_warranted_entailment(
            claim=claim,
            passages=passages,
            structured_evidence=structured_evidence,
            llm_client=self.llm_client,
        )


class ConflictDetector:
    """Backward-compatible shim for Step 4 Conflict Detection."""

    def __init__(self, llm_client: Optional[LLMClient] = None) -> None:
        self.llm_client = llm_client

    def detect_conflicts(
        self,
        claim: AtomicClaim,
        passages: List[EvidencePassage],
    ) -> Optional[ConflictFlag]:
        return detect_cross_paper_conflicts(
            claim=claim,
            passages=passages,
            llm_client=self.llm_client,
        )


class ExplanationGenerator:
    """Backward-compatible shim for Step 5 Explanation Generation."""

    def build_claim_view(
        self,
        claim: AtomicClaim,
        entailment: EntailmentResult,
        passages: List[EvidencePassage],
        conflict_flag: Optional[ConflictFlag] = None,
    ) -> VerificationClaimView:
        return build_verification_claim_view(
            claim=claim,
            entailment=entailment,
            passages=passages,
            conflict_flag=conflict_flag,
        )


# ============================================================================
# Service Orchestrator
# ============================================================================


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
        self.llm_client = llm_client or LLMClient()
        self.embedding_client = embedding_client or EmbeddingClient()

    async def run(
        self,
        process_context: ProcessContext,
        narrative_sentences: List[NarrativeSentence],
        section_relink_map: Optional[SectionRelinkMap] = None,
        comparison_table: Optional[ComparisonTable] = None,
    ) -> VerificationRunResponse:
        """
        Execute full Layer 3 claim verification workflow.
        """
        valid_sentences, integrity_warnings = check_bibliographic_integrity(
            narrative_sentences=narrative_sentences,
            process_context=process_context,
        )

        claims = decontextualize_claims(
            valid_sentences=valid_sentences,
            process_context=process_context,
            llm_client=self.llm_client,
        )

        claim_views: List[VerificationClaimView] = []

        for claim in claims:
            passages, struct_ref = retrieve_scoped_evidence(
                claim=claim,
                process_context=process_context,
                section_relink_map=section_relink_map,
                comparison_table=comparison_table,
                embedding_client=self.embedding_client,
            )

            entailment = judge_warranted_entailment(
                claim=claim,
                passages=passages,
                structured_evidence=struct_ref,
                llm_client=self.llm_client,
            )

            conflict = detect_cross_paper_conflicts(
                claim=claim,
                passages=passages,
                llm_client=self.llm_client,
            )

            view = build_verification_claim_view(
                claim=claim,
                entailment=entailment,
                passages=passages,
                conflict_flag=conflict,
            )
            claim_views.append(view)

        status: VerificationRunStatus = (
            VerificationRunStatus.COMPLETED_WITH_WARNINGS
            if integrity_warnings
            else VerificationRunStatus.COMPLETED
        )

        return VerificationRunResponse(
            process_id=process_context.process_id,
            status=status,
            claims=claim_views,
            integrity_warnings=integrity_warnings,
        )
