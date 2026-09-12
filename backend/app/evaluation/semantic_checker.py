from __future__ import annotations

import asyncio
from typing import Optional

from app.evaluation.ast_parser import parse_markdown_report
from app.evaluation.context_validator import ContextValidatorEngine
from app.evaluation.eval_models import (
    FullCitationEvaluationReport,
    ParsedMarkdownReport,
    ParsedSentence,
    SemanticReliabilityScores,
    SentenceAttributionEval,
    SingleCitationAttribution,
)
from app.evaluation.exemplar_store import VectorExemplarStore
from app.evaluation.integrity_checker import evaluate_structural_integrity
from app.models import Paper, ResearchReport


def _find_paper_for_label(
    label: str,
    report: ResearchReport,
) -> Optional[Paper]:
    """Find the Paper object corresponding to a bibliography label [Rn]."""
    ref_entry = next((r for r in report.references if r.label == label), None)
    if not ref_entry:
        return None

    # First try matching by paper_id
    if ref_entry.paper_id:
        paper = next((p for p in report.papers if p.id == ref_entry.paper_id), None)
        if paper:
            return paper

    # Fallback to title matching
    ref_title = ref_entry.title.strip().lower()
    for p in report.papers:
        if p.title.strip().lower() == ref_title:
            return p

    return None


async def _evaluate_single_sentence(
    sentence: ParsedSentence,
    report: ResearchReport,
    exemplar_store: VectorExemplarStore,
    validator: ContextValidatorEngine,
) -> SentenceAttributionEval:
    """Evaluate all citations within a single sentence."""
    attributions: list[SingleCitationAttribution] = []

    # Get dynamic few-shot exemplars based on sentence hypothesis
    exemplars = await exemplar_store.get_top_k_exemplars(
        sentence.clean_text, k=3
    )

    for label in sentence.citation_labels:
        paper = _find_paper_for_label(label, report)
        if not paper:
            # Citation label does not match any known paper (phantom citation)
            attributions.append(
                SingleCitationAttribution(
                    citation_label=label,
                    paper_id=None,
                    paper_title=f"Unknown Paper ({label})",
                    verdict="NEUTRAL",
                    confidence=1.0,
                    cot_reasoning=f"Label {label} does not correspond to any paper in the bibliography.",
                    evidence_snippet="",
                )
            )
            continue

        premise = f"Title: {paper.title}\n\nAbstract: {paper.abstract or ''}"
        verif_output = await validator.verify_claim(
            premise=premise,
            hypothesis=sentence.clean_text,
            exemplars=exemplars,
        )

        attributions.append(
            SingleCitationAttribution(
                citation_label=label,
                paper_id=paper.id,
                paper_title=paper.title,
                premise_text=premise,
                verdict=verif_output.verdict,
                confidence=verif_output.confidence,
                cot_reasoning=verif_output.step3_entailment_reasoning,
                evidence_snippet=verif_output.evidence_snippet,
            )
        )

    # Per design decisions:
    # CR = 1.0 if at least one citation label reaches SUPPORTS
    has_valid_support = any(a.verdict == "SUPPORTS" for a in attributions)

    # CP contribution = supported_in_sentence / total_citations_in_sentence
    supported_count = sum(1 for a in attributions if a.verdict == "SUPPORTS")
    sentence_precision = (
        (supported_count / len(attributions)) if attributions else 0.0
    )

    return SentenceAttributionEval(
        sentence_id=sentence.sentence_id,
        raw_text=sentence.text,
        clean_hypothesis=sentence.clean_text,
        citation_labels=sentence.citation_labels,
        has_valid_support=has_valid_support,
        sentence_precision=sentence_precision,
        attributions=attributions,
    )


async def evaluate_semantic_reliability(
    report: ResearchReport,
    parsed: Optional[ParsedMarkdownReport] = None,
    exemplar_store: Optional[VectorExemplarStore] = None,
    validator_engine: Optional[ContextValidatorEngine] = None,
) -> tuple[SemanticReliabilityScores, list[SentenceAttributionEval]]:
    """Evaluate Tier 2 Semantic Reliability (CP & CR) for a research report."""
    if parsed is None:
        parsed = parse_markdown_report(report.related_work_markdown, report.references)

    if exemplar_store is None:
        exemplar_store = VectorExemplarStore()
    if validator_engine is None:
        validator_engine = ContextValidatorEngine()

    # Filter to sentences that contain at least one citation label
    cited_sentences = [s for s in parsed.sentences if s.citation_labels]

    if not cited_sentences:
        # Edge case: No citations found in report body
        scores = SemanticReliabilityScores(
            citation_precision=0.0,
            citation_recall=0.0,
            total_claims_evaluated=0,
            supported_claims_count=0,
            total_attributions_evaluated=0,
            supported_attributions_count=0,
            contradicted_attributions_count=0,
            neutral_attributions_count=0,
        )
        return scores, []

    # Run evaluations concurrently (bounded by validator_engine.semaphore)
    tasks = [
        _evaluate_single_sentence(sentence, report, exemplar_store, validator_engine)
        for sentence in cited_sentences
    ]
    sentence_evals = await asyncio.gather(*tasks)

    total_claims = len(sentence_evals)
    supported_claims = sum(1 for s in sentence_evals if s.has_valid_support)

    total_attributions = sum(len(s.attributions) for s in sentence_evals)
    supported_attributions = sum(
        1 for s in sentence_evals for a in s.attributions if a.verdict == "SUPPORTS"
    )
    contradicted_attributions = sum(
        1 for s in sentence_evals for a in s.attributions if a.verdict == "CONTRADICTS"
    )
    neutral_attributions = sum(
        1 for s in sentence_evals for a in s.attributions if a.verdict == "NEUTRAL"
    )

    # Citation Precision (CP): Total SUPPORTS / Total Attributions
    cp = (
        (supported_attributions / total_attributions)
        if total_attributions > 0
        else 0.0
    )

    # Citation Recall (CR): Sentences with at least 1 SUPPORTS / Total Evaluated Sentences
    cr = (supported_claims / total_claims) if total_claims > 0 else 0.0

    scores = SemanticReliabilityScores(
        citation_precision=round(cp, 4),
        citation_recall=round(cr, 4),
        total_claims_evaluated=total_claims,
        supported_claims_count=supported_claims,
        total_attributions_evaluated=total_attributions,
        supported_attributions_count=supported_attributions,
        contradicted_attributions_count=contradicted_attributions,
        neutral_attributions_count=neutral_attributions,
    )

    return scores, list(sentence_evals)


async def evaluate_full_report(
    report: ResearchReport,
    exemplar_store: Optional[VectorExemplarStore] = None,
    validator_engine: Optional[ContextValidatorEngine] = None,
) -> FullCitationEvaluationReport:
    """Run both Tier 1 (Structural Integrity) and Tier 2 (Semantic Reliability)."""
    structural_scores, parsed = evaluate_structural_integrity(report)
    semantic_scores, sentence_evals = await evaluate_semantic_reliability(
        report=report,
        parsed=parsed,
        exemplar_store=exemplar_store,
        validator_engine=validator_engine,
    )

    model_name = validator_engine.model if validator_engine else "gpt-4.1-mini"

    return FullCitationEvaluationReport(
        report_id=report.id,
        question=report.question,
        evaluator_model=model_name,
        structural_scores=structural_scores,
        semantic_scores=semantic_scores,
        sentence_evaluations=sentence_evals,
    )
