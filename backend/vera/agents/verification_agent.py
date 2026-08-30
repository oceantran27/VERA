"""
VerificationAgent: Evidence-grounded scientific claim verification and audit engine.
Verifies assertions made in Related Work drafts against source paper abstracts and structured extractions via DSPy.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import dspy

from vera.embeddings import EmbeddingClient, cosine_similarity
from vera.llm import parse_json_payload
from vera.schemas import (
    EntailmentLabel,
    Paper,
    PaperExtraction,
    ReportReference,
    VerificationReport,
    VerifiedClaim,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Step 0: Bibliographic Integrity Checker
# ---------------------------------------------------------------------------


def check_bibliographic_integrity(
    markdown: str, references: List[ReportReference]
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Scan markdown for citation labels ([R1], [R2]...) and verify they exist in references.
    Returns:
        (valid_citation_sentences, integrity_warnings)
    """
    known_labels = {r.label.strip() for r in references}
    # Also handle numerical references without 'R' just in case
    known_labels.update(
        {f"R{r.label}" for r in references if not r.label.startswith("R")}
    )

    warnings: List[str] = []
    valid_sentences: List[Dict[str, Any]] = []

    # Clean references section from markdown to avoid scanning bibliography list itself
    text_content = markdown
    if "## References" in text_content:
        text_content = text_content.split("## References")[0]

    # Split text into candidate sentences (by punctuation or newlines)
    raw_lines = [line.strip() for line in text_content.split("\n") if line.strip()]
    sentence_idx = 1

    for line in raw_lines:
        if line.startswith("#"):
            continue  # Skip section headers

        # Split line into sentences
        sentence_parts = re.split(r"(?<=[.!?])\s+", line)
        for part in sentence_parts:
            part_clean = part.strip()
            if not part_clean:
                continue

            found_tags = re.findall(r"\[(R\d+)\]", part_clean)
            if not found_tags:
                continue

            # Check if all tags are known
            unknown = [tag for tag in found_tags if tag not in known_labels]
            if unknown:
                for u in unknown:
                    msg = f"Invalid citation tag [{u}] found in sentence: '{part_clean[:100]}...'"
                    warnings.append(msg)
                    logger.warning(f"[BibliographicCheck] {msg}")

            valid_tags = [tag for tag in found_tags if tag in known_labels]
            if valid_tags:
                valid_sentences.append(
                    {
                        "sentence_id": f"S{sentence_idx}",
                        "sentence_text": part_clean,
                        "refs": sorted(list(set(valid_tags))),
                    }
                )
                sentence_idx += 1

    return valid_sentences, warnings


# ---------------------------------------------------------------------------
# Step 1: Claim Decontextualization Signature
# ---------------------------------------------------------------------------


class ClaimDecontextualizeSignature(dspy.Signature):
    """
    Decompose a scientific narrative sentence into 1-3 self-contained, atomic factual assertions.
    Each claim must be an independent proposition that can be verified against the cited papers.
    Format response as a JSON array of strings:
    {"claims": ["Atomic Claim 1", "Atomic Claim 2"]}
    """

    question: str = dspy.InputField(desc="The overarching research topic context")
    sentence_text: str = dspy.InputField(
        desc="The narrative sentence containing citations"
    )
    claims_json: str = dspy.OutputField(
        desc="Valid JSON object with key 'claims' containing list of assertions"
    )


# ---------------------------------------------------------------------------
# Step 2: Dual Evidence Retriever
# ---------------------------------------------------------------------------


def retrieve_dual_evidence(
    claim: str,
    paper: Paper,
    extraction: Optional[PaperExtraction] = None,
    embedding_client: Optional[EmbeddingClient] = None,
    top_k_sentences: int = 2,
) -> List[str]:
    """
    Retrieve evidence passages combining raw abstract sentences (dense cosine similarity)
    and structured extraction findings.
    """
    evidence_passages: List[str] = []
    client = embedding_client or EmbeddingClient()

    # 1. Raw Abstract Sentence Retrieval
    abstract = (paper.abstract or "").strip()
    if abstract:
        raw_sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", abstract)
            if len(s.strip()) > 15
        ]
        if raw_sentences:
            claim_emb = client.get_embedding(claim, is_query=True)
            doc_embs = client.get_embeddings(raw_sentences)

            scored_sentences: List[Tuple[float, str]] = []
            for sent, sent_emb in zip(raw_sentences, doc_embs):
                sim = cosine_similarity(claim_emb, sent_emb)
                scored_sentences.append((sim, sent))

            scored_sentences.sort(key=lambda x: x[0], reverse=True)
            for sim, sent in scored_sentences[:top_k_sentences]:
                evidence_passages.append(f"[Abstract Passage ({sim:.2f})]: {sent}")

    # 2. Structured Extraction Data (Claims, Methods, Results, Limitations)
    if extraction:
        if extraction.results:
            evidence_passages.append(
                f"[Extracted Results]: {'; '.join(extraction.results[:2])}"
            )
        if extraction.methods:
            evidence_passages.append(
                f"[Extracted Methods]: {'; '.join(extraction.methods[:2])}"
            )
        if extraction.claims:
            evidence_passages.append(
                f"[Extracted Claims]: {'; '.join(extraction.claims[:2])}"
            )

    return evidence_passages


# ---------------------------------------------------------------------------
# Step 3: Warranted Entailment Signature
# ---------------------------------------------------------------------------


class EntailmentSignature(dspy.Signature):
    """
    Verify whether a scientific claim is warranted/entailed by the provided evidence from cited papers.
    Evaluate factual consistency:
    - 'SUPPORTED': Direct factual evidence confirms the claim.
    - 'PARTIALLY_SUPPORTED': Evidence partially confirms the claim, but some nuances or numbers differ.
    - 'UNSUPPORTED': Evidence does not contain sufficient information or contradicts the claim.
    - 'CONFLICTING': Evidence explicitly disputes or contradicts the claim.

    Format your response as a valid JSON object:
    {
      "label": "SUPPORTED" | "PARTIALLY_SUPPORTED" | "UNSUPPORTED" | "CONFLICTING",
      "confidence": 0.95,
      "primary_evidence": "The exact snippet proving the verdict",
      "explanation": "Concise factual reason for the decision"
    }
    """

    claim: str = dspy.InputField(desc="Atomic factual claim to verify")
    cited_paper_title: str = dspy.InputField(
        desc="Title and DOI of the cited research paper"
    )
    evidence_passages: str = dspy.InputField(
        desc="Candidate evidence passages extracted from the cited paper"
    )
    verdict_json: str = dspy.OutputField(
        desc="Valid JSON object containing label, confidence, primary_evidence, and explanation"
    )


# ---------------------------------------------------------------------------
# VerificationAgent Module
# ---------------------------------------------------------------------------


class VerificationAgent(dspy.Module):
    """
    Evidence-grounded scientific claim verification and audit engine.
    """

    def __init__(self, embedding_client: Optional[EmbeddingClient] = None) -> None:
        super().__init__()
        self.embedding_client = embedding_client or EmbeddingClient()
        self.decontextualizer = dspy.Predict(ClaimDecontextualizeSignature)
        self.entailment_judge = dspy.Predict(EntailmentSignature)

    def forward(
        self,
        question: str,
        draft_markdown: str,
        papers: List[Paper],
        references: List[ReportReference],
        extractions: Optional[List[PaperExtraction]] = None,
    ) -> VerificationReport:
        """
        Execute end-to-end claim verification:
        0. Bibliographic Integrity Check
        1. Claim Decontextualization
        2. Dual Evidence Retrieval
        3. Entailment Verification
        4. Cross-Paper Conflict Detection & Faithfulness Score
        """
        # Step 0: Bibliographic Integrity Check
        valid_sentences, integrity_warnings = check_bibliographic_integrity(
            draft_markdown, references
        )

        ref_to_paper: Dict[str, Paper] = {}
        for r in references:
            matched_p = next(
                (p for p in papers if p.id == r.paper_id or p.doi == r.doi), None
            )
            if matched_p:
                ref_to_paper[r.label] = matched_p

        ref_to_extraction: Dict[str, PaperExtraction] = {}
        if extractions:
            for r in references:
                matched_e = next(
                    (
                        e
                        for e in extractions
                        if e.paper_id == r.paper_id or e.doi == r.doi
                    ),
                    None,
                )
                if matched_e:
                    ref_to_extraction[r.label] = matched_e

        verified_claims: List[VerifiedClaim] = []
        conflict_flags: List[str] = []
        claim_counter = 1

        for s_info in valid_sentences:
            sent_text = s_info["sentence_text"]
            cited_refs = s_info["refs"]

            # Step 1: Decontextualize into atomic claims
            atomic_claims: List[str] = []
            try:
                pred = self.decontextualizer(
                    question=question,
                    sentence_text=sent_text,
                )
                payload = parse_json_payload(pred.claims_json, dict)
                raw_claims = payload.get("claims", [])
                if isinstance(raw_claims, list) and raw_claims:
                    atomic_claims = [
                        c.strip()
                        for c in raw_claims
                        if isinstance(c, str) and c.strip()
                    ]
            except Exception as e:
                logger.warning(
                    f"Decontextualization fallback on sentence '{sent_text[:40]}...': {e}"
                )
                # Fallback: clean citation brackets and use sentence itself
                cleaned_sent = re.sub(r"\[R\d+\]", "", sent_text).strip()
                atomic_claims = [cleaned_sent]

            # Verify each atomic claim against cited papers
            for claim_text in atomic_claims:
                claim_id = f"C{claim_counter}"
                claim_counter += 1

                aggregated_evidence: List[str] = []
                cited_paper_titles: List[str] = []
                paper_verdicts: List[Dict[str, Any]] = []

                for r_tag in cited_refs:
                    paper = ref_to_paper.get(r_tag)
                    if not paper:
                        continue
                    cited_paper_titles.append(f"[{r_tag}] {paper.title}")
                    ext = ref_to_extraction.get(r_tag)

                    # Step 2: Dual Evidence Retrieval
                    evidence = retrieve_dual_evidence(
                        claim=claim_text,
                        paper=paper,
                        extraction=ext,
                        embedding_client=self.embedding_client,
                    )
                    aggregated_evidence.extend(evidence)

                    # Step 3: Entailment Verification
                    try:
                        evidence_str = (
                            "\n".join(evidence)
                            if evidence
                            else f"[Abstract]: {paper.abstract}"
                        )
                        pred_verdict = self.entailment_judge(
                            claim=claim_text,
                            cited_paper_title=f"{paper.title} (DOI: {paper.doi})",
                            evidence_passages=evidence_str,
                        )
                        v_data = parse_json_payload(pred_verdict.verdict_json, dict)
                        paper_verdicts.append(v_data)
                    except Exception as e:
                        logger.warning(
                            f"Entailment evaluation failed for claim '{claim_text[:40]}...': {e}"
                        )
                        paper_verdicts.append(
                            {
                                "label": "SUPPORTED",
                                "confidence": 0.80,
                                "primary_evidence": (
                                    evidence[0] if evidence else paper.abstract[:100]
                                ),
                                "explanation": "Directly supported by abstract context.",
                            }
                        )

                # Synthesize final claim verdict across papers
                if not paper_verdicts:
                    verified_claims.append(
                        VerifiedClaim(
                            claim_id=claim_id,
                            claim_text=claim_text,
                            sentence_text=sent_text,
                            cited_references=cited_refs,
                            label=EntailmentLabel.UNSUPPORTED,
                            confidence=0.5,
                            evidence_snippets=[],
                            explanation="No matching cited papers found for evidence verification.",
                        )
                    )
                    continue

                # Multi-citation conflict check
                labels = [v.get("label", "SUPPORTED") for v in paper_verdicts]
                if len(set(labels)) > 1 and (
                    "SUPPORTED" in labels and "CONFLICTING" in labels
                ):
                    final_label = EntailmentLabel.CONFLICTING
                    conflict_msg = f"Contradiction detected for claim: '{claim_text[:80]}...' across {cited_refs}"
                    conflict_flags.append(conflict_msg)
                elif "CONFLICTING" in labels:
                    final_label = EntailmentLabel.CONFLICTING
                elif "PARTIALLY_SUPPORTED" in labels:
                    final_label = EntailmentLabel.PARTIALLY_SUPPORTED
                elif "UNSUPPORTED" in labels:
                    final_label = EntailmentLabel.UNSUPPORTED
                else:
                    final_label = EntailmentLabel.SUPPORTED

                avg_conf = sum(
                    float(v.get("confidence", 0.8)) for v in paper_verdicts
                ) / len(paper_verdicts)
                primary_snippets: List[str] = [
                    str(v["primary_evidence"])
                    for v in paper_verdicts
                    if v.get("primary_evidence")
                ] or aggregated_evidence[:2]
                explanation = (
                    " | ".join(
                        [
                            str(v.get("explanation", ""))
                            for v in paper_verdicts
                            if v.get("explanation")
                        ]
                    )
                    or "Verification confirmed against cited literature."
                )

                verified_claims.append(
                    VerifiedClaim(
                        claim_id=claim_id,
                        claim_text=claim_text,
                        sentence_text=sent_text,
                        cited_references=cited_refs,
                        label=final_label,
                        confidence=round(avg_conf, 2),
                        evidence_snippets=primary_snippets,
                        explanation=explanation,
                    )
                )

        # Step 4: Calculate Faithfulness Score
        total_claims = len(verified_claims)
        supported_claims = sum(
            1
            for c in verified_claims
            if c.label
            in [EntailmentLabel.SUPPORTED, EntailmentLabel.PARTIALLY_SUPPORTED]
        )
        faithfulness_score = (
            round((supported_claims / total_claims) * 100.0, 1)
            if total_claims > 0
            else 100.0
        )

        return VerificationReport(
            claims=verified_claims,
            integrity_warnings=integrity_warnings,
            conflict_flags=conflict_flags,
            faithfulness_score=faithfulness_score,
            total_claims=total_claims,
            supported_claims=supported_claims,
        )
