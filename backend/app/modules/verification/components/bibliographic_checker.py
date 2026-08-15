"""
Step 0: Bibliographic Checker.
Verifies existence of cited papers (P_id -> DOI) within a ProcessContext without LLM calls.
"""
import re
from typing import List, Dict, Any, Tuple, Optional
from app.modules.verification.schemas import ProcessContext, BibliographicCheckResult


class BibliographicChecker:
    """
    Validates paper citation existence for (process_id, paper_id) composite keys.
    Zero LLM calls (deterministic lookup).
    """

    def extract_citation_refs(self, sentence_text: str) -> List[str]:
        """
        Extracts citation markers like [P1], [P2] from narrative text.
        """
        matches = re.findall(r'\[(P\d+)\]', sentence_text)
        return list(dict.fromkeys(matches))  # Preserve order, deduplicate

    def check_integrity(
        self,
        narrative_sentences: List[Any],
        process_context: ProcessContext
    ) -> Tuple[List[Any], List[BibliographicCheckResult]]:
        """
        Runs deterministic existence validation for (process_id, paper_id) pairs.

        Args:
            narrative_sentences: List of NarrativeSentence objects or dicts with text and cited refs.
            process_context: ProcessContext holding (process_id, paper_id) -> DOI mapping.

        Returns:
            Tuple of (valid_sentences, integrity_warnings)
        """
        valid_sentences = []
        warnings: List[BibliographicCheckResult] = []

        for idx, sentence in enumerate(narrative_sentences):
            # Handle object vs dict
            if hasattr(sentence, "cited_paper_refs") and sentence.cited_paper_refs:
                cited_refs = sentence.cited_paper_refs
            elif isinstance(sentence, dict) and "cited_paper_refs" in sentence:
                cited_refs = sentence["cited_paper_refs"]
            else:
                sentence_text = getattr(sentence, "sentence_text", None) or (
                    sentence.get("sentence_text") if isinstance(sentence, dict) else str(sentence)
                )
                cited_refs = self.extract_citation_refs(sentence_text)

            span_id = str(getattr(sentence, "sentence_order", idx + 1))
            has_invalid = False

            if not cited_refs:
                # No citations in this sentence - pass through as valid
                valid_sentences.append(sentence)
                continue

            for p_id in cited_refs:
                doi = process_context.get_doi_for_ref(p_id)
                if not doi:
                    warnings.append(
                        BibliographicCheckResult(
                            claim_span_id=span_id,
                            p_id=p_id,
                            process_id=process_context.process_id,
                            doi=None,
                            label="INVALID_CITATION",
                            reason="id_not_found"
                        )
                    )
                    has_invalid = True

            if not has_invalid:
                valid_sentences.append(sentence)

        return valid_sentences, warnings

