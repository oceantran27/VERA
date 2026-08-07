"""
Step 4: Narrative Synthesizer.
Generates citation-marked prose synthesis narrative from structured extractions and comparison tables in a single LLM call.
Enforces drop-and-warn validation (Checks A & B) and paper coverage checking.
"""
import logging
import re
from typing import List, Dict, Any, Optional, Set

from app.config import settings
from app.infrastructure.llm.prompt_loader import load_prompt
from app.infrastructure.llm.provider import BaseLLMProvider, LLMProviderFactory
from app.modules.synthesis.components.structured_extractor import tokenize_abstract
from app.modules.synthesis.exceptions import NarrativeGenerationError
from app.modules.synthesis.schemas import (
    PaperExtraction,
    ComparisonTable,
    NarrativeSentence,
    NarrativeSynthesis,
)

logger = logging.getLogger(__name__)


class NarrativeSynthesizer:
    """
    Synthesizes structured extractions and comparison tables into citation-grounded narrative prose.
    """

    CITATION_REGEX = re.compile(r"\[(P\d+(?:,\s*P\d+)*)\]")

    def __init__(
        self,
        llm_provider: Optional[BaseLLMProvider] = None,
        model_name: Optional[str] = None,
    ) -> None:
        self.model_name = model_name or settings.CHEAP_LLM_MODEL
        self.llm_provider = llm_provider or LLMProviderFactory.get_provider(self.model_name)

    def synthesize(
        self,
        extractions: List[PaperExtraction],
        comparison_table: ComparisonTable,
    ) -> NarrativeSynthesis:
        """
        Executes Step 4: Narrative Synthesis Generation over all clusters.
        """
        if not extractions:
            return NarrativeSynthesis()

        valid_paper_refs: Set[str] = {e.public_paper_ref for e in extractions}

        # 1. Format inputs for single LLM prompt call
        formatted_extractions = self._format_extractions(extractions)
        formatted_table = self._format_comparison_table(comparison_table)

        system_prompt = load_prompt("synthesis/narrative_synthesizer_system.txt")
        user_prompt_template = load_prompt("synthesis/narrative_synthesizer_user.txt")

        user_prompt = user_prompt_template.format(
            formatted_extractions=formatted_extractions,
            formatted_comparison_table=formatted_table,
        )

        # 2. Call LLM (single call for the entire synthesis run)
        try:
            raw_narrative_text = self.llm_provider.complete(
                prompt=user_prompt,
                system_prompt=system_prompt,
                temperature=0.2,
            ).strip()
        except Exception as exc:
            logger.error(f"Narrative synthesis LLM call failed: {exc}")
            raise NarrativeGenerationError(f"Narrative synthesis generation failed: {str(exc)}") from exc

        if not raw_narrative_text:
            raise NarrativeGenerationError("LLM returned empty narrative output.")

        # 3. Tokenize response prose into sentences
        abstract_sentences = tokenize_abstract(raw_narrative_text)
        if not abstract_sentences:
            raise NarrativeGenerationError("Unable to tokenize LLM narrative response into sentences.")

        raw_sentence_texts = [s.text for s in abstract_sentences]

        # 4. Apply Sub-step 4 Validation: Drop-and-warn (Checks A & B)
        surviving_sentences: List[NarrativeSentence] = []
        excluded_sentences: List[Dict[str, Any]] = []
        cited_paper_refs_seen: Set[str] = set()

        sentence_order = 1
        for raw_sentence in raw_sentence_texts:
            parsed_refs = self._parse_citation_refs(raw_sentence)

            # Check A — Must have at least one [P_id] marker
            if not parsed_refs:
                logger.warning(
                    f"Narrative sentence dropped (Check A - Missing Citation Marker): '{raw_sentence}'"
                )
                excluded_sentences.append({
                    "raw_sentence": raw_sentence,
                    "reason": "MISSING_CITATION_MARKER",
                    "detail": "Sentence does not contain any [P_id] citation markers.",
                })
                continue

            # Check B — Every [P_id] marker must resolve to a valid public_paper_ref
            invalid_refs = [ref for ref in parsed_refs if ref not in valid_paper_refs]
            if invalid_refs:
                logger.warning(
                    f"Narrative sentence dropped (Check B - Unresolved Citation Marker {invalid_refs}): '{raw_sentence}'"
                )
                excluded_sentences.append({
                    "raw_sentence": raw_sentence,
                    "reason": "UNRESOLVED_CITATION_MARKER",
                    "detail": f"Sentence contains unresolved citation marker(s): {', '.join(invalid_refs)}.",
                })
                continue

            # Surviving sentence
            surviving_sentences.append(
                NarrativeSentence(
                    sentence_order=sentence_order,
                    sentence_text=raw_sentence,
                    cited_paper_refs=parsed_refs,
                )
            )
            sentence_order += 1
            cited_paper_refs_seen.update(parsed_refs)

        # 5. Run-level coverage check (Sub-step 6)
        missing_papers = [
            ref for ref in sorted(valid_paper_refs)
            if ref not in cited_paper_refs_seen
        ]

        combined_surviving_text = " ".join([s.sentence_text for s in surviving_sentences])

        return NarrativeSynthesis(
            text=combined_surviving_text,
            sentences=surviving_sentences,
            excluded_sentences=excluded_sentences,
            missing_papers=missing_papers,
        )

    def _parse_citation_refs(self, sentence_text: str) -> List[str]:
        """
        Parses [P_id] citation markers from sentence text using regex.
        Supports single [P1] and grouped [P1, P2] markers.
        """
        matches = self.CITATION_REGEX.findall(sentence_text)
        refs: List[str] = []
        for match in matches:
            # Split comma-separated refs like "P1, P2"
            parts = [p.strip() for p in match.split(",") if p.strip()]
            for p in parts:
                if p not in refs:
                    refs.append(p)
        return refs

    def _format_extractions(self, extractions: List[PaperExtraction]) -> str:
        formatted = []
        for ext in extractions:
            lines = [
                f"Paper [{ext.public_paper_ref}] (DOI: {ext.paper_doi}):",
                f"  Method: {ext.method or 'N/A'}",
                f"  Approach Type: {ext.approach_type or 'N/A'}",
                f"  Dataset: {ext.dataset or 'N/A'}",
                f"  Metric: {ext.metric or 'N/A'}",
                f"  Contribution: {ext.contribution or 'N/A'}",
            ]
            if ext.results:
                results_str = ", ".join(
                    [
                        f"{r.metric_name}: {r.value} (Dataset: {r.dataset or 'N/A'}, Condition: {r.condition or 'N/A'})"
                        for r in ext.results
                    ]
                )
                lines.append(f"  Results: {results_str}")
            formatted.append("\n".join(lines))
        return "\n\n".join(formatted)

    def _format_comparison_table(self, comparison_table: ComparisonTable) -> str:
        if not comparison_table or not comparison_table.clusters:
            return "No comparison table available."

        formatted_clusters = []
        for cluster_table in comparison_table.clusters:
            lines = [f"Cluster: '{cluster_table.cluster_label}'"]
            if not cluster_table.sub_groups:
                lines.append("  (No comparison sub-groups)")
            else:
                for sg in cluster_table.sub_groups:
                    comp_str = "comparable: true (direct comparison allowed)" if sg.comparable else "comparable: false (narrate in own context)"
                    lines.append(f"  - Sub-Group: Metric='{sg.metric_name}', Dataset='{sg.dataset or 'N/A'}' [{comp_str}]")
                    for entry in sg.entries:
                        lines.append(
                            f"      Entry: Paper [{entry.public_paper_ref}] -> Value: '{entry.value}' (Condition: '{entry.condition or 'N/A'}')"
                        )
            formatted_clusters.append("\n".join(lines))

        return "\n\n".join(formatted_clusters)
