"""
Phase E: Scoped Narrative Synthesizer.
Generates citation-marked prose synthesis narrative from raw abstracts, extractions, and comparison tables.
"""
import logging
import re
from typing import List, Dict, Any, Optional, Set, Tuple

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
    PaperInputSchema,
    SectionRelinkMap,
)

logger = logging.getLogger(__name__)


class NarrativeSynthesizer:
    """
    Synthesizes structured extractions and comparison tables into citation-grounded narrative prose.
    Supports Phase E Scoped Narrative Synthesis with Abstract Passthrough and Context Continuity.
    """

    CITATION_REGEX = re.compile(r"\[(P\d+(?:,\s*P\d+)*)\]")

    def __init__(
        self,
        llm_provider: Optional[BaseLLMProvider] = None,
        model_name: Optional[str] = None,
    ) -> None:
        self.model_name = model_name or settings.CHEAP_LLM_MODEL
        self.llm_provider = llm_provider or LLMProviderFactory.get_provider(self.model_name)

    def synthesize_scoped(
        self,
        extractions: List[PaperExtraction],
        comparison_table: ComparisonTable,
        raw_papers: List[PaperInputSchema],
        section_relink_map: SectionRelinkMap,
    ) -> NarrativeSynthesis:
        """
        Phase E: Executes Scoped Section Narrative Synthesis (1 call/section) with Abstract Passthrough.
        """
        if not extractions or not section_relink_map or not section_relink_map.section_papers:
            return self.synthesize(extractions, comparison_table)

        paper_map = {p.paper_doi: p for p in raw_papers}
        extraction_map = {e.paper_doi: e for e in extractions}
        all_valid_paper_refs: Set[str] = {e.public_paper_ref for e in extractions}

        all_sentences: List[NarrativeSentence] = []
        cited_paper_refs_seen: Set[str] = set()

        prev_section_summary = ""
        global_sentence_order = 1

        for section_key, paper_dois in section_relink_map.section_papers.items():
            section_extractions = [extraction_map[doi] for doi in paper_dois if doi in extraction_map]
            section_raw_papers = [paper_map[doi] for doi in paper_dois if doi in paper_map]

            if not section_extractions:
                continue

            section_paper_refs = {e.public_paper_ref for e in section_extractions}

            section_sentences, _ = self._synthesize_single_section(
                section_key=section_key,
                eligible_paper_refs=section_paper_refs,
                section_extractions=section_extractions,
                section_raw_papers=section_raw_papers,
                comparison_table=comparison_table,
                prev_section_summary=prev_section_summary,
            )

            # Re-index sentence order for global narrative
            for sent in section_sentences:
                sent.sentence_order = global_sentence_order
                global_sentence_order += 1
                all_sentences.append(sent)
                cited_paper_refs_seen.update(sent.cited_paper_refs)

            # Update prev_section_summary for context continuity (1-2 sentences of section)
            if section_sentences:
                prev_section_summary = " ".join([s.sentence_text for s in section_sentences[:2]])

        missing_papers = [
            ref for ref in sorted(all_valid_paper_refs)
            if ref not in cited_paper_refs_seen
        ]

        combined_text = "\n\n".join([s.sentence_text for s in all_sentences])

        return NarrativeSynthesis(
            text=combined_text,
            sentences=all_sentences,
            missing_papers=missing_papers,
        )

    def _synthesize_single_section(
        self,
        section_key: str,
        eligible_paper_refs: Set[str],
        section_extractions: List[PaperExtraction],
        section_raw_papers: List[PaperInputSchema],
        comparison_table: ComparisonTable,
        prev_section_summary: str = "",
    ) -> Tuple[List[NarrativeSentence], str]:
        """
        Executes single LLM call for a section (Phase E).
        """
        abstract_blocks = []
        for p in section_raw_papers:
            ref = p.public_paper_ref or "P1"
            text = (p.abstract or "").strip()
            if text:
                abstract_blocks.append(f"[{ref} Abstract] Title: {p.title}\n{text}")

        raw_abstract_text = "\n\n".join(abstract_blocks) if abstract_blocks else "No abstract text available."
        formatted_extractions = self._format_extractions(section_extractions)
        formatted_table = self._format_comparison_table(comparison_table)

        system_prompt_template = load_prompt("synthesis/scoped_narrative_system.txt")
        user_prompt_template = load_prompt("synthesis/scoped_narrative_user.txt")

        eligible_refs_str = ", ".join(sorted(eligible_paper_refs))
        system_prompt = system_prompt_template.format(eligible_paper_refs=eligible_refs_str)
        user_prompt = user_prompt_template.format(
            section_label=section_key,
            eligible_paper_refs=eligible_refs_str,
            prev_section_summary=prev_section_summary or "None (First Section)",
            raw_abstract_texts=raw_abstract_text,
            extractions_text=formatted_extractions,
            comparison_table_text=formatted_table,
        )

        try:
            raw_section_text = self.llm_provider.complete(
                prompt=user_prompt,
                system_prompt=system_prompt,
                temperature=0.2,
            ).strip()
        except Exception as exc:
            logger.error(f"Scoped section synthesis LLM call failed for section '{section_key}': {exc}")
            return [], ""

        if not raw_section_text:
            return [], ""

        tokenized = tokenize_abstract(raw_section_text)
        section_sentences: List[NarrativeSentence] = []

        for idx, s in enumerate(tokenized, start=1):
            parsed_refs = self._parse_citation_refs(s.text)
            section_sentences.append(
                NarrativeSentence(
                    sentence_order=idx,
                    sentence_text=s.text,
                    cited_paper_refs=parsed_refs,
                )
            )

        return section_sentences, raw_section_text

    def synthesize(
        self,
        extractions: List[PaperExtraction],
        comparison_table: ComparisonTable,
    ) -> NarrativeSynthesis:
        """
        Executes legacy single LLM call Narrative Synthesis Generation.
        """
        if not extractions:
            return NarrativeSynthesis()

        valid_paper_refs: Set[str] = {e.public_paper_ref for e in extractions}
        formatted_extractions = self._format_extractions(extractions)
        formatted_table = self._format_comparison_table(comparison_table)

        system_prompt = load_prompt("synthesis/narrative_synthesizer_system.txt")
        user_prompt_template = load_prompt("synthesis/narrative_synthesizer_user.txt")

        user_prompt = user_prompt_template.format(
            formatted_extractions=formatted_extractions,
            formatted_comparison_table=formatted_table,
        )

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

        abstract_sentences = tokenize_abstract(raw_narrative_text)
        if not abstract_sentences:
            raise NarrativeGenerationError("Unable to tokenize LLM narrative response into sentences.")

        surviving_sentences: List[NarrativeSentence] = []
        cited_paper_refs_seen: Set[str] = set()

        for idx, s in enumerate(abstract_sentences, start=1):
            parsed_refs = self._parse_citation_refs(s.text)
            surviving_sentences.append(
                NarrativeSentence(
                    sentence_order=idx,
                    sentence_text=s.text,
                    cited_paper_refs=parsed_refs,
                )
            )
            cited_paper_refs_seen.update(parsed_refs)

        missing_papers = [
            ref for ref in sorted(valid_paper_refs)
            if ref not in cited_paper_refs_seen
        ]

        combined_surviving_text = " ".join([s.sentence_text for s in surviving_sentences])

        return NarrativeSynthesis(
            text=combined_surviving_text,
            sentences=surviving_sentences,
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
