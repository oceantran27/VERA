"""
Phase B: Structured Extractor (Cluster-Conditioned Extractor).
Extracts methodologies, datasets, approach types, metrics, contributions, and results per paper abstract using LLM.
Enforces sentence-indexed provenance (sentence_id) and strict validation.
"""
import logging
import re
from typing import List, Dict, Any, Optional, Tuple

from app.config import settings
from app.infrastructure.llm.prompt_loader import load_prompt
from app.infrastructure.llm.provider import BaseLLMProvider, LLMProviderFactory
from app.modules.synthesis.exceptions import ExtractionProvenanceError, ExtractionError
from app.modules.synthesis.schemas import (
    AbstractSentence,
    PaperExtraction,
    PaperExtractionLLMOutput,
    PaperExtractionResult,
    PaperInputSchema,
    StructuredExtractionResponse,
)

logger = logging.getLogger(__name__)



def tokenize_abstract(abstract: str) -> List[AbstractSentence]:
    """
    Splits abstract text into 0-indexed sentences.
    """
    if not abstract or not abstract.strip():
        return []

    # Clean whitespace and split on sentence endings (. ! ?) followed by whitespace
    raw_sentences = re.split(r"(?<=[.!?])\s+", abstract.strip())
    sentences: List[AbstractSentence] = []

    for idx, raw in enumerate(raw_sentences):
        cleaned = raw.strip()
        if cleaned:
            sentences.append(AbstractSentence(sentence_id=idx, text=cleaned))

    # Re-index to ensure contiguous 0-indexed integers
    for idx, s in enumerate(sentences):
        s.sentence_id = idx

    return sentences


class StructuredExtractor:
    """
    Extracts structured scientific attributes from paper abstracts with sentence-level provenance.
    """

    def __init__(
        self,
        llm_provider: Optional[BaseLLMProvider] = None,
        model_name: Optional[str] = None,
    ) -> None:
        self.model_name = model_name or settings.CHEAP_LLM_MODEL
        self.llm_provider = llm_provider or LLMProviderFactory.get_provider(self.model_name)

    def extract_paper(
        self,
        paper_doi: str,
        title: str,
        abstract: Optional[str] = None,
        public_paper_ref: str = "P1",
    ) -> PaperExtraction:
        """
        Extracts structured attributes from a single paper's abstract.
        """
        sentences = tokenize_abstract(abstract or "")

        # Edge case: Empty or missing abstract
        if not sentences:
            logger.warning(f"Paper '{paper_doi}' ({public_paper_ref}) has empty/null abstract. Returning LOW confidence empty extraction.")
            return PaperExtraction(
                paper_doi=paper_doi,
                public_paper_ref=public_paper_ref,
                method=None,
                method_sentence_id=None,
                approach_type=None,
                approach_type_sentence_id=None,
                dataset=None,
                dataset_sentence_id=None,
                metric=None,
                metric_sentence_id=None,
                contribution=None,
                contribution_sentence_id=None,
                results=[],
                extraction_confidence="LOW",
            )

        # Build sentence index prompt
        formatted_sentences = "\n".join(
            [f"[Sentence {s.sentence_id}] {s.text}" for s in sentences]
        )

        system_prompt = load_prompt("synthesis/structured_extraction_system.txt")
        user_prompt_template = load_prompt("synthesis/structured_extraction_user.txt")

        user_prompt = user_prompt_template.format(
            paper_doi=paper_doi,
            public_paper_ref=public_paper_ref,
            title=title,
            formatted_sentences=formatted_sentences,
        )


        try:
            llm_output: PaperExtractionLLMOutput = self.llm_provider.generate_structured_output(
                prompt=user_prompt,
                response_schema=PaperExtractionLLMOutput,
                system_prompt=system_prompt,
                temperature=0.0,
            )
        except Exception as exc:
            logger.error(f"Structured extraction LLM call failed for DOI '{paper_doi}': {exc}")
            raise ExtractionError(f"Structured extraction failed for paper '{paper_doi}': {str(exc)}") from exc

        # Validate sentence_id provenance and range checks
        validated_data = self._validate_provenance(
            llm_output=llm_output,
            sentence_count=len(sentences),
            paper_doi=paper_doi,
        )

        # Compute extraction confidence (LOW if >= 3 of 5 scalar fields are None)
        null_scalar_count = sum(
            1 for field in ["method", "approach_type", "dataset", "metric", "contribution"]
            if validated_data.get(field) is None
        )
        extraction_confidence = "LOW" if null_scalar_count >= 3 else "HIGH"

        return PaperExtraction(
            paper_doi=paper_doi,
            public_paper_ref=public_paper_ref,
            extraction_confidence=extraction_confidence,
            **validated_data,
        )

    def extract_paper_cluster_conditioned(
        self,
        paper_doi: str,
        title: str,
        abstract: Optional[str] = None,
        public_paper_ref: str = "P1",
        cluster_fields: Optional[List[str]] = None,
    ) -> PaperExtraction:
        """
        Extracts scientific attributes tailored to cluster_fields with sentence provenance.
        """
        if not cluster_fields:
            return self.extract_paper(paper_doi, title, abstract, public_paper_ref)

        sentences = tokenize_abstract(abstract or "")
        if not sentences:
            logger.warning(f"Paper '{paper_doi}' ({public_paper_ref}) has empty/null abstract. Returning LOW confidence empty extraction.")
            return PaperExtraction(
                paper_doi=paper_doi,
                public_paper_ref=public_paper_ref,
                extraction_confidence="LOW",
            )

        formatted_sentences = "\n".join(
            [f"[Sentence {s.sentence_id}] {s.text}" for s in sentences]
        )

        system_prompt_template = load_prompt("synthesis/cluster_conditioned_extraction_system.txt")
        user_prompt_template = load_prompt("synthesis/cluster_conditioned_extraction_user.txt")

        target_fields_str = ", ".join(cluster_fields)
        system_prompt = system_prompt_template.format(target_fields=target_fields_str)
        user_prompt = user_prompt_template.format(
            paper_doi=paper_doi,
            public_paper_ref=public_paper_ref,
            title=title,
            formatted_sentences=formatted_sentences,
            target_fields=target_fields_str,
        )

        try:
            raw_response = self.llm_provider.complete(
                prompt=user_prompt,
                system_prompt=system_prompt,
                temperature=0.0,
            )
            extracted_json = self._parse_json_response(raw_response)
        except Exception as exc:
            logger.warning(f"Cluster-conditioned extraction failed for paper '{paper_doi}': {exc}. Falling back to standard extraction.")
            return self.extract_paper(paper_doi, title, abstract, public_paper_ref)

        dynamic_fields: Dict[str, Optional[str]] = {}
        dynamic_sentence_ids: Dict[str, Optional[int]] = {}
        null_count = 0

        for field in cluster_fields:
            raw_val = extracted_json.get(field)
            val = None
            sent_id = None

            if isinstance(raw_val, dict):
                val = raw_val.get("value")
                sent_id = raw_val.get("sentence_id")
            elif isinstance(raw_val, (str, int, float)):
                val = str(raw_val)
                sent_id = extracted_json.get(f"{field}_sentence_id")

            if val is not None and sent_id is not None:
                try:
                    sent_id_int = int(sent_id)
                    if 0 <= sent_id_int < len(sentences):
                        dynamic_fields[field] = str(val)
                        dynamic_sentence_ids[field] = sent_id_int
                    else:
                        dynamic_fields[field] = None
                        dynamic_sentence_ids[field] = None
                        null_count += 1
                except (ValueError, TypeError):
                    dynamic_fields[field] = None
                    dynamic_sentence_ids[field] = None
                    null_count += 1
            else:
                dynamic_fields[field] = None
                dynamic_sentence_ids[field] = None
                null_count += 1

        confidence = "LOW" if null_count >= 3 or null_count >= len(cluster_fields) else "HIGH"

        generic_kwargs: Dict[str, Any] = {}
        for std_field in ["method", "approach_type", "dataset", "metric", "contribution"]:
            if std_field in dynamic_fields:
                generic_kwargs[std_field] = dynamic_fields[std_field]
                generic_kwargs[f"{std_field}_sentence_id"] = dynamic_sentence_ids.get(std_field)

        return PaperExtraction(
            paper_doi=paper_doi,
            public_paper_ref=public_paper_ref,
            extraction_confidence=confidence,
            dynamic_fields=dynamic_fields,
            dynamic_field_sentence_ids=dynamic_sentence_ids,
            **generic_kwargs,
        )

    def extract_cluster_batch(
        self,
        cluster: Any,  # ExtractionCluster
        papers_map: Dict[str, PaperInputSchema],
        fallback_threshold: float = 0.5,
    ) -> Tuple[List[PaperExtraction], bool]:
        """
        Executes Phase B extraction for a cluster.
        Includes Heterogeneity Safeguard: if >= 50% extractions are LOW confidence,
        falls back to generic schema for the cluster.
        """
        extractions: List[PaperExtraction] = []
        cluster_fields = getattr(cluster, "cluster_fields", []) or []

        for member in cluster.members:
            paper = papers_map.get(member.paper_doi)
            ref = member.public_paper_ref or "P1"

            if not paper or not paper.abstract or not paper.abstract.strip():
                extractions.append(
                    PaperExtraction(
                        paper_doi=member.paper_doi,
                        public_paper_ref=ref,
                        extraction_confidence="LOW",
                    )
                )
                continue

            if cluster_fields and getattr(cluster, "schema_used", "") == "cluster_conditioned":
                ext = self.extract_paper_cluster_conditioned(
                    paper_doi=paper.paper_doi,
                    title=paper.title,
                    abstract=paper.abstract,
                    public_paper_ref=ref,
                    cluster_fields=cluster_fields,
                )
            else:
                ext = self.extract_paper(
                    paper_doi=paper.paper_doi,
                    title=paper.title,
                    abstract=paper.abstract,
                    public_paper_ref=ref,
                )
            extractions.append(ext)

        # Heterogeneity Safeguard Check
        total = len(extractions)
        low_count = sum(1 for e in extractions if e.extraction_confidence == "LOW")
        ratio = (low_count / total) if total > 0 else 0.0

        if ratio >= fallback_threshold and cluster_fields and getattr(cluster, "schema_used", "") == "cluster_conditioned":
            logger.warning(
                f"Heterogeneity Safeguard triggered for cluster '{cluster.cluster_label}' "
                f"({low_count}/{total} LOW confidence extractions >= {fallback_threshold:.0%}). "
                f"Falling back to generic schema for this cluster."
            )
            cluster.schema_used = "generic"
            fallback_extractions: List[PaperExtraction] = []
            for member in cluster.members:
                paper = papers_map.get(member.paper_doi)
                ref = member.public_paper_ref or "P1"
                if not paper or not paper.abstract or not paper.abstract.strip():
                    fallback_extractions.append(
                        PaperExtraction(
                            paper_doi=member.paper_doi,
                            public_paper_ref=ref,
                            extraction_confidence="LOW",
                        )
                    )
                    continue
                ext = self.extract_paper(
                    paper_doi=paper.paper_doi,
                    title=paper.title,
                    abstract=paper.abstract,
                    public_paper_ref=ref,
                )
                fallback_extractions.append(ext)

            return fallback_extractions, True

        return extractions, False

    def _parse_json_response(self, text: str) -> Dict[str, Any]:
        """
        Parses JSON object from LLM text response.
        """
        import json
        cleaned = text.strip()
        if "```json" in cleaned:
            cleaned = cleaned.split("```json")[1].split("```")[0].strip()
        elif "```" in cleaned:
            cleaned = cleaned.split("```")[1].split("```")[0].strip()
        try:
            return json.loads(cleaned)
        except Exception:
            return {}

    def extract_batch(
        self, papers: List[PaperInputSchema]
    ) -> StructuredExtractionResponse:
        """
        Executes sequential structured extraction for a list of papers.
        """
        extractions: List[PaperExtraction] = []
        excluded_papers: List[Dict[str, Any]] = []

        for idx, paper in enumerate(papers):
            ref = paper.public_paper_ref or f"P{idx + 1}"
            if not paper.abstract or not paper.abstract.strip():
                excluded_papers.append({
                    "paper_doi": paper.paper_doi,
                    "public_paper_ref": ref,
                    "title": paper.title,
                    "reason": "Missing or empty abstract",
                })
                # Still generate empty LOW confidence extraction row
                extractions.append(
                    PaperExtraction(
                        paper_doi=paper.paper_doi,
                        public_paper_ref=ref,
                        extraction_confidence="LOW",
                    )
                )
                continue

            extraction = self.extract_paper(
                paper_doi=paper.paper_doi,
                title=paper.title,
                abstract=paper.abstract,
                public_paper_ref=ref,
            )
            extractions.append(extraction)

        warning_data = None
        if excluded_papers:
            warning_data = {
                "excluded_paper_count": len(excluded_papers),
                "message": f"{len(excluded_papers)} paper(s) lacked abstract text and were extracted with LOW confidence defaults.",
            }

        return StructuredExtractionResponse(
            extractions=extractions,
            excluded_papers=excluded_papers,
            warning_data=warning_data,
        )

    def _validate_provenance(
        self,
        llm_output: PaperExtractionLLMOutput,
        sentence_count: int,
        paper_doi: str,
    ) -> Dict[str, Any]:
        """
        Validates provenance and range checks on sentence IDs returned by LLM.
        """

        data = llm_output.model_dump()
        scalar_pairs = [
            ("method", "method_sentence_id"),
            ("approach_type", "approach_type_sentence_id"),
            ("dataset", "dataset_sentence_id"),
            ("metric", "metric_sentence_id"),
            ("contribution", "contribution_sentence_id"),
        ]

        for val_field, id_field in scalar_pairs:
            val = data.get(val_field)
            sent_id = data.get(id_field)

            if val is not None:
                # Rule: Non-null field without sentence_id is an invariant violation
                if sent_id is None:
                    raise ExtractionProvenanceError(
                        f"Field '{val_field}' extracted as '{val}' for paper '{paper_doi}' but lacks required sentence_id provenance."
                    )

                # Range check: If sent_id is out of bounds, downgrade to None with warning
                if sent_id < 0 or sent_id >= sentence_count:
                    logger.warning(
                        f"Sentence ID {sent_id} out of bounds (0..{sentence_count-1}) for field '{val_field}' in paper '{paper_doi}'. Resetting field to None."
                    )
                    data[val_field] = None
                    data[id_field] = None
            else:
                # If val is None, set sentence_id to None
                data[id_field] = None

        # Validate results array sentence_ids
        valid_results: List[PaperExtractionResult] = []
        for res in llm_output.results:
            if 0 <= res.sentence_id < sentence_count:
                valid_results.append(res)
            else:
                logger.warning(
                    f"Result item '{res.metric_name}' has out-of-bounds sentence_id {res.sentence_id} in paper '{paper_doi}'. Dropping result item."
                )

        data["results"] = valid_results
        return data
