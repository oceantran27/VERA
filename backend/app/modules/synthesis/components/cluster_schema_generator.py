"""
Phase B: Cluster Schema Generator.
Generates cluster label (3-6 words) and cluster-conditioned dynamic extraction fields (3-6 field names)
in a single LLM call per cluster using representative paper titles and abstracts.
"""
import logging
from typing import List, Optional

from app.config import settings
from app.infrastructure.llm.prompt_loader import load_prompt
from app.infrastructure.llm.provider import BaseLLMProvider, LLMProviderFactory
from app.modules.synthesis.schemas import (
    ClusterConditionedSchema,
    PaperInputSchema,
)

logger = logging.getLogger(__name__)


class ClusterSchemaGenerator:
    """
    Generates cluster-conditioned extraction schema (label + dynamic fields) via LLM.
    """

    DEFAULT_FALLBACK_FIELDS = ["method", "approach_type", "dataset", "metric", "contribution"]

    def __init__(
        self,
        llm_provider: Optional[BaseLLMProvider] = None,
        model_name: Optional[str] = None,
    ) -> None:
        self.model_name = model_name or settings.CHEAP_LLM_MODEL
        self.llm_provider = llm_provider or LLMProviderFactory.get_provider(self.model_name)

    def generate_cluster_schema(
        self, rep_papers: List[PaperInputSchema]
    ) -> ClusterConditionedSchema:
        """
        Generates cluster label and cluster-conditioned field set via single LLM call.
        """
        if not rep_papers:
            return ClusterConditionedSchema(
                cluster_label="Ungrouped",
                cluster_fields=self.DEFAULT_FALLBACK_FIELDS,
            )

        rep_texts = "\n".join(
            [
                f"- [{p.public_paper_ref or 'P'}] Title: {p.title}\n  Abstract: {(p.abstract or 'N/A')[:300]}"
                for p in rep_papers
            ]
        )

        system_prompt = load_prompt("synthesis/cluster_schema_system.txt")
        user_prompt_template = load_prompt("synthesis/cluster_schema_user.txt")
        user_prompt = user_prompt_template.format(representative_texts=rep_texts)

        try:
            schema_output: ClusterConditionedSchema = self.llm_provider.generate_structured_output(
                prompt=user_prompt,
                response_schema=ClusterConditionedSchema,
                system_prompt=system_prompt,
                temperature=0.0,
            )

            cleaned_label = schema_output.cluster_label.strip('"\'` .')
            cleaned_fields = [
                f.strip().lower().replace(" ", "_")
                for f in schema_output.cluster_fields
                if f and f.strip().lower() != "limitation"
            ]

            if not cleaned_fields:
                cleaned_fields = self.DEFAULT_FALLBACK_FIELDS

            return ClusterConditionedSchema(
                cluster_label=cleaned_label if cleaned_label else "Methodological Cluster",
                cluster_fields=cleaned_fields,
            )
        except Exception as exc:
            logger.warning(f"LLM cluster schema generation failed ({exc}). Falling back to default generic schema.")
            return ClusterConditionedSchema(
                cluster_label="Methodological Cluster",
                cluster_fields=self.DEFAULT_FALLBACK_FIELDS,
            )
