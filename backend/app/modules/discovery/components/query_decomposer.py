import logging
from typing import List, Optional
from pydantic import BaseModel, Field

from app.config import settings
from app.core.exceptions import QueryDecompositionError
from app.infrastructure.llm.prompts.discovery_prompts import (
    QUERY_DECOMPOSITION_SYSTEM_PROMPT,
    QUERY_DECOMPOSITION_USER_PROMPT,
)
from app.infrastructure.llm.provider import BaseLLMProvider, LLMProviderFactory

logger = logging.getLogger(__name__)


class QueryDecompositionOutput(BaseModel):
    """Structured Pydantic output schema for query decomposition."""

    sub_queries: List[str] = Field(
        ...,
        min_length=1,
        description="List of 1 to 3 derived scientific search sub-queries.",
    )
    rationale: Optional[str] = Field(
        default=None,
        description="Brief explanation of the decomposition rationale.",
    )


class QueryDecomposer:
    """
    Decomposes an English research question into up to 3 sub-queries using
    an LLM provider (e.g., GPT-5 mini / GPT-4o mini) with structured JSON mode
    and few-shot prompt engineering (temperature=0.0).
    """

    def __init__(
        self,
        llm_provider: Optional[BaseLLMProvider] = None,
        model_name: Optional[str] = None,
    ) -> None:
        target_model = model_name or getattr(settings, "CHEAP_LLM_MODEL", "openai/gpt-4o-mini")
        self.provider = llm_provider or LLMProviderFactory.get_provider(target_model)

    def decompose(self, research_question: str) -> List[str]:
        """
        Decompose a research question into derived search query strings (max 3)
        using LLM structured output. Raises QueryDecompositionError if LLM fails.

        :param research_question: Original research question string.
        :return: List of 1 to 3 sub-query strings.
        """
        clean_question = " ".join((research_question or "").split()).strip()
        if not clean_question:
            return []

        user_prompt = QUERY_DECOMPOSITION_USER_PROMPT.format(research_question=clean_question)

        try:
            output: QueryDecompositionOutput = self.provider.generate_structured_output(
                prompt=user_prompt,
                response_schema=QueryDecompositionOutput,
                system_prompt=QUERY_DECOMPOSITION_SYSTEM_PROMPT,
                temperature=0.0,
            )
        except Exception as exc:
            logger.error(f"[query_decomposer] LLM decomposition failed: {exc}")
            raise QueryDecompositionError(
                message=f"Query decomposition failed during LLM execution: {exc}"
            ) from exc

        if not output or not output.sub_queries:
            raise QueryDecompositionError(
                message="Query decomposition LLM returned an empty sub_queries list."
            )

        cleaned_queries = [
            " ".join(q.split()).strip() for q in output.sub_queries if q and q.strip()
        ]
        if not cleaned_queries:
            raise QueryDecompositionError(
                message="Query decomposition produced no non-empty query strings."
            )

        logger.info(f"LLM decomposed question into {len(cleaned_queries)} query(ies). Rationale: {output.rationale}")
        print(f"[query_decomposer] LLM ({getattr(self.provider, 'model_name', 'default')}) decomposed queries: {cleaned_queries}")
        return cleaned_queries[:3]
