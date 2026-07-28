import pytest
from app.core.exceptions import ConfigurationError
from app.infrastructure.llm.prompt_loader import load_prompt
from app.infrastructure.llm.prompts.discovery_prompts import (
    QUERY_DECOMPOSITION_SYSTEM_PROMPT,
    QUERY_DECOMPOSITION_USER_PROMPT,
    RELEVANCE_RANKING_PROMPT,
)
from app.infrastructure.llm.prompts.synthesis_prompts import (
    NARRATIVE_SYNTHESIS_PROMPT,
    STRUCTURED_EXTRACTION_PROMPT,
)
from app.infrastructure.llm.prompts.verification_prompts import (
    CLAIM_SEGMENTATION_PROMPT,
    ENTAILMENT_JUDGMENT_PROMPT,
    EXPLANATION_GENERATION_PROMPT,
)


def test_prompt_loader_loads_discovery_prompts():
    assert "expert scientific search query generator" in QUERY_DECOMPOSITION_SYSTEM_PROMPT
    assert "{research_question}" in QUERY_DECOMPOSITION_USER_PROMPT
    assert "{claim}" in RELEVANCE_RANKING_PROMPT


def test_prompt_loader_loads_synthesis_prompts():
    assert "{passage}" in STRUCTURED_EXTRACTION_PROMPT
    assert "{table}" in NARRATIVE_SYNTHESIS_PROMPT


def test_prompt_loader_loads_verification_prompts():
    assert "{text}" in CLAIM_SEGMENTATION_PROMPT
    assert "SUPPORT | REFUTE | NOT_ENOUGH_INFO" in ENTAILMENT_JUDGMENT_PROMPT
    assert "{verdict}" in EXPLANATION_GENERATION_PROMPT


def test_prompt_loader_raises_error_for_nonexistent_prompt():
    with pytest.raises(ConfigurationError) as exc_info:
        load_prompt("nonexistent/missing_prompt.txt")

    assert "Prompt file not found" in str(exc_info.value)
