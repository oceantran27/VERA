"""
Helper functions to force structured JSON outputs from LLMs.
Uses JSON Schema formatting and validation.
"""
from typing import Type, TypeVar
from pydantic import BaseModel
from app.infrastructure.llm.llm_client import LLMClient

T = TypeVar("T", bound=BaseModel)


class StructuredOutputParser:
    """
    Enforces structured responses mapping to a Pydantic model.
    """
    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client

    def parse_completion(
        self,
        prompt: str,
        response_schema: Type[T],
        system_prompt: str = "",
        model: str = None
    ) -> T:
        """
        Requests LLM response matching response_schema and returns parsed instance.
        """
        # TODO: Implement LiteLLM json_schema parsing / instructor wrapper
        pass
