"""
Extensible LLM Provider layer supporting multiple models/vendors (GPT-4o-mini, GPT-5-mini, Claude, Gemini).
Provides structured JSON output generation via Pydantic schema enforcement.
"""
from abc import ABC, abstractmethod
import json
import logging
from typing import Any, Dict, Optional, Type, TypeVar
from pydantic import BaseModel

try:
    import litellm
except ImportError:
    litellm = None

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class BaseLLMProvider(ABC):
    """
    Abstract interface for LLM providers.
    Allows easy swapping between models (OpenAI, Anthropic, Gemini, etc.).
    """

    @abstractmethod
    def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        """Execute standard text completion."""
        pass

    @abstractmethod
    def generate_structured_output(
        self,
        prompt: str,
        response_schema: Type[T],
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> T:
        """Execute completion and enforce output matching response_schema Pydantic model."""
        pass


class LiteLLMProvider(BaseLLMProvider):
    """
    LiteLLM-backed provider supporting multi-vendor LLM routing and JSON mode output formatting.
    """

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        if litellm is None:
            raise RuntimeError("litellm package is not installed. Install litellm to use LiteLLMProvider.")

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = litellm.completion(
            model=self.model_name,
            messages=messages,
            temperature=temperature,
            **kwargs,
        )
        return response.choices[0].message.content or ""

    def generate_structured_output(
        self,
        prompt: str,
        response_schema: Type[T],
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> T:
        if litellm is None:
            raise RuntimeError("litellm package is not installed. Install litellm to use LiteLLMProvider.")
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Request json_object response_format where supported
        try:
            response = litellm.completion(
                model=self.model_name,
                messages=messages,
                temperature=temperature,
                response_format={"type": "json_object"},
                **kwargs,
            )
            raw_content = response.choices[0].message.content or "{}"
            parsed_json = json.loads(raw_content)
            return response_schema.model_validate(parsed_json)
        except Exception as exc:
            logger.warning(f"LiteLLM structured output parsing failed with json_object mode ({exc}); retrying direct completion...")
            # Fallback to standard completion and JSON parse
            raw_content = self.complete(prompt=prompt, system_prompt=system_prompt, temperature=temperature, **kwargs)
            # Strip markdown codeblocks if model wrapped output in ```json ... ```
            cleaned = raw_content.strip()
            if cleaned.startswith("```"):
                lines = cleaned.splitlines()
                if lines[0].startswith("```"):
                    lines = lines[1:]
                if lines and lines[-1].startswith("```"):
                    lines = lines[:-1]
                cleaned = "\n".join(lines).strip()

            parsed_json = json.loads(cleaned)
            return response_schema.model_validate(parsed_json)


class LLMProviderFactory:
    """
    Factory for resolving LLM providers dynamically by model identifier string.
    """

    _providers: Dict[str, BaseLLMProvider] = {}

    @classmethod
    def get_provider(cls, model_name: str) -> BaseLLMProvider:
        """
        Get or create a provider instance for the given model name.

        :param model_name: Model identifier (e.g. 'openai/gpt-4o-mini', 'openai/gpt-5-mini', 'anthropic/claude-3-5-sonnet').
        :return: BaseLLMProvider instance.
        """
        if model_name not in cls._providers:
            cls._providers[model_name] = LiteLLMProvider(model_name=model_name)
        return cls._providers[model_name]
