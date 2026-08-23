"""
LLM Client wrapper powered by LiteLLM.
Provides unified text completion and structured JSON/Pydantic generation.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Type, TypeVar

import litellm
from pydantic import BaseModel

from vera.config import settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMClient:
    """
    Unified LLM Client providing synchronous and asynchronous generation
    with robust structured output parsing.
    """

    def __init__(
        self,
        default_model: Optional[str] = None,
        cheap_model: Optional[str] = None,
        expensive_model: Optional[str] = None,
    ) -> None:
        self.default_model = default_model or settings.CHEAP_LLM_MODEL
        self.cheap_model = cheap_model or settings.CHEAP_LLM_MODEL
        self.expensive_model = expensive_model or settings.EXPENSIVE_LLM_MODEL

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Generate raw text response from the specified LLM.
        """
        target_model = model or self.default_model
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            response = litellm.completion(
                model=target_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            logger.error(f"LLM generation failed for model {target_model}: {e}")
            raise

    def generate_json(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        response_schema: Optional[Type[T]] = None,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Generate JSON response and parse into a dictionary or Pydantic model.
        """
        target_model = model or self.default_model
        raw_text = self.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            model=target_model,
            temperature=temperature,
        )
        return self._parse_json(raw_text)

    def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.0,
    ) -> T:
        """
        Generate structured output validated directly by a Pydantic model.
        """
        data = self.generate_json(
            prompt=prompt,
            system_prompt=system_prompt,
            model=model,
            temperature=temperature,
        )
        return response_model.model_validate(data)

    @staticmethod
    def _parse_json(text: str) -> Dict[str, Any]:
        """
        Extract and parse JSON from LLM output, stripping markdown formatting if present.
        """
        cleaned = text.strip()
        if "```json" in cleaned:
            match = re.search(r"```json\s*(.*?)\s*```", cleaned, re.DOTALL)
            if match:
                cleaned = match.group(1)
        elif "```" in cleaned:
            match = re.search(r"```\s*(.*?)\s*```", cleaned, re.DOTALL)
            if match:
                cleaned = match.group(1)

        cleaned = cleaned.strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            # Fallback: attempt to find first '{' and last '}'
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end != -1 and end > start:
                return json.loads(cleaned[start : end + 1])
            raise
