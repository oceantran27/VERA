"""
Unified LLM Client using LiteLLM wrapper.
Supports multiple vendors (Claude, GPT-4, Gemini) under a single interface.
"""
from typing import Dict, Any, Optional
import litellm


class LLMClient:
    """
    Unified client for text completions and structured outputs.
    """
    def __init__(self, default_model: str):
        self.default_model = default_model

    def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.0,
        **kwargs
    ) -> str:
        """
        Send a completion request.
        """
        target_model = model or self.default_model
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = litellm.completion(
            model=target_model,
            messages=messages,
            temperature=temperature,
            **kwargs
        )
        return response.choices[0].message.content
