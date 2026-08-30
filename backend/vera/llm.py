from __future__ import annotations

import json
import logging
import os
import re
from contextlib import AbstractContextManager
from typing import Any, Dict, List, Optional, Type, TypeVar

import dspy
import litellm
from pydantic import BaseModel, ValidationError

from vera.config import Settings, settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

PROVIDER_ENV_MAP = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "claude": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}

PROVIDER_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}


def _clean_key(val: Optional[str]) -> Optional[str]:
    """Return clean API key string or None if empty/placeholder."""
    if not val:
        return None
    val = val.strip()
    if (
        not val
        or val.startswith("your_")
        or "placeholder" in val.lower()
        or val.endswith("_here")
    ):
        return None
    return val


def _normalized_provider(provider: str) -> str:
    provider = provider.strip().lower()
    return "anthropic" if provider == "claude" else provider


def _sync_env_keys(settings_obj: Optional[Settings] = None) -> None:
    """Synchronize settings API keys to os.environ so LiteLLM and third-party tools can access them."""
    cfg = settings_obj or settings
    for provider, env_var in PROVIDER_ENV_MAP.items():
        key = _clean_key(getattr(cfg, env_var, None))
        if key and not os.getenv(env_var):
            os.environ[env_var] = key
    if cfg.SEMANTIC_SCHOLAR_API_KEY and not os.getenv("SEMANTIC_SCHOLAR_API_KEY"):
        os.environ["SEMANTIC_SCHOLAR_API_KEY"] = cfg.SEMANTIC_SCHOLAR_API_KEY


# Initial sync on module import
_sync_env_keys()


def resolve_model_string(settings_obj: Settings) -> str:
    model = settings_obj.LLM_MODEL.strip()
    provider = _normalized_provider(settings_obj.LLM_PROVIDER)
    if "/" in model:
        return model
    return f"{provider}/{model}"


def _build_lm(settings_obj: Settings) -> dspy.LM:
    provider = _normalized_provider(settings_obj.LLM_PROVIDER)
    openai_key = _clean_key(settings_obj.OPENAI_API_KEY)
    gemini_key = _clean_key(settings_obj.GEMINI_API_KEY)
    anthropic_key = _clean_key(settings_obj.ANTHROPIC_API_KEY)
    explicit_key = _clean_key(settings_obj.LLM_API_KEY)

    # Auto-detect provider if default is openai but only gemini or anthropic key was supplied
    if provider == "openai" and not openai_key and not explicit_key:
        if gemini_key:
            provider = "gemini"
            settings_obj = settings_obj.model_copy(
                update={
                    "LLM_PROVIDER": "gemini",
                    "LLM_MODEL": (
                        "gemini/gemini-2.5-flash"
                        if settings_obj.LLM_MODEL == "gpt-4o-mini"
                        else settings_obj.LLM_MODEL
                    ),
                }
            )
        elif anthropic_key:
            provider = "anthropic"
            settings_obj = settings_obj.model_copy(
                update={
                    "LLM_PROVIDER": "anthropic",
                    "LLM_MODEL": (
                        "claude-3-5-sonnet-20241022"
                        if settings_obj.LLM_MODEL == "gpt-4o-mini"
                        else settings_obj.LLM_MODEL
                    ),
                }
            )

    api_key = explicit_key
    if not api_key:
        if provider == "openai":
            api_key = openai_key
        elif provider == "anthropic":
            api_key = anthropic_key
        elif provider == "gemini":
            api_key = gemini_key

    env_var = PROVIDER_ENV_MAP.get(provider)
    if env_var and api_key and not os.getenv(env_var):
        os.environ[env_var] = api_key

    kwargs: dict[str, Any] = {
        "model": resolve_model_string(settings_obj),
        "temperature": settings_obj.LLM_TEMPERATURE,
        "cache": False,
    }
    if api_key:
        kwargs["api_key"] = api_key

    base_url = settings_obj.LLM_BASE_URL or PROVIDER_BASE_URLS.get(provider)
    if base_url:
        kwargs["api_base"] = base_url

    return dspy.LM(**kwargs)


def configure_dspy(settings_obj: Optional[Settings] = None) -> None:
    cfg = settings_obj or settings
    dspy.settings.configure(lm=_build_lm(cfg))


def dspy_context(settings_obj: Optional[Settings] = None) -> AbstractContextManager:
    cfg = settings_obj or settings
    return dspy.context(lm=_build_lm(cfg))


def parse_json_payload(raw_text: str, schema: Optional[Type[Any]] = None) -> Any:
    """
    Extract outermost JSON payload from model output and optionally validate against schema.
    """
    text = str(raw_text).strip()
    if "```json" in text:
        match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
        if match:
            text = match.group(1).strip()
    elif "```" in text:
        match = re.search(r"```\s*(.*?)\s*```", text, re.DOTALL)
        if match:
            text = match.group(1).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"Model output did not contain valid JSON object: {raw_text}")

    json_str = text[start : end + 1]
    try:
        payload = json.loads(json_str)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Failed to decode JSON payload: {exc}\nText: {json_str}"
        ) from exc

    if schema is None or schema is dict:
        return payload

    try:
        return schema.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"Model output failed schema validation: {exc}") from exc


class LLMClient:
    """
    Unified LLM Client providing synchronous and asynchronous generation
    with robust structured output parsing (for legacy/utility usage).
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
        _sync_env_keys()

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
    ) -> str:
        target_model = model or self.default_model
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Resolve explicit API key for target model
        api_key = _clean_key(settings.LLM_API_KEY)
        if not api_key:
            if "openai" in target_model or settings.LLM_PROVIDER == "openai":
                api_key = _clean_key(settings.OPENAI_API_KEY)
            elif "gemini" in target_model or settings.LLM_PROVIDER == "gemini":
                api_key = _clean_key(settings.GEMINI_API_KEY)
            elif (
                "claude" in target_model
                or "anthropic" in target_model
                or settings.LLM_PROVIDER == "anthropic"
            ):
                api_key = _clean_key(settings.ANTHROPIC_API_KEY)

        kwargs: Dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if api_key:
            kwargs["api_key"] = api_key

        base_url = settings.LLM_BASE_URL or PROVIDER_BASE_URLS.get(
            _normalized_provider(settings.LLM_PROVIDER)
        )
        if base_url:
            kwargs["api_base"] = base_url

        try:
            response = litellm.completion(**kwargs)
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
        target_model = model or self.default_model
        raw_text = self.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            model=target_model,
            temperature=temperature,
        )
        return self._parse_json(raw_text)

    @staticmethod
    def _parse_json(text: str) -> Dict[str, Any]:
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
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end != -1 and end > start:
                return json.loads(cleaned[start : end + 1])
            raise
