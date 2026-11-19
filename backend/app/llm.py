"""Access to the language model.

- `KeyManager` rotates API keys when one is exhausted or rate limited.
- `complete_text` is the single call used by every plain-prompt step (P2 naming, P3 edges, P4 writer, P1b, P5).
- `dspy_context` configures DSPy, which only the search planner of P0 uses.
- `parse_json_payload` turns a model answer into a validated Pydantic object: it strips code fences, takes the outermost
  JSON span, falls back to the last block, then to a repair of broken JSON (CLAUDE.md, invariant "JSON from LLM").
"""
from __future__ import annotations

import json
import logging
import os
import threading
from contextlib import AbstractContextManager
from typing import Any, Optional

try:
    import numpy  # Must be imported before dspy to prevent lazy_import circular dependency
    import dspy
except ImportError:
    dspy = None  # type: ignore[assignment]
from pydantic import BaseModel, ValidationError

from app.config import Settings

logger = logging.getLogger(__name__)


PROVIDER_ENV_MAP = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "claude": "ANTHROPIC_API_KEY",
    "groq": "GROQ_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}

PROVIDER_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}


class KeyManager:
    """Thread-safe manager for multiple API keys with failover on quota / rate limit."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._current_index: int = 0
        self._exhausted_keys: set[str] = set()

    def get_active_key(self, api_keys: list[str]) -> Optional[str]:
        if not api_keys:
            return None
        with self._lock:
            for offset in range(len(api_keys)):
                idx = (self._current_index + offset) % len(api_keys)
                candidate = api_keys[idx]
                if candidate not in self._exhausted_keys:
                    self._current_index = idx
                    return candidate
            return api_keys[self._current_index % len(api_keys)]

    def mark_key_exhausted_and_switch(
        self, failed_key: str, api_keys: list[str], reason: str = ""
    ) -> Optional[str]:
        """Mark `failed_key` as exhausted and return the next key that is not, or None when none is left."""
        with self._lock:
            if failed_key:
                self._exhausted_keys.add(failed_key)
            for offset in range(1, len(api_keys) + 1):
                idx = (self._current_index + offset) % len(api_keys)
                candidate = api_keys[idx]
                if candidate not in self._exhausted_keys:
                    old_idx = self._current_index
                    self._current_index = idx
                    logger.warning(
                        "[KeyManager] API Key #%d hit quota limit (%s). Switched to backup API Key #%d.",
                        old_idx + 1,
                        reason,
                        idx + 1,
                    )
                    return candidate
            logger.error("[KeyManager] All configured API keys (%d) have been exhausted!", len(api_keys))
            return None

    def reset(self) -> None:
        with self._lock:
            self._current_index = 0
            self._exhausted_keys.clear()


key_manager = KeyManager()


def _is_quota_or_rate_limit_error(exc: Exception) -> bool:
    """Check if an exception is an OpenAI / LiteLLM quota or rate-limit error (e.g. HTTP 429, insufficient_quota)."""
    status_code = getattr(exc, "status_code", None) or getattr(exc, "http_status", None)
    if status_code == 429:
        return True

    code = getattr(exc, "code", None)
    if code in {"insufficient_quota", "rate_limit_exceeded", "billing_hard_limit_reached"}:
        return True

    msg = str(exc).lower()
    quota_keywords = [
        "insufficient_quota",
        "exceeded your current quota",
        "billing_hard_limit_reached",
        "quota",
        "rate limit",
        "ratelimit",
        "429",
    ]
    return any(kw in msg for kw in quota_keywords)


def _normalized_provider(provider: str) -> str:
    provider = provider.strip().lower()
    return "anthropic" if provider == "claude" else provider


def resolve_model_string(settings: Settings) -> str:
    model = settings.llm_model.strip()
    provider = _normalized_provider(settings.llm_provider)
    if "/" in model:
        return model
    return f"{provider}/{model}"


def configure_dspy(settings: Settings) -> None:
    if dspy is None:
        raise RuntimeError("dspy is not installed. Install dspy-ai to use DSPy LM features.")
    lm = _build_lm(settings)
    dspy.settings.configure(lm=lm)


def _build_lm(settings: Settings, override_api_key: Optional[str] = None) -> Any:
    """Build the DSPy language model of the provider in `settings`, with the active API key or `override_api_key`."""
    if dspy is None:
        raise RuntimeError("dspy is not installed. Install dspy-ai to use DSPy LM features.")
    provider = _normalized_provider(settings.llm_provider)
    api_keys = settings.api_keys
    api_key = override_api_key or (key_manager.get_active_key(api_keys) if api_keys else settings.llm_api_key)

    env_var = PROVIDER_ENV_MAP.get(provider)
    if env_var and api_key and not os.getenv(env_var):
        os.environ[env_var] = api_key

    if not api_key and env_var and not os.getenv(env_var):
        raise RuntimeError(
            f"Missing API key for provider '{provider}'. Set {env_var} or LLM_API_KEY in backend/.env."
        )

    kwargs: dict[str, Any] = {
        "model": resolve_model_string(settings),
        "temperature": settings.llm_temperature,
        "cache": False,
    }
    if api_key:
        kwargs["api_key"] = api_key

    base_url = settings.llm_base_url or PROVIDER_BASE_URLS.get(provider)
    if base_url:
        kwargs["api_base"] = base_url

    return dspy.LM(**kwargs)


def dspy_context(settings: Settings) -> AbstractContextManager:
    return dspy.context(lm=_build_lm(settings))


def complete_text(settings: Settings, prompt: str) -> str:
    """One plain-prompt completion for the non-DSPy LLM steps (DEC-ARCH-25); the caller parses the answer.
    When multiple API keys are configured, automatically switches to the backup key and retries on quota errors."""
    api_keys = settings.api_keys
    if len(api_keys) <= 1:
        outputs = _build_lm(settings)(prompt)
        return outputs[0] if isinstance(outputs, list) else str(outputs)

    attempts = 0
    max_attempts = len(api_keys)
    while attempts < max_attempts:
        active_key = key_manager.get_active_key(api_keys)
        lm = _build_lm(settings, override_api_key=active_key)
        try:
            outputs = lm(prompt)
            return outputs[0] if isinstance(outputs, list) else str(outputs)
        except Exception as exc:
            if _is_quota_or_rate_limit_error(exc):
                next_key = key_manager.mark_key_exhausted_and_switch(
                    failed_key=active_key or "",
                    api_keys=api_keys,
                    reason=str(exc),
                )
                if next_key is not None and next_key != active_key:
                    logger.warning(
                        "[LLM] Quota limit reached on current key. Retrying prompt immediately with backup key..."
                    )
                    if dspy is not None:
                        try:
                            dspy.settings.configure(lm=_build_lm(settings, override_api_key=next_key))
                        except Exception:
                            pass
                    attempts += 1
                    continue
            raise

    outputs = _build_lm(settings)(prompt)
    return outputs[0] if isinstance(outputs, list) else str(outputs)


def llm_usage_mark() -> int:
    """Position in DSPy's global call history; pair with `llm_usage_since`. Every LM call (DSPy modules and
    `complete_text`) is recorded there. The history keeps 10,000 entries, so a mark is exact only while a run makes
    fewer calls than that."""
    if dspy is None:
        return 0
    from dspy.clients.base_lm import GLOBAL_HISTORY

    return len(GLOBAL_HISTORY)


def llm_usage_since(mark: int) -> dict[str, float]:
    """Calls, prompt and completion tokens and cost (USD, when the provider reports it) since `mark`."""
    totals = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}
    if dspy is None:
        return totals
    from dspy.clients.base_lm import GLOBAL_HISTORY

    for entry in list(GLOBAL_HISTORY)[mark:]:
        # DSPy records a history entry as a dict (legacy LM contract) or as an object with `usage` and `cost`.
        usage = (entry.get("usage") if isinstance(entry, dict) else getattr(entry, "usage", None)) or {}
        cost = (entry.get("cost") if isinstance(entry, dict) else getattr(entry, "cost", None)) or 0.0
        totals["calls"] += 1
        totals["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
        totals["completion_tokens"] += int(usage.get("completion_tokens") or 0)
        totals["cost"] += float(cost)
    return totals


def _last_valid_block(text: str, schema: type[BaseModel]) -> Optional[BaseModel]:
    """Answers that write an analysis before the JSON may hold brackets in the analysis ("[1, 3]"), so the span from the
    first bracket to the last is not JSON. Decode strictly from every opening bracket, keep the blocks that validate
    against the schema, drop those nested in another valid block and return the last one (the answer follows the analysis).
    Returns None when no block validates, so the repair path below still handles malformed single blocks."""
    decoder = json.JSONDecoder(strict=False)
    blocks: list[tuple[int, int, BaseModel]] = []
    for index, char in enumerate(text):
        if char not in "[{":
            continue
        try:
            value, stop = decoder.raw_decode(text, index)
            blocks.append((index, stop, schema.model_validate(value)))
        except (ValueError, ValidationError):
            continue
    last_close = max(text.rfind("]"), text.rfind("}")) + 1
    outer = [b for b in blocks if b[1] == last_close and not any(o[0] < b[0] and b[1] <= o[1] for o in blocks)]
    return outer[0][2] if outer else None  # only a block that ends the answer: a valid inner object of a broken outer block is not it


def parse_json_payload(raw_text: str, schema: type[BaseModel]) -> BaseModel:
    """Parse a model answer into `schema` or raise `ValueError`.

    Models often wrap JSON in prose or code fences, so the answer is read in this order: (1) strip a fenced block; (2) take
    the span from the first `{` or `[` (whichever opens first) to the last matching closer and parse it strictly; (3) if that
    span is not JSON, which happens when an analysis with brackets precedes the answer, take the last valid block that ends the
    answer (`_last_valid_block`); (4) otherwise repair the text with `json_repair`, then with a regex clean-up of stray
    backslashes and trailing commas. The result is always validated against `schema`; nothing else is trusted from the answer.
    """
    import re

    try:
        import json_repair
    except ImportError:
        json_repair = None

    text = raw_text.strip()
    if "```" in text:
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
        if match:
            text = match.group(1).strip()

    # Whichever of `{` and `[` opens first decides whether the answer is an object or a list.
    start_brace = text.find("{")
    start_bracket = text.find("[")

    if start_brace != -1 and (start_bracket == -1 or start_brace < start_bracket):
        start = start_brace
        end = text.rfind("}")
    elif start_bracket != -1:
        start = start_bracket
        end = text.rfind("]")
    else:
        raise ValueError(f"Model output did not contain JSON: {raw_text}")

    if end == -1 or end < start:
        raise ValueError(f"Model output did not contain JSON: {raw_text}")

    json_str = text[start : end + 1]

    payload = None
    try:
        payload = json.loads(json_str, strict=False)
    except Exception:
        # The span was not JSON: try the last block that ends the answer before any repair that could change the content.
        recovered = _last_valid_block(text, schema)
        if recovered is not None:
            return recovered
        if json_repair is not None:
            try:
                payload = json_repair.loads(json_str)
            except Exception:
                payload = None

        if payload is None:
            # Last resort: double every backslash that is not a valid JSON escape and drop trailing commas.
            cleaned = re.sub(r'\\(?![/"\\bfnrt]|u[0-9a-fA-F]{4})', r'\\\\', json_str)
            cleaned = re.sub(r",\s*}", "}", cleaned)
            cleaned = re.sub(r",\s*]", "]", cleaned)
            payload = json.loads(cleaned, strict=False)

    try:
        return schema.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"Model output failed schema validation: {exc}") from exc
