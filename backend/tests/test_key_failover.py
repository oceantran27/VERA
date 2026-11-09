from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch

from app.config import Settings
from app.llm import (
    KeyManager,
    _is_quota_or_rate_limit_error,
    complete_text,
    key_manager,
)


def test_settings_api_keys_property():
    s_empty = Settings(LLM_API_KEY="")
    assert s_empty.api_keys == []

    s_single = Settings(LLM_API_KEY="sk-single")
    assert s_single.api_keys == ["sk-single"]

    s_multi = Settings(LLM_API_KEY="  sk-1 , sk-2,  sk-3  ")
    assert s_multi.api_keys == ["sk-1", "sk-2", "sk-3"]


def test_key_manager_switching_and_exhaustion():
    km = KeyManager()
    keys = ["key-A", "key-B"]

    # Initial active key is key-A
    assert km.get_active_key(keys) == "key-A"

    # Mark key-A exhausted
    next_key = km.mark_key_exhausted_and_switch("key-A", keys, reason="429 quota")
    assert next_key == "key-B"
    assert km.get_active_key(keys) == "key-B"

    # Subsequent call to get_active_key still returns key-B
    assert km.get_active_key(keys) == "key-B"

    # Mark key-B exhausted -> all keys exhausted
    next_key_2 = km.mark_key_exhausted_and_switch("key-B", keys, reason="insufficient_quota")
    assert next_key_2 is None

    # Reset restores key state
    km.reset()
    assert km.get_active_key(keys) == "key-A"


def test_is_quota_or_rate_limit_error():
    # 429 status code
    class Fake429(Exception):
        status_code = 429

    assert _is_quota_or_rate_limit_error(Fake429("Rate limit")) is True

    # Code = insufficient_quota
    class FakeQuotaCode(Exception):
        code = "insufficient_quota"

    assert _is_quota_or_rate_limit_error(FakeQuotaCode("Limit exceeded")) is True

    # Error message contains quota keyword
    assert _is_quota_or_rate_limit_error(Exception("You exceeded your current quota")) is True
    assert _is_quota_or_rate_limit_error(Exception("Error code: 429 insufficient_quota")) is True
    assert _is_quota_or_rate_limit_error(Exception("billing_hard_limit_reached")) is True

    # Unrelated error
    assert _is_quota_or_rate_limit_error(ValueError("Invalid JSON response")) is False
    assert _is_quota_or_rate_limit_error(Exception("Connection timeout")) is False


def test_complete_text_auto_retries_with_backup_key():
    key_manager.reset()
    settings = Settings(
        LLM_PROVIDER="openai",
        LLM_MODEL="gpt-4o-mini",
        LLM_API_KEY="sk-key-primary,sk-key-backup",
    )

    calls = []

    def fake_build_lm(s, override_api_key=None):
        def lm(prompt):
            calls.append((override_api_key, prompt))
            if override_api_key == "sk-key-primary":
                exc = Exception("insufficient_quota: Monthly limit reached")
                exc.status_code = 429
                raise exc
            return ["Success response from backup key"]

        return lm

    with patch("app.llm._build_lm", side_effect=fake_build_lm):
        output = complete_text(settings, "Generate related work")

    assert output == "Success response from backup key"
    assert len(calls) == 2
    assert calls[0][0] == "sk-key-primary"
    assert calls[1][0] == "sk-key-backup"

    # The active key should now remain backup key for subsequent calls
    assert key_manager.get_active_key(settings.api_keys) == "sk-key-backup"


def test_complete_text_raises_when_all_keys_exhausted():
    key_manager.reset()
    settings = Settings(
        LLM_PROVIDER="openai",
        LLM_MODEL="gpt-4o-mini",
        LLM_API_KEY="sk-key-1,sk-key-2",
    )

    calls = []

    def fake_build_lm(s, override_api_key=None):
        def lm(prompt):
            calls.append(override_api_key)
            exc = Exception("insufficient_quota")
            exc.status_code = 429
            raise exc

        return lm

    with patch("app.llm._build_lm", side_effect=fake_build_lm):
        with pytest.raises(Exception) as exc_info:
            complete_text(settings, "Test prompt")
        assert "insufficient_quota" in str(exc_info.value)

    assert len(calls) == 2
    assert calls == ["sk-key-1", "sk-key-2"]
