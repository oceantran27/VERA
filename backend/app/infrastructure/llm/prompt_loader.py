"""
Centralized prompt loader utility.
Loads text prompt templates from the `app/prompts/` directory with LRU caching.
"""
from functools import lru_cache
from pathlib import Path

from app.core.exceptions import ConfigurationError

# Base directory for prompt text files
PROMPTS_DIR = Path(__file__).resolve().parent.parent.parent / "prompts"


@lru_cache(maxsize=128)
def load_prompt(relative_path: str) -> str:
    """
    Load a prompt template string from a .txt file inside `app/prompts/`.

    :param relative_path: Path relative to `app/prompts/`, e.g. "discovery/query_decomposition_system.txt".
    :return: Content of the prompt file as a string.
    :raises ConfigurationError: If the prompt file is missing or unreadable.
    """
    prompt_file = PROMPTS_DIR / relative_path
    if not prompt_file.exists():
        raise ConfigurationError(
            message=f"Prompt file not found: '{relative_path}' at expected location '{prompt_file}'"
        )

    try:
        return prompt_file.read_text(encoding="utf-8").strip()
    except Exception as exc:
        raise ConfigurationError(
            message=f"Failed to read prompt file '{relative_path}': {exc}"
        ) from exc
