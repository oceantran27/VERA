"""Read and write the JSON cache files of the pipeline and the scripts.

A cache file is one JSON object: `{key: record}`. Each step builds its own key (a hash of model, prompt version and input)
and its own record; this module only does the file I/O. Writes go to a temporary file that replaces the target, so an
interrupted run never leaves a half-written cache.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional


def read_cache(path: Optional[str], tolerant: bool = False) -> dict:
    """The whole cache file as a dict; no path or a missing file gives an empty cache.

    A corrupt file raises `ValueError` so that the caller can report it (the rerank step turns it into a warning). With
    `tolerant=True` a corrupt file gives an empty cache instead, for steps that rewrite the file anyway.
    """
    if not path or not Path(path).exists():
        return {}
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError:
        if tolerant:
            return {}
        raise


def write_cache(path: str, cache: dict) -> None:
    """Write the whole cache file atomically (temporary file, then replace)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)
