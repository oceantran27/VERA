"""Model steps of the query frame (DEC-ARCH-37): `Q` (aspects of the query, with the merge call above the cap) and `A`
(the aspect-evidence matrix). Plain prompts (DEC-ARCH-25), one JSON object validated with Pydantic, temperature 0, answers
cached by model + prompt version + prompt. Code checks every answer (`query_frame.py`); a step that has no valid answer
after `FRAME_ATTEMPTS` raises, and nothing is cut by position (an aspect count above the cap only warns)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, Optional, Type, TypeVar

from pydantic import BaseModel

from app.config import Settings
from app.llm import complete_text, parse_json_payload
from app.models import (
    AspectEvidence,
    AspectMatrixDraft,
    Paper,
    QueryFrame,
    QueryFrameDraft,
    SentenceUnit,
)
from app.services.query_frame import build_frame, build_matrix, frame_faults, matrix_faults, over_cap
from app.services.query_frame_prompts import (
    A_PROMPT_VERSION,
    Q_MERGE_PROMPT_VERSION,
    Q_PROMPT_VERSION,
    build_a_prompt,
    build_q_merge_prompt,
    build_q_prompt,
)

FRAME_ATTEMPTS = 2
FrameBuilder = Callable[[str, list[SentenceUnit], list[Paper], Settings], tuple[QueryFrame, list[AspectEvidence]]]

T = TypeVar("T", bound=BaseModel)


def _frame_settings(settings: Settings) -> Settings:
    return settings.model_copy(update={"llm_model": settings.outline_model or settings.llm_model, "llm_temperature": 0.0})


def _cache_key(version: str, model: str, prompt: str) -> str:
    return hashlib.sha1(f"frame-{version}|{model}|{prompt}".encode("utf-8")).hexdigest()


def _load_cached(path: Optional[str], key: str, schema: Type[T]) -> Optional[T]:
    if not path or not Path(path).exists():
        return None
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8")).get(key)
    except ValueError:
        return None
    return schema.model_validate(record["draft"]) if record else None


def _store_cached(path: Optional[str], key: str, model: str, version: str, draft: BaseModel) -> None:
    if not path:
        return
    target = Path(path)
    cache: dict = {}
    if target.exists():
        try:
            cache = json.loads(target.read_text(encoding="utf-8"))
        except ValueError:  # corrupt cache file: start a fresh one
            cache = {}
    cache[key] = {"model": model, "prompt_version": version, "draft": draft.model_dump()}
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)


def _correction(draft: BaseModel, faults: list[str]) -> str:
    previous = json.dumps(draft.model_dump(), ensure_ascii=False, indent=2)
    return f"### CORRECTION\nYour previous answer was:\n{previous}\nIt is faulty: {'; '.join(faults)}. Return the COMPLETE answer again as one JSON object."


def _ask(
    prompt: str,
    version: str,
    schema: Type[T],
    check: Callable[[T], list[str]],
    settings: Settings,
    cache_path: Optional[str],
    log: Optional[list[dict]],
    step: str,
) -> T:
    """Up to `FRAME_ATTEMPTS` answers; the second one is asked with the faults of the first listed. Only a checked answer is cached."""
    step_settings = _frame_settings(settings)
    correction: Optional[str] = None
    last: list[str] = []
    for _ in range(FRAME_ATTEMPTS):
        full = f"{prompt}\n{correction}\n" if correction else prompt
        key = _cache_key(version, step_settings.llm_model, full)
        draft = _load_cached(cache_path, key, schema)
        if draft is None:
            raw = complete_text(step_settings, full)
            if log is not None:
                log.append({"step": step, "version": version, "raw": raw})
            try:
                draft = parse_json_payload(raw, schema)
            except ValueError as exc:
                last = [f"the answer was not usable JSON: {exc}"]
                correction = f"### CORRECTION\nYour previous answer was not usable ({exc}). Return one JSON object only."
                continue
        last = check(draft)
        if last:
            correction = _correction(draft, last)
            continue
        _store_cached(cache_path, key, step_settings.llm_model, version, draft)
        return draft
    raise ValueError(f"{step}: no valid answer after {FRAME_ATTEMPTS} attempts ({'; '.join(last)})")


def extract_query_frame(question: str, settings: Settings, cache_path: Optional[str] = None, log: Optional[list[dict]] = None) -> QueryFrame:
    """`Q`: the aspects of the query. Above the cap one merge call joins dependent aspects; if that call fails the first answer
    is kept, and a count still above the cap only adds a warning (never a cut)."""
    draft = _ask(build_q_prompt(question), Q_PROMPT_VERSION, QueryFrameDraft, lambda d: frame_faults(d, question), settings, cache_path, log, "frame")
    version = Q_PROMPT_VERSION
    note: list[str] = []
    if over_cap(draft):
        aspects = [aspect.model_dump() for aspect in draft.aspects]
        try:
            draft = _ask(
                build_q_merge_prompt(question, aspects), Q_MERGE_PROMPT_VERSION, QueryFrameDraft,
                lambda d: frame_faults(d, question), settings, cache_path, log, "frame_merge",
            )
            version = f"{Q_PROMPT_VERSION}+{Q_MERGE_PROMPT_VERSION}"
        except ValueError as exc:
            note.append(f"Aspect merge failed ({exc}); the first answer is kept.")
    frame = build_frame(draft, question, prompt_version=version, model=_frame_settings(settings).llm_model)
    frame.warnings.extend(note)
    return frame


def build_aspect_matrix_step(
    frame: QueryFrame,
    units: list[SentenceUnit],
    papers: list[Paper],
    settings: Settings,
    cache_path: Optional[str] = None,
    log: Optional[list[dict]] = None,
) -> list[AspectEvidence]:
    """`A`: unit numbers 1..M follow the order of `units`; paper labels `R{i}` follow the order of `papers`."""
    labels = {paper.id: f"R{index}" for index, paper in enumerate(papers, start=1)}
    prompt = build_a_prompt([aspect.label for aspect in frame.aspects], units, labels)
    draft = _ask(prompt, A_PROMPT_VERSION, AspectMatrixDraft, lambda d: matrix_faults(d, frame, len(units)), settings, cache_path, log, "aspect_matrix")
    return build_matrix(draft, frame, units)


def frame_for_pipeline(question: str, units: list[SentenceUnit], papers: list[Paper], settings: Settings) -> tuple[QueryFrame, list[AspectEvidence]]:
    """Q then A, cached in `settings.frame_cache_path`."""
    frame = extract_query_frame(question, settings, settings.frame_cache_path)
    return frame, build_aspect_matrix_step(frame, units, papers, settings, settings.frame_cache_path)
