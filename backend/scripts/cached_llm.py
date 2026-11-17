"""One cached plain-prompt JSON call for the research scripts (nugget_eval.py, exam_eval.py).

The cache is keyed by model + prompt version + prompt text, like the pipeline steps (DEC-ARCH-25): a cached step repeats
exactly, a changed prompt or version starts a new comparison. Only answers that pass `check` are cached; an answer that
still fails after the attempts raises, so a run never continues on an unreadable or invalid answer.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, Optional, TypeVar

from pydantic import BaseModel

from app.config import Settings, get_settings
from app.llm import complete_text, parse_json_payload

T = TypeVar("T", bound=BaseModel)

AGENT_PREFIX = "agent:"  # a model name "agent:<who>" is answered outside this script (a person's agent), never by an API call


class AgentAnswerMissing(Exception):
    """The call belongs to an agent model and has no imported answer yet; `job` is what the agent has to answer."""

    def __init__(self, model: str, version: str, prompt: str, extra: Optional[dict]):
        super().__init__(f"no imported answer for {model} ({version})")
        self.job = {"id": cache_key(model, version, prompt), "model": model, "version": version, "prompt": prompt, "extra": extra or {}}


def script_settings(model: str = "") -> Settings:
    """Settings for a script call: temperature 0 and, when given, the model of the script instead of `LLM_MODEL`."""
    update: dict = {"llm_temperature": 0.0}
    if model:
        update["llm_model"] = model
    return get_settings().model_copy(update=update)


def cache_key(model: str, version: str, prompt: str) -> str:
    return hashlib.sha256(f"{model}\n{version}\n{prompt}".encode("utf-8")).hexdigest()


def _load(path: Optional[str]) -> dict:
    if not path or not Path(path).exists():
        return {}
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError:  # corrupt cache file: start a fresh one
        return {}


def call_json(
    settings: Settings,
    prompt: str,
    schema: type[T],
    version: str,
    cache_path: Optional[str] = None,
    attempts: int = 2,
    check: Optional[Callable[[T], Optional[str]]] = None,
    extra: Optional[dict] = None,
) -> tuple[T, bool]:
    """(validated answer, from_cache). `check(answer)` returns an error text, or None when the answer is valid."""
    key = cache_key(settings.llm_model, version, prompt)
    cache = _load(cache_path)
    if key in cache:
        return schema.model_validate(cache[key]["answer"]), True
    if settings.llm_model.startswith(AGENT_PREFIX):
        raise AgentAnswerMissing(settings.llm_model, version, prompt, extra)
    error = "no attempt"
    for _ in range(attempts):
        try:
            answer = parse_json_payload(complete_text(settings, prompt), schema)
        except Exception as exc:  # an unreadable answer is retried, then raised below
            error = f"unreadable answer: {exc}"
            continue
        problem = check(answer) if check else None
        if problem is None:
            if cache_path:
                cache[key] = {"model": settings.llm_model, "prompt_version": version, "answer": answer.model_dump()}
                target = Path(cache_path)
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix(".tmp")
                temporary.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
                temporary.replace(target)
            return answer, False
        error = problem
    raise ValueError(f"{version}: no valid answer after {attempts} attempts ({error})")


def write_jobs(jobs: list[dict], path: str) -> int:
    unique = {job["id"]: job for job in jobs}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(j, ensure_ascii=False) + "\n" for j in unique.values()), encoding="utf-8")
    return len(unique)


def import_answers(jobs_path: str, answers_path: str, cache_path: str, schema: type[T], make_check: Callable[[dict], Callable[[T], Optional[str]]]) -> dict:
    """Validate the answers an agent wrote (`{"id": job id, "answer": {...} or a JSON string}` per line) with the same checks as an
    API answer and store the valid ones in the cache, so the next run of the script finds them. Invalid or unknown answers are listed."""
    jobs = {}
    for line in Path(jobs_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            job = json.loads(line)
            jobs[job["id"]] = job
    cache, invalid, unknown, seen = _load(cache_path), [], [], set()
    for line in Path(answers_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        job = jobs.get(record.get("id"))
        if job is None:
            unknown.append(record.get("id"))
            continue
        try:
            raw = record["answer"]
            answer = schema.model_validate(raw) if isinstance(raw, dict) else parse_json_payload(raw, schema)
        except Exception as exc:
            invalid.append((job["id"], f"unreadable: {exc}"))
            continue
        problem = make_check(job)(answer)
        if problem:
            invalid.append((job["id"], problem))
            continue
        cache[job["id"]] = {"model": job["model"], "prompt_version": job["version"], "answer": answer.model_dump()}
        seen.add(job["id"])
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    Path(cache_path).write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"imported": len(seen), "invalid": invalid, "unknown": unknown, "still_missing": [i for i in jobs if i not in seen and i not in cache]}
