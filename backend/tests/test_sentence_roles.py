from __future__ import annotations

import json

from app.config import Settings
from app.models import RhetoricalType, SentenceUnit
from app.services import sentence_roles as roles_module
from app.services.sentence_roles import assign_roles


def _settings(tmp_path=None) -> Settings:
    cache = str(tmp_path / "roles.json") if tmp_path is not None else None
    return Settings(llm_api_key="test-key", roles_cache_path=cache)


def _unit(unit_id: str, sentence_id: int, text: str, fallback: bool = False) -> SentenceUnit:
    return SentenceUnit(
        unit_id=unit_id, paper_id="p1", sentence_id=sentence_id, parent_start=0, parent_end=len(text),
        text=text, fallback=fallback,
    )


UNITS = [
    _unit("s1.1", 1, "Language models are costly to evaluate."),
    _unit("s2.1", 2, "We propose a cheaper benchmark."),
    _unit("s2.2", 2, "The benchmark reduces cost by 40%."),
]
GOOD = {"roles": {"s1.1": "BACKGROUND", "s2.1": "OBJECTIVE", "s2.2": "RESULT"}}


class FakeLLM:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        answer = self.answers[min(len(self.prompts) - 1, len(self.answers) - 1)]
        return answer if isinstance(answer, str) else json.dumps(answer)


def _roles(result):
    return {u.unit_id: u.role for u in result.units}


def test_full_answer_labels_every_unit_once():
    llm = FakeLLM(GOOD)
    result = assign_roles("p1", UNITS, _settings(), llm=llm)
    assert _roles(result) == {
        "s1.1": RhetoricalType.BACKGROUND, "s2.1": RhetoricalType.OBJECTIVE, "s2.2": RhetoricalType.RESULT,
    }
    assert len(llm.prompts) == 1
    assert result.warnings == []
    assert result.diagnostics["defaulted_units"] == 0
    assert result.diagnostics["units_per_role"]["RESULT"] == 1
    assert UNITS[0].role is None  # the input units are not modified


def test_prompt_groups_units_by_sentence():
    llm = FakeLLM(GOOD)
    assign_roles("p1", UNITS, _settings(), llm=llm)
    assert "[s2]\n  s2.1: We propose a cheaper benchmark.\n  s2.2: The benchmark" in llm.prompts[0]
    assert "Label every unit." in llm.prompts[0]


def test_missing_ids_are_asked_again_only_for_the_missing():
    llm = FakeLLM({"roles": {"s1.1": "BACKGROUND"}}, {"roles": {"s2.1": "OBJECTIVE", "s2.2": "RESULT"}})
    result = assign_roles("p1", UNITS, _settings(), llm=llm)
    assert len(llm.prompts) == 2
    assert "Label ONLY these units: s2.1, s2.2." in llm.prompts[1]
    assert _roles(result)["s2.2"] == RhetoricalType.RESULT
    assert result.warnings == []


def test_invalid_label_unknown_id_and_repeated_id_are_handled():
    answer = '{"roles": {"s1.1": "INTRO", "s9.9": "METHOD", "s2.1": "method", "s2.2": "RESULT"}}'
    llm = FakeLLM(answer, {"roles": {"s1.1": "BACKGROUND"}})
    result = assign_roles("p1", UNITS, _settings(), llm=llm)
    roles = _roles(result)
    assert roles["s2.1"] == RhetoricalType.METHOD  # case-insensitive label accepted
    assert roles["s1.1"] == RhetoricalType.BACKGROUND  # the invalid label was asked again
    assert "s9.9" not in roles
    assert len(llm.prompts) == 2


def test_still_missing_after_two_attempts_becomes_other_with_warning():
    llm = FakeLLM({"roles": {"s1.1": "BACKGROUND"}})
    result = assign_roles("p1", UNITS, _settings(), llm=llm)
    assert len(llm.prompts) == 2
    assert _roles(result)["s2.1"] == RhetoricalType.OTHER
    assert _roles(result)["s2.2"] == RhetoricalType.OTHER
    assert len(result.warnings) == 1 and "s2.1, s2.2" in result.warnings[0]
    assert result.diagnostics["defaulted_units"] == 2


def test_bad_json_then_good_answer_succeeds_on_second_attempt():
    llm = FakeLLM("not json at all", GOOD)
    result = assign_roles("p1", UNITS, _settings(), llm=llm)
    assert len(llm.prompts) == 2
    assert result.warnings == []
    assert result.diagnostics["defaulted_units"] == 0


def test_both_attempts_fail_every_unit_is_other():
    def broken(prompt: str) -> str:
        raise RuntimeError("provider down")

    result = assign_roles("p1", UNITS, _settings(), llm=broken)
    assert {u.role for u in result.units} == {RhetoricalType.OTHER}
    assert "provider down" in result.warnings[0]


def test_empty_units_make_no_call():
    llm = FakeLLM(GOOD)
    result = assign_roles("p1", [], _settings(), llm=llm)
    assert result.units == [] and llm.prompts == []


def test_gate_fallback_rate_is_recorded():
    units = [_unit("s1.1", 1, "A.", fallback=True), _unit("s2.1", 2, "B.")]
    result = assign_roles("p1", units, _settings(), llm=FakeLLM({"roles": {"s1.1": "METHOD", "s2.1": "RESULT"}}))
    assert result.diagnostics["gate_fallback_unit_rate"] == 0.5


def test_cache_hit_skips_the_llm(tmp_path):
    settings = _settings(tmp_path)
    assign_roles("p1", UNITS, settings, llm=FakeLLM(GOOD))
    second = FakeLLM(GOOD)
    result = assign_roles("p2", UNITS, settings, llm=second)
    assert second.prompts == []
    assert _roles(result)["s2.2"] == RhetoricalType.RESULT
    assert {u.paper_id for u in result.units} == {"p2"}


def test_abstract_with_defaulted_unit_is_not_cached(tmp_path):
    settings = _settings(tmp_path)
    assign_roles("p1", UNITS, settings, llm=FakeLLM({"roles": {"s1.1": "BACKGROUND"}}))
    retry = FakeLLM(GOOD)
    result = assign_roles("p1", UNITS, settings, llm=retry)
    assert len(retry.prompts) == 1
    assert result.diagnostics["defaulted_units"] == 0


def test_prompt_version_change_invalidates_cache(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    assign_roles("p1", UNITS, settings, llm=FakeLLM(GOOD))
    monkeypatch.setattr(roles_module, "ROLES_PROMPT_VERSION", "v-next")
    again = FakeLLM(GOOD)
    assign_roles("p1", UNITS, settings, llm=again)
    assert len(again.prompts) == 1


def test_corrupt_cache_is_a_miss_with_warning(tmp_path):
    settings = _settings(tmp_path)
    (tmp_path / "roles.json").write_text("{broken", encoding="utf-8")
    result = assign_roles("p1", UNITS, settings, llm=FakeLLM(GOOD))
    assert any("cache unreadable" in w for w in result.warnings)
    assert result.diagnostics["defaulted_units"] == 0
