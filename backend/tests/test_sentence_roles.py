from __future__ import annotations

import pytest

from app.config import Settings
from app.models import RhetoricalType, SentenceUnit
from app.services.sentence_roles import ROLES_ATTEMPTS, assign_roles


def _settings() -> Settings:
    return Settings(llm_api_key="test-key")


def _unit(unit_id: str, sentence_id: int, text: str) -> SentenceUnit:
    return SentenceUnit(
        unit_id=unit_id, paper_id="p1", sentence_id=sentence_id, parent_start=0, parent_end=len(text),
        text=text,
    )


UNITS = [
    _unit("s1.1", 1, "Language models are costly to evaluate."),
    _unit("s2.1", 2, "We propose a cheaper benchmark."),
    _unit("s2.2", 2, "The benchmark reduces cost by 40%."),
]
GOOD = '[{"id": 1, "role": "BACKGROUND"}, {"id": 2, "role": "OBJECTIVE"}, {"id": 3, "role": "RESULT"}]'


class FakeLLM:
    """Returns the answers in order (the last one repeats); an Exception instance is raised."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        answer = self.answers[min(len(self.prompts) - 1, len(self.answers) - 1)]
        if isinstance(answer, Exception):
            raise answer
        return answer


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


def test_every_code_maps_to_its_role():
    units = [_unit(f"s{i}.1", i, "A.") for i in range(1, 6)]
    payload = (
        '[{"id": 1, "role": "BACKGROUND"}, {"id": 2, "role": "OBJECTIVE"}, '
        '{"id": 3, "role": "METHOD"}, {"id": 4, "role": "RESULT"}, {"id": 5, "role": "OTHER"}]'
    )
    result = assign_roles("p1", units, _settings(), llm=FakeLLM(payload))
    assert [u.role for u in result.units] == [
        RhetoricalType.BACKGROUND, RhetoricalType.OBJECTIVE, RhetoricalType.METHOD, RhetoricalType.RESULT,
        RhetoricalType.OTHER,
    ]


def test_prompt_formats_input_units():
    llm = FakeLLM(GOOD)
    assign_roles("p1", UNITS, _settings(), llm=llm)
    assert '"id": 1' in llm.prompts[0]
    assert '"text": "Language models are costly to evaluate."' in llm.prompts[0]
    assert '"id": 2' in llm.prompts[0]
    assert '"text": "We propose a cheaper benchmark."' in llm.prompts[0]
    assert '"id": 3' in llm.prompts[0]
    assert '"text": "The benchmark reduces cost by 40%."' in llm.prompts[0]
    assert "Label every unit." in llm.prompts[0]
    assert "### INPUT" in llm.prompts[0]
    assert "### 3. CONTEXT" in llm.prompts[0]


def test_missing_ids_are_asked_again_only_for_the_missing():
    first = '[{"id": 1, "role": "BACKGROUND"}]'
    second = '[{"id": 2, "role": "OBJECTIVE"}, {"id": 3, "role": "RESULT"}]'
    llm = FakeLLM(first, second)
    result = assign_roles("p1", UNITS, _settings(), llm=llm)
    assert len(llm.prompts) == 2
    assert "Label ONLY these units: 2, 3." in llm.prompts[1]
    assert _roles(result)["s2.2"] == RhetoricalType.RESULT
    assert result.warnings == []


def test_lowercase_and_markdown_fences_are_tolerated():
    answer = '```json\n[{"id": 1, "role": "background"}, {"id": 2, "role": "method"}, {"id": 3, "role": "Result"}]\n```'
    result = assign_roles("p1", UNITS, _settings(), llm=FakeLLM(answer))
    assert _roles(result) == {
        "s1.1": RhetoricalType.BACKGROUND, "s2.1": RhetoricalType.METHOD, "s2.2": RhetoricalType.RESULT,
    }
    assert result.warnings == []


def test_wrapped_dict_is_tolerated():
    answer = '{"roles": [{"id": 1, "role": "BACKGROUND"}, {"id": 2, "role": "METHOD"}, {"id": 3, "role": "RESULT"}]}'
    result = assign_roles("p1", UNITS, _settings(), llm=FakeLLM(answer))
    assert _roles(result) == {
        "s1.1": RhetoricalType.BACKGROUND, "s2.1": RhetoricalType.METHOD, "s2.2": RhetoricalType.RESULT,
    }
    assert result.warnings == []


def test_unknown_id_invalid_code_and_full_label_are_ignored_and_asked_again():
    first = '[{"id": 1, "role": "INVALID"}, {"id": 99, "role": "METHOD"}, {"id": 3, "role": "RESULT"}]'
    second = '[{"id": 1, "role": "BACKGROUND"}, {"id": 2, "role": "METHOD"}]'
    llm = FakeLLM(first, second)
    result = assign_roles("p1", UNITS, _settings(), llm=llm)
    roles = _roles(result)
    assert roles["s2.2"] == RhetoricalType.RESULT
    assert roles["s1.1"] == RhetoricalType.BACKGROUND and roles["s2.1"] == RhetoricalType.METHOD
    assert "s9.9" not in roles and len(llm.prompts) == 2
    assert "Label ONLY these units: 1, 2." in llm.prompts[1]


def test_repeated_id_keeps_its_first_code():
    payload = '[{"id": 1, "role": "BACKGROUND"}, {"id": 1, "role": "RESULT"}, {"id": 2, "role": "OBJECTIVE"}, {"id": 3, "role": "RESULT"}]'
    result = assign_roles("p1", UNITS, _settings(), llm=FakeLLM(payload))
    assert _roles(result)["s1.1"] == RhetoricalType.BACKGROUND


def test_still_missing_after_the_attempts_becomes_other_with_one_warning():
    llm = FakeLLM('[{"id": 1, "role": "BACKGROUND"}]')
    result = assign_roles("p1", UNITS, _settings(), llm=llm)
    assert len(llm.prompts) == ROLES_ATTEMPTS
    assert _roles(result)["s2.1"] == RhetoricalType.OTHER
    assert _roles(result)["s2.2"] == RhetoricalType.OTHER
    assert len(result.warnings) == 1 and "s2.1, s2.2" in result.warnings[0]
    assert result.diagnostics["defaulted_units"] == 2


def test_answer_without_any_valid_line_is_a_miss_then_a_good_answer_succeeds():
    llm = FakeLLM("I cannot label these.", GOOD)
    result = assign_roles("p1", UNITS, _settings(), llm=llm)
    assert len(llm.prompts) == 2
    assert result.warnings == []
    assert result.diagnostics["defaulted_units"] == 0


def test_llm_error_on_the_first_attempt_is_retried():
    result = assign_roles("p1", UNITS, _settings(), llm=FakeLLM(RuntimeError("boom"), GOOD))
    assert result.warnings == [] and result.diagnostics["defaulted_units"] == 0


def test_every_attempt_failing_makes_every_unit_other_and_reports_the_error():
    result = assign_roles("p1", UNITS, _settings(), llm=FakeLLM(RuntimeError("provider down")))
    assert {u.role for u in result.units} == {RhetoricalType.OTHER}
    assert "provider down" in result.warnings[0]


def test_empty_units_make_no_call():
    llm = FakeLLM(GOOD)
    result = assign_roles("p1", [], _settings(), llm=llm)
    assert result.units == [] and llm.prompts == []


def test_paper_id_is_set_on_the_labelled_units_and_nothing_is_cached():
    llm = FakeLLM(GOOD)
    first = assign_roles("p1", UNITS, _settings(), llm=llm)
    second = assign_roles("p2", UNITS, _settings(), llm=llm)
    assert len(llm.prompts) == 2
    assert {u.paper_id for u in first.units} == {"p1"} and {u.paper_id for u in second.units} == {"p2"}
