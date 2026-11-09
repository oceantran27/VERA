from __future__ import annotations

import json

from app.config import Settings
from app.services.sentence_units import UNITS_ATTEMPTS, decompose_abstract

S1 = "We propose X, which improves accuracy by 5%."
S2 = "Experiments on CIFAR-10 show it does not overfit."
ABSTRACT = f"{S1} {S2}"

GOOD = json.dumps([
    {"id": 1, "units": ["We propose X.", "X improves accuracy by 5%."]},
    {"id": 2, "units": ["Experiments on CIFAR-10 show that X does not overfit."]},
])


def _settings(**extra) -> Settings:
    return Settings(llm_api_key="test-key", **extra)


class FakeLLM:
    """Returns the answers in order (the last one repeats); an Exception instance is raised."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts: list[str] = []

    @property
    def calls(self) -> int:
        return len(self.prompts)

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        answer = self.answers[min(len(self.prompts) - 1, len(self.answers) - 1)]
        if isinstance(answer, Exception):
            raise answer
        return answer


def _run(*answers, abstract=ABSTRACT):
    llm = FakeLLM(*answers)
    return decompose_abstract("p1", abstract, _settings(), llm=llm), llm


def test_parses_json_list_into_units_with_parent_provenance():
    result, llm = _run(GOOD)
    assert llm.calls == 1 and result.warnings == []
    assert [u.unit_id for u in result.units] == ["s1.1", "s1.2", "s2.1"]
    assert [u.sentence_id for u in result.units] == [1, 1, 2]
    assert result.units[1].text == "X improves accuracy by 5%."
    first, second = result.units[0], result.units[2]
    assert ABSTRACT[first.parent_start : first.parent_end] == S1
    assert ABSTRACT[second.parent_start : second.parent_end] == S2
    assert all(u.paper_id == "p1" for u in result.units)


def test_units_compact_and_formatted_json_parse_the_same():
    formatted = json.dumps(json.loads(GOOD), indent=2)
    compact = json.dumps(json.loads(GOOD), separators=(",", ":"))
    assert [u.text for u in _run(formatted)[0].units] == [u.text for u in _run(compact)[0].units]


def test_units_wrapped_in_markdown_code_fence():
    wrapped = f"```json\n{GOOD}\n```"
    result, llm = _run(wrapped)
    assert llm.calls == 1 and result.warnings == []
    assert len(result.units) == 3


def test_legacy_tag_format_fallback():
    legacy = "[1.1] We propose X.\n[1.2] X improves accuracy by 5%.\n[2.1] Experiments on CIFAR-10 show that X does not overfit."
    result, llm = _run(legacy)
    assert llm.calls == 1 and result.warnings == []
    assert [u.unit_id for u in result.units] == ["s1.1", "s1.2", "s2.1"]


def test_tags_are_renumbered_by_code():
    answer = json.dumps([
        {"id": 1, "units": ["We propose X.", "X improves accuracy by 5%."]},
        {"id": 2, "units": ["It does not overfit."]},
    ])
    result, _ = _run(answer)
    assert [u.unit_id for u in result.units] == ["s1.1", "s1.2", "s2.1"]


def test_wording_is_never_checked():
    answer = json.dumps([
        {"id": 1, "units": ["While we propose X, accuracy rises 5 %.", "A large scale, resource- constrained setting."]},
        {"id": 2, "units": ["It is fine."]},
    ])
    result, llm = _run(answer)
    assert llm.calls == 1 and result.warnings == []
    assert result.units[1].text == "A large scale, resource- constrained setting."


def test_missing_sentence_is_retried_once_and_then_filled_by_the_second_answer():
    first = json.dumps([{"id": 1, "units": ["We propose X."]}])
    result, llm = _run(first, GOOD)
    assert llm.calls == 2 and result.warnings == []
    assert result.diagnostics["missing_sentences"] == 0 and result.diagnostics["attempts"] == 2
    assert len(result.units) == 3


def test_sentence_still_missing_after_the_retry_becomes_the_original_sentence():
    only_first = json.dumps([{"id": 1, "units": ["We propose X.", "X improves accuracy by 5%."]}])
    result, llm = _run(only_first)
    assert llm.calls == UNITS_ATTEMPTS
    assert [u.text for u in result.units][-1] == S2 and result.units[-1].unit_id == "s2.1"
    assert result.diagnostics["missing_sentences"] == 1
    assert any("s2" in w and "original sentence" in w for w in result.warnings)


def test_best_attempt_is_kept():
    first = json.dumps([{"id": 1, "units": ["We propose X.", "X improves accuracy by 5%."]}])
    second = json.dumps([{"id": 2, "units": ["Only the second sentence."]}])
    result, _ = _run(first, second)
    assert [u.text for u in result.units][:2] == ["We propose X.", "X improves accuracy by 5%."]
    assert result.units[-1].text == S2


def test_unknown_sentence_number_repeated_tag_and_empty_unit_are_ignored_with_a_warning():
    answer = json.dumps([
        {"id": 1, "units": ["We propose X.", ""]},
        {"id": 1, "units": ["A repeated tag."]},
        {"id": 2, "units": ["It does not overfit."]},
        {"id": 9, "units": ["Unknown sentence."]},
    ])
    result, _ = _run(answer)
    assert [u.text for u in result.units] == ["We propose X.", "It does not overfit."]
    joined = " ".join(result.warnings)
    assert "repeated sentence id 1" in joined and "empty unit for sentence 1" in joined and "unknown sentence id 9" in joined


def test_answer_without_tags_retries_then_uses_every_original_sentence():
    result, llm = _run("Sorry, I cannot do that.")
    assert llm.calls == UNITS_ATTEMPTS
    assert [u.text for u in result.units] == [S1, S2]
    assert result.diagnostics["missing_sentences"] == 2


def test_llm_error_on_the_first_attempt_is_retried():
    result, llm = _run(RuntimeError("boom"), GOOD)
    assert llm.calls == 2 and len(result.units) == 3 and result.warnings == []


def test_llm_error_on_every_attempt_uses_the_original_sentences_with_one_warning():
    result, llm = _run(RuntimeError("boom"))
    assert llm.calls == UNITS_ATTEMPTS and [u.text for u in result.units] == [S1, S2]
    assert len(result.warnings) == 1 and "boom" in result.warnings[0]


def test_empty_abstract_makes_no_call():
    llm = FakeLLM(GOOD)
    result = decompose_abstract("p1", "   ", _settings(), llm=llm)
    assert result.units == [] and llm.calls == 0


def test_prompt_lists_every_sentence_with_its_number():
    _, llm = _run(GOOD)
    assert f'"id": 1' in llm.prompts[0]
    assert S1 in llm.prompts[0]
    assert f'"id": 2' in llm.prompts[0]
    assert S2 in llm.prompts[0]


def test_nothing_is_cached():
    llm = FakeLLM(GOOD)
    decompose_abstract("p1", ABSTRACT, _settings(), llm=llm)
    decompose_abstract("p1", ABSTRACT, _settings(), llm=llm)
    assert llm.calls == 2


def test_diagnostics_count_duplicates_pronouns_and_units_per_sentence():
    answer = json.dumps([
        {"id": 1, "units": ["We propose X.", "We propose X."]},
        {"id": 2, "units": ["It does not overfit."]},
    ])
    result, _ = _run(answer)
    assert result.diagnostics["duplicate_units"] == 1
    assert result.diagnostics["units_with_pronoun"] == 1
    assert result.diagnostics["units_per_sentence"] == 1.5
    assert result.diagnostics["sentence_count"] == 2 and result.diagnostics["unit_count"] == 3
    assert result.diagnostics["compound_sentence_rate"] == 0.5


def test_sentences_as_units_keep_every_original_sentence_of_real_abstracts() -> None:
    import json
    from pathlib import Path

    from app.services.sentence_units import sentences_as_units
    from app.utils.sentence_splitter import split_abstract_into_sentences

    papers_file = Path(__file__).resolve().parents[1] / "data" / "oarw" / "sample" / "papers.json"
    if not papers_file.exists():
        import pytest

        pytest.skip("data/oarw/sample/papers.json is not available")
    papers = [paper for group in json.loads(papers_file.read_text(encoding="utf-8")).values() for paper in group][:30]
    for paper in papers:
        units = sentences_as_units(paper["id"], paper["abstract"])
        sentences = split_abstract_into_sentences(paper["abstract"])
        assert [u.sentence_id for u in units] == [s.sentence_id for s in sentences]
        for unit, sentence in zip(units, sentences):
            assert unit.text == sentence.text
            assert (unit.parent_start, unit.parent_end) == (sentence.start_char, sentence.end_char)
            assert unit.unit_id == f"s{sentence.sentence_id}.1" and unit.paper_id == paper["id"]
            assert unit.role is None and unit.mentions == []
