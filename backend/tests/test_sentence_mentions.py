from __future__ import annotations

import json

from app.config import Settings
from app.models import SentenceUnit
from app.services import sentence_mentions as mentions_module
from app.services.sentence_mentions import extract_mentions


def _settings(tmp_path=None) -> Settings:
    cache = str(tmp_path / "mentions.json") if tmp_path is not None else None
    return Settings(llm_api_key="test-key", mentions_cache_path=cache)


def _unit(unit_id: str, sentence_id: int, text: str) -> SentenceUnit:
    return SentenceUnit(
        unit_id=unit_id, paper_id="p1", sentence_id=sentence_id, parent_start=0, parent_end=len(text), text=text
    )


UNITS = [
    _unit("s1.1", 1, "We propose a BiLSTM-CRF model for named entity recognition."),
    _unit("s2.1", 2, "This approach reaches an F1 score of 91% on CoNLL-2003."),
]
GOOD = {
    "mentions": [
        {"unit": "s1.1", "text": "BiLSTM-CRF model", "type": "Method"},
        {"unit": "s1.1", "text": "named entity recognition", "type": "Task"},
        {"unit": "s2.1", "text": "This approach", "type": "Generic"},
        {"unit": "s2.1", "text": "F1 score", "type": "Metric"},
        {"unit": "s2.1", "text": "CoNLL-2003", "type": "Material"},
    ]
}


class FakeLLM:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        answer = self.answers[min(len(self.prompts) - 1, len(self.answers) - 1)]
        return answer if isinstance(answer, str) else json.dumps(answer)


def _by_unit(result):
    return {u.unit_id: [(m.text, m.entity_type) for m in u.mentions] for u in result.units}


def _assert_verbatim(result):
    for unit in result.units:
        for mention in unit.mentions:
            assert unit.text[mention.span[0] : mention.span[1]] == mention.text


def test_mentions_are_located_in_the_unit_text_and_generic_is_dropped():
    result = extract_mentions("p1", UNITS, _settings(), llm=FakeLLM(GOOD))
    assert _by_unit(result) == {
        "s1.1": [("BiLSTM-CRF model", "Method"), ("named entity recognition", "Task")],
        "s2.1": [("F1 score", "Metric"), ("CoNLL-2003", "Material")],
    }
    _assert_verbatim(result)
    assert result.warnings == []
    assert result.diagnostics["generic_dropped"] == 1
    assert result.diagnostics["dropped_rate"] == 0.0
    assert UNITS[0].mentions == []  # the input units are not modified


def test_prompt_groups_units_by_sentence():
    llm = FakeLLM(GOOD)
    extract_mentions("p1", UNITS, _settings(), llm=llm)
    assert "[s2]\n  s2.1: This approach reaches" in llm.prompts[0]


def test_unplaced_unknown_unit_and_unknown_type_are_dropped_and_counted():
    answer = {
        "mentions": [
            {"unit": "s1.1", "text": "Transformer", "type": "Method"},  # not in the unit
            {"unit": "s9.9", "text": "F1 score", "type": "Metric"},  # unknown unit
            {"unit": "s2.1", "text": "F1 score", "type": "Measure"},  # unknown type
            {"unit": "s2.1", "text": "CoNLL-2003", "type": "Material"},
        ]
    }
    result = extract_mentions("p1", UNITS, _settings(), llm=FakeLLM(answer))
    assert _by_unit(result)["s2.1"] == [("CoNLL-2003", "Material")]
    assert result.diagnostics["unplaced"] == 1
    assert result.diagnostics["unknown_unit"] == 1
    assert result.diagnostics["unknown_type"] == 1
    assert result.diagnostics["dropped_rate"] == 0.75
    assert len(result.warnings) == 1


def test_word_boundaries_and_case_are_respected():
    units = [_unit("s1.1", 1, "CNNs and a CNN beat the cnn baseline.")]
    answer = {"mentions": [{"unit": "s1.1", "text": "CNN", "type": "Method"}]}
    result = extract_mentions("p1", units, _settings(), llm=FakeLLM(answer))
    spans = [m.span for m in result.units[0].mentions]
    assert spans == [(11, 14)]  # not inside "CNNs", not the lowercase "cnn"
    _assert_verbatim(result)


def test_every_occurrence_is_located():
    units = [_unit("s1.1", 1, "BERT improves BERT-free baselines, and BERT wins.")]
    answer = {"mentions": [{"unit": "s1.1", "text": "BERT", "type": "Method"}]}
    result = extract_mentions("p1", units, _settings(), llm=FakeLLM(answer))
    text = units[0].text
    # a hyphen is not a letter or digit, so "BERT" inside "BERT-free" is also an occurrence
    assert [m.span for m in result.units[0].mentions] == [(0, 4), (14, 18), (text.rindex("BERT"), text.rindex("BERT") + 4)]
    _assert_verbatim(result)


def test_overlap_keeps_the_longest_span_and_counts_the_rest():
    units = [_unit("s1.1", 1, "We use multi-head attention layers.")]
    answer = {
        "mentions": [
            {"unit": "s1.1", "text": "attention", "type": "Method"},
            {"unit": "s1.1", "text": "multi-head attention", "type": "Method"},
        ]
    }
    result = extract_mentions("p1", units, _settings(), llm=FakeLLM(answer))
    assert [m.text for m in result.units[0].mentions] == ["multi-head attention"]
    assert result.diagnostics["overlap_dropped"] == 1


def test_string_with_two_types_is_only_counted():
    units = [_unit("s1.1", 1, "We study parsing."), _unit("s2.1", 2, "Parsing is used as a parsing baseline.")]
    answer = {
        "mentions": [
            {"unit": "s1.1", "text": "parsing", "type": "Task"},
            {"unit": "s2.1", "text": "parsing", "type": "Method"},
        ]
    }
    result = extract_mentions("p1", units, _settings(), llm=FakeLLM(answer))
    assert result.diagnostics["two_type_strings"] == ["parsing"]
    assert [m.entity_type for m in result.units[0].mentions] == ["Task"]
    assert [m.entity_type for m in result.units[1].mentions] == ["Method"]


def test_unit_without_mentions_is_valid():
    result = extract_mentions("p1", UNITS, _settings(), llm=FakeLLM({"mentions": []}))
    assert result.warnings == []
    assert all(u.mentions == [] for u in result.units)
    assert result.diagnostics["dropped_rate"] == 0.0


def test_bad_json_then_good_answer_succeeds_on_second_attempt():
    llm = FakeLLM("not json at all", GOOD)
    result = extract_mentions("p1", UNITS, _settings(), llm=llm)
    assert len(llm.prompts) == 2
    assert result.warnings == []
    assert len(result.units[0].mentions) == 2


def test_both_attempts_fail_the_paper_has_no_mentions():
    def broken(prompt: str) -> str:
        raise RuntimeError("provider down")

    result = extract_mentions("p1", UNITS, _settings(), llm=broken)
    assert all(u.mentions == [] for u in result.units)
    assert "provider down" in result.warnings[0]


def test_empty_units_make_no_call():
    llm = FakeLLM(GOOD)
    result = extract_mentions("p1", [], _settings(), llm=llm)
    assert result.units == [] and llm.prompts == []


def test_cache_hit_skips_the_llm_and_keeps_spans(tmp_path):
    settings = _settings(tmp_path)
    first = extract_mentions("p1", UNITS, settings, llm=FakeLLM(GOOD))
    second_llm = FakeLLM(GOOD)
    second = extract_mentions("p2", UNITS, settings, llm=second_llm)
    assert second_llm.prompts == []
    assert _by_unit(second) == _by_unit(first)
    assert {u.paper_id for u in second.units} == {"p2"}
    assert second.diagnostics == first.diagnostics
    _assert_verbatim(second)


def test_failed_abstract_is_not_cached(tmp_path):
    settings = _settings(tmp_path)
    extract_mentions("p1", UNITS, settings, llm=FakeLLM("garbage"))
    retry = FakeLLM(GOOD)
    result = extract_mentions("p1", UNITS, settings, llm=retry)
    assert len(retry.prompts) == 1
    assert len(result.units[0].mentions) == 2


def test_prompt_version_change_invalidates_cache(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    extract_mentions("p1", UNITS, settings, llm=FakeLLM(GOOD))
    monkeypatch.setattr(mentions_module, "MENTIONS_PROMPT_VERSION", "v-next")
    again = FakeLLM(GOOD)
    extract_mentions("p1", UNITS, settings, llm=again)
    assert len(again.prompts) == 1


def test_corrupt_cache_is_a_miss_with_warning(tmp_path):
    settings = _settings(tmp_path)
    (tmp_path / "mentions.json").write_text("{broken", encoding="utf-8")
    result = extract_mentions("p1", UNITS, settings, llm=FakeLLM(GOOD))
    assert any("cache unreadable" in w for w in result.warnings)
    assert len(result.units[0].mentions) == 2


def test_prompt_v2_has_all_8_sections_and_scierc_grounding():
    prompt = mentions_module.MENTIONS_PROMPT
    assert "### 1. ROLE" in prompt
    assert "### 2. TASK" in prompt
    assert "### 3. CONTEXT" in prompt
    assert "### 4. INSTRUCTIONS" in prompt
    assert "### 5. CHAIN OF THOUGHT" in prompt
    assert "### 6. OUTPUT FORMAT" in prompt
    assert "### 7. EXAMPLES" in prompt
    assert "### 8. STOP CONDITION" in prompt
    assert "Pretrained Models & Baselines are METHOD" in prompt
    assert mentions_module.MENTIONS_PROMPT_VERSION == "v2"


def test_whitespace_insensitive_locating_matches_newline_and_keeps_verbatim():
    units = [_unit("s1.1", 1, "We evaluate deep learning-based\nrice leaf disease detection on field data.")]
    answer = {
        "mentions": [
            {"unit": "s1.1", "text": "deep learning-based rice leaf disease detection", "type": "Task"}
        ]
    }
    result = extract_mentions("p1", units, _settings(), llm=FakeLLM(answer))
    assert result.diagnostics["unplaced"] == 0
    assert len(result.units[0].mentions) == 1
    mention = result.units[0].mentions[0]
    assert mention.entity_type == "Task"
    assert mention.text == "deep learning-based\nrice leaf disease detection"
    assert mention.span == (12, 59)
    _assert_verbatim(result)


def test_unplaced_terms_are_recorded_in_diagnostics():
    units = [_unit("s1.1", 1, "Simple neural networks.")]
    answer = {
        "mentions": [
            {"unit": "s1.1", "text": "NonexistentTerm", "type": "Method"}
        ]
    }
    result = extract_mentions("p1", units, _settings(), llm=FakeLLM(answer))
    assert result.diagnostics["unplaced"] == 1
    assert result.diagnostics["unplaced_terms"] == ["s1.1:NonexistentTerm"]
