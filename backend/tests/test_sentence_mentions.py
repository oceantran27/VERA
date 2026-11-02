from __future__ import annotations

import json

from app.config import Settings
from app.models import SentenceUnit
from app.services import sentence_mentions as mentions_module
from app.services.sentence_mentions import MENTIONS_ATTEMPTS, extract_mentions


def _settings() -> Settings:
    return Settings(llm_api_key="test-key")


def _unit(unit_id: str, sentence_id: int, text: str) -> SentenceUnit:
    return SentenceUnit(
        unit_id=unit_id, paper_id="p1", sentence_id=sentence_id, parent_start=0, parent_end=len(text), text=text
    )


def _answer(*items: tuple, planning: str = "") -> str:
    """A model answer: optional planning block (default empty for v7/v8), then the direct JSON array. Items are (number, type, term)."""
    mentions = [{"id": number, "type": kind, "term": term} for number, kind, term in items]
    return planning + json.dumps(mentions)


UNITS = [
    _unit("s1.1", 1, "We propose a BiLSTM-CRF model for named entity recognition."),
    _unit("s2.1", 2, "This approach reaches an F1 score of 91% on CoNLL-2003."),
]
GOOD = _answer(
    (1, "Method", "BiLSTM-CRF model"),
    (1, "Task", "named entity recognition"),
    (2, "Generic", "This approach"),
    (2, "Metric", "F1 score"),
    (2, "Material", "CoNLL-2003"),
)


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


def test_prompt_shows_the_units_as_json_array_with_integer_ids_and_no_unit_ids():
    llm = FakeLLM(GOOD)
    extract_mentions("p1", UNITS, _settings(), llm=llm)
    input_str = llm.prompts[0].split("### INPUT\n")[1]
    parsed_input = json.loads(input_str)
    assert parsed_input == [
        {"id": 1, "text": "We propose a BiLSTM-CRF model for named entity recognition."},
        {"id": 2, "text": "This approach reaches an F1 score of 91% on CoNLL-2003."},
    ]
    assert "s1.1" not in input_str


def test_numbers_are_mapped_back_to_the_unit_ids():
    units = [_unit("s7.3", 7, "We use LoRA."), _unit("s9.1", 9, "We report accuracy.")]
    answer = _answer((1, "Method", "LoRA"), (2, "Metric", "accuracy"))
    result = extract_mentions("p1", units, _settings(), llm=FakeLLM(answer))
    assert _by_unit(result) == {"s7.3": [("LoRA", "Method")], "s9.1": [("accuracy", "Metric")]}


def test_type_is_case_insensitive_and_normalised():
    units = [_unit("s1.1", 1, "Attention weights collapse during training.")]
    answer = _answer((1, "otherscientificterm", "Attention weights collapse"))
    result = extract_mentions("p1", units, _settings(), llm=FakeLLM(answer))
    assert result.units[0].mentions[0].entity_type == "OtherScientificTerm"


def test_planning_block_with_braces_fences_and_a_pipe_term_are_handled():
    units = [_unit("s1.1", 1, "We study a | b gating and the XOR task.")]
    body = json.dumps([{"id": "1", "type": "Method", "term": "a | b gating"}, {"id": 1, "type": " Task ", "term": "XOR task"}])
    answer = f"Here are the terms:\n<planning>\nUnit 1 {{stray}} brace\n</planning>\n```json\n{body}\n```\n"
    result = extract_mentions("p1", units, _settings(), llm=FakeLLM(answer))
    assert _by_unit(result)["s1.1"] == [("a | b gating", "Method"), ("XOR task", "Task")]
    assert result.warnings == []


def test_unplaced_unknown_unit_and_unknown_type_are_dropped_and_counted():
    answer = _answer(
        (1, "Method", "Transformer"),  # not in the unit
        (9, "Metric", "F1 score"),  # unknown unit number
        ("two", "Metric", "F1 score"),  # not a number
        (2, "Measure", "F1 score"),  # unknown type
        (2, "Material", "CoNLL-2003"),
    )
    result = extract_mentions("p1", UNITS, _settings(), llm=FakeLLM(answer))
    assert _by_unit(result)["s2.1"] == [("CoNLL-2003", "Material")]
    assert result.diagnostics["unplaced"] == 1
    assert result.diagnostics["unknown_unit"] == 2
    assert result.diagnostics["unknown_type"] == 1
    assert result.diagnostics["dropped_rate"] == 0.8
    assert len(result.warnings) == 1


def test_the_same_term_listed_twice_for_one_unit_counts_once():
    answer = _answer((1, "Task", "named entity recognition"), (1, "Task", "named entity recognition"))
    result = extract_mentions("p1", UNITS, _settings(), llm=FakeLLM(answer))
    assert result.diagnostics["drafts"] == 1 and len(result.units[0].mentions) == 1


def test_word_boundaries_and_case_are_respected():
    units = [_unit("s1.1", 1, "CNNs and a CNN beat the cnn baseline.")]
    result = extract_mentions("p1", units, _settings(), llm=FakeLLM(_answer((1, "Method", "CNN"))))
    spans = [m.span for m in result.units[0].mentions]
    assert spans == [(11, 14)]  # not inside "CNNs", not the lowercase "cnn"
    _assert_verbatim(result)


def test_every_occurrence_is_located():
    units = [_unit("s1.1", 1, "BERT improves BERT-free baselines, and BERT wins.")]
    result = extract_mentions("p1", units, _settings(), llm=FakeLLM(_answer((1, "Method", "BERT"))))
    text = units[0].text
    # a hyphen is not a letter or digit, so "BERT" inside "BERT-free" is also an occurrence
    assert [m.span for m in result.units[0].mentions] == [(0, 4), (14, 18), (text.rindex("BERT"), text.rindex("BERT") + 4)]
    _assert_verbatim(result)


def test_overlap_keeps_the_longest_span_and_counts_the_rest():
    units = [_unit("s1.1", 1, "We use multi-head attention layers.")]
    answer = _answer((1, "Method", "attention"), (1, "Method", "multi-head attention"))
    result = extract_mentions("p1", units, _settings(), llm=FakeLLM(answer))
    assert [m.text for m in result.units[0].mentions] == ["multi-head attention"]
    assert result.diagnostics["overlap_dropped"] == 1


def test_string_with_two_types_is_only_counted():
    units = [_unit("s1.1", 1, "We study parsing."), _unit("s2.1", 2, "Parsing is used as a parsing baseline.")]
    answer = _answer((1, "Task", "parsing"), (2, "Method", "parsing"))
    result = extract_mentions("p1", units, _settings(), llm=FakeLLM(answer))
    assert result.diagnostics["two_type_strings"] == ["parsing"]
    assert [m.entity_type for m in result.units[0].mentions] == ["Task"]
    assert [m.entity_type for m in result.units[1].mentions] == ["Method"]


def test_an_empty_mentions_list_is_a_valid_answer_without_retry_or_warning():
    llm = FakeLLM(_answer())
    result = extract_mentions("p1", UNITS, _settings(), llm=llm)
    assert len(llm.prompts) == 1 and result.warnings == []
    assert all(u.mentions == [] for u in result.units)
    assert result.diagnostics["dropped_rate"] == 0.0


def test_prose_answer_is_retried_then_a_good_answer_succeeds():
    llm = FakeLLM("Sorry, I cannot do that.", GOOD)
    result = extract_mentions("p1", UNITS, _settings(), llm=llm)
    assert len(llm.prompts) == 2
    assert result.warnings == []
    assert len(result.units[0].mentions) == 2


def test_json_without_the_mentions_shape_is_retried():
    llm = FakeLLM('{"mentions": [{"id": 1, "term": "BERT"}]}', GOOD)  # entry without a type
    result = extract_mentions("p1", UNITS, _settings(), llm=llm)
    assert len(llm.prompts) == 2 and result.warnings == []


def test_every_attempt_unusable_the_paper_has_no_mentions():
    llm = FakeLLM("Sorry, I cannot do that.")
    result = extract_mentions("p1", UNITS, _settings(), llm=llm)
    assert len(llm.prompts) == MENTIONS_ATTEMPTS
    assert all(u.mentions == [] for u in result.units)
    assert len(result.warnings) == 1 and "did not contain JSON" in result.warnings[0]


def test_llm_error_on_every_attempt_reports_the_error():
    result = extract_mentions("p1", UNITS, _settings(), llm=FakeLLM(RuntimeError("provider down")))
    assert all(u.mentions == [] for u in result.units)
    assert "provider down" in result.warnings[0]


def test_llm_error_on_the_first_attempt_is_retried():
    result = extract_mentions("p1", UNITS, _settings(), llm=FakeLLM(RuntimeError("boom"), GOOD))
    assert result.warnings == [] and len(result.units[0].mentions) == 2


def test_empty_units_make_no_call():
    llm = FakeLLM(GOOD)
    result = extract_mentions("p1", [], _settings(), llm=llm)
    assert result.units == [] and llm.prompts == []


def test_nothing_is_cached():
    llm = FakeLLM(GOOD)
    first = extract_mentions("p1", UNITS, _settings(), llm=llm)
    second = extract_mentions("p2", UNITS, _settings(), llm=llm)
    assert len(llm.prompts) == 2
    assert _by_unit(second) == _by_unit(first)
    assert {u.paper_id for u in second.units} == {"p2"}


def test_prompt_v9_has_8_canonical_sections_including_context_and_json_input():
    prompt = mentions_module.MENTIONS_PROMPT
    for heading in (
        "### 1. ROLE",
        "### 2. TASK",
        "### 3. CONTEXT",
        "### 4. INSTRUCTIONS",
        "### 5. INTERNAL VERIFICATION",
        "### 6. OUTPUT FORMAT",
        "### 7. EXAMPLES",
        "### 8. STOP CONDITION",
    ):
        assert heading in prompt
    assert "### INPUT" in prompt
    assert "SentenceUnits" in prompt
    assert "JSON array" in prompt
    assert "Scholarly Information Extraction (SciIE) Specialist" in prompt
    assert "Pretrained Models & Baselines are METHOD" in prompt
    assert '[{"id": <unit id>, "type": "<Task|Method|Metric|Material|OtherScientificTerm|Generic>"' in prompt
    assert "[]" in prompt
    assert "Do NOT output your verification steps" in prompt
    for internal in ("SciERC", "OQ-", "P3", "P7", "s<k>"):
        assert internal not in prompt
    assert mentions_module.MENTIONS_PROMPT_VERSION == "v9"


def test_parser_handles_both_direct_list_and_legacy_object_wrapper():
    units = [_unit("s1.1", 1, "We use LoRA.")]
    # Direct list
    res_list = extract_mentions("p1", units, _settings(), llm=FakeLLM('[{"id": 1, "type": "Method", "term": "LoRA"}]'))
    assert _by_unit(res_list)["s1.1"] == [("LoRA", "Method")]

    # Legacy object
    res_obj = extract_mentions("p1", units, _settings(), llm=FakeLLM('{"mentions": [{"id": 1, "type": "Method", "term": "LoRA"}]}'))
    assert _by_unit(res_obj)["s1.1"] == [("LoRA", "Method")]

    # Empty list
    res_empty = extract_mentions("p1", units, _settings(), llm=FakeLLM('[]'))
    assert _by_unit(res_empty)["s1.1"] == []


def test_whitespace_insensitive_locating_matches_newline_and_keeps_verbatim():
    units = [_unit("s1.1", 1, "We evaluate deep learning-based\nrice leaf disease detection on field data.")]
    answer = _answer((1, "Task", "deep learning-based rice leaf disease detection"))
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
    result = extract_mentions("p1", units, _settings(), llm=FakeLLM(_answer((1, "Method", "NonexistentTerm"))))
    assert result.diagnostics["unplaced"] == 1
    assert result.diagnostics["unplaced_terms"] == ["s1.1:NonexistentTerm"]


def test_multi_unit_retention_and_subject_predicate_coverage():
    units = [
        _unit("s1.1", 1, "Pointwise ranking methods fail to capture comparative item relations."),
        _unit("s2.1", 2, "Our model achieves higher accuracy on semantic segmentation across all classes."),
        _unit("s2.2", 2, "Our model achieves higher mean IoU on semantic segmentation across all classes."),
    ]
    answer = _answer(
        (1, "Method", "Pointwise ranking methods"),
        (1, "OtherScientificTerm", "comparative item relations"),
        (2, "Generic", "Our model"),
        (2, "Metric", "accuracy"),
        (2, "Task", "semantic segmentation"),
        (3, "Generic", "Our model"),
        (3, "Metric", "mean IoU"),
        (3, "Task", "semantic segmentation"),
    )
    result = extract_mentions("p1", units, _settings(), llm=FakeLLM(answer))
    assert _by_unit(result)["s1.1"] == [
        ("Pointwise ranking methods", "Method"),
        ("comparative item relations", "OtherScientificTerm"),
    ]
    assert _by_unit(result)["s2.1"] == [
        ("accuracy", "Metric"),
        ("semantic segmentation", "Task"),
    ]
    assert _by_unit(result)["s2.2"] == [
        ("mean IoU", "Metric"),
        ("semantic segmentation", "Task"),
    ]
    _assert_verbatim(result)
