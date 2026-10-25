from __future__ import annotations

import json

import pytest

from app.config import Settings
from app.models import UnitDraft
from app.services import sentence_units as units_module
from app.services.sentence_units import (
    _forms,
    _vocabulary,
    check_sentence_gate,
    decompose_abstract,
)

S1 = "We propose X, which improves accuracy by 5%."
S2 = "Experiments on CIFAR-10 show it does not overfit."
ABSTRACT = f"{S1} {S2}"


def _settings(tmp_path=None, **extra) -> Settings:
    cache = str(tmp_path / "units.json") if tmp_path is not None else None
    return Settings(llm_api_key="test-key", units_cache_path=cache, **extra)


def _unit(uid, text, fragments, link=None):
    return {"id": uid, "text": text, "from": fragments, "link": link}


GOOD_S1 = {
    "id": "s1",
    "units": [
        _unit("s1.1", "We propose X.", ["We propose X"]),
        _unit(
            "s1.2",
            "X improves accuracy by 5%.",
            ["improves accuracy by 5%"],
            {"to": "s1.1", "marker": "which", "relation": "Elaboration"},
        ),
    ],
}
GOOD_S2 = {"id": "s2", "units": [_unit("s2.1", S2, [S2[:-1]])]}


class FakeLLM:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = 0

    def __call__(self, prompt: str) -> str:
        self.calls += 1
        answer = self.answers[min(self.calls - 1, len(self.answers) - 1)]
        return answer if isinstance(answer, str) else json.dumps({"sentences": answer})


def _run(*sentences, settings=None, llm=None):
    llm = llm or FakeLLM(list(sentences))
    return decompose_abstract("p1", ABSTRACT, settings or _settings(), llm=llm), llm


def test_decomposes_sentence_with_link_and_keeps_provenance():
    result, llm = _run(GOOD_S1, GOOD_S2)

    assert llm.calls == 1
    assert [u.unit_id for u in result.units] == ["s1.1", "s1.2", "s2.1"]
    first, second, third = result.units
    assert first.text == "We propose X."
    assert [ABSTRACT[a:b] for a, b in second.from_spans] == ["improves accuracy by 5%"]
    assert second.link is not None
    assert (second.link.to, second.link.marker, second.link.relation) == ("s1.1", "which", "Elaboration")
    assert third.text == S2 and not third.fallback
    for unit in result.units:
        assert unit.paper_id == "p1" and not unit.fallback
        parent = ABSTRACT[unit.parent_start : unit.parent_end]
        assert parent in (S1, S2)
        for start, end in unit.from_spans:
            assert unit.parent_start <= start < end <= unit.parent_end
    assert result.warnings == []
    assert result.diagnostics["gate_pass_rate"] == 1.0
    assert result.diagnostics["units_per_sentence"] == 1.5
    assert result.diagnostics["compound_sentence_rate"] == 0.5


def test_unknown_relation_label_is_dropped():
    s1 = json.loads(json.dumps(GOOD_S1))
    s1["units"][1]["link"]["relation"] = "Whatever"
    result, _ = _run(s1, GOOD_S2)
    assert result.units[1].link.relation is None
    assert not result.units[1].fallback


@pytest.mark.parametrize(
    "bad_s1, reason",
    [
        (
            [_unit("s1.1", "We propose X.", ["We suggest X"])],
            "fragment not in sentence",
        ),
        (
            [
                _unit("s1.1", "We propose X.", ["We propose X"]),
                _unit("s1.2", "X improves accuracy and robustness.", ["improves accuracy by 5%"],
                      {"to": "s1.1", "marker": "which", "relation": None}),
            ],
            "word not in abstract",
        ),
        (
            [
                _unit("s1.1", "We propose X.", ["We propose X"]),
                _unit("s1.2", "X improves accuracy by 6%.", ["improves accuracy by 5%"],
                      {"to": "s1.1", "marker": "which", "relation": None}),
            ],
            "word not in abstract",
        ),
        (
            [_unit("s1.1", "We propose X.", ["We propose X"])],
            "not covered",
        ),
        (
            [
                _unit("s1.1", "We propose X.", ["We propose X"]),
                _unit("s1.2", "X improves accuracy by 5%.", ["improves accuracy by 5%"],
                      {"to": "s1.9", "marker": "which", "relation": None}),
            ],
            "link target",
        ),
        (
            [
                _unit("s1.1", "We propose X.", ["We propose X"]),
                _unit("s1.2", "X improves accuracy by 5%.", ["improves accuracy by 5%"],
                      {"to": "s1.1", "marker": "whereas", "relation": None}),
            ],
            "marker not in sentence",
        ),
    ],
)
def test_gate_failure_falls_back_to_the_original_sentence(bad_s1, reason):
    result, _ = _run({"id": "s1", "units": bad_s1}, GOOD_S2)

    first_sentence = [u for u in result.units if u.sentence_id == 1]
    assert len(first_sentence) == 1
    assert first_sentence[0].fallback and first_sentence[0].text == S1
    assert ABSTRACT[first_sentence[0].from_spans[0][0] : first_sentence[0].from_spans[0][1]] == S1
    assert any(reason in w for w in result.warnings)
    # the other sentence keeps its unit
    assert [u.unit_id for u in result.units if u.sentence_id == 2] == ["s2.1"]
    assert not result.units[-1].fallback
    assert result.diagnostics["gate_pass_rate"] == 0.5


def test_dropped_negation_fails_the_gate():
    dropped = {"id": "s2", "units": [_unit("s2.1", "Experiments show it does.", ["Experiments on CIFAR-10 show it does"])]}
    result, _ = _run(GOOD_S1, dropped)
    second = [u for u in result.units if u.sentence_id == 2]
    assert second[0].fallback and second[0].text == S2
    assert any("not covered" in w for w in result.warnings)


def test_invalid_json_twice_falls_back_for_every_sentence():
    llm = FakeLLM("not json at all")
    result, _ = _run(llm=llm)

    assert llm.calls == 2
    assert [u.text for u in result.units] == [S1, S2]
    assert all(u.fallback for u in result.units)
    assert result.diagnostics["gate_pass_rate"] == 0.0
    assert any("unusable" in w for w in result.warnings)


def test_missing_sentence_id_is_retried_once():
    llm = FakeLLM([GOOD_S1], [GOOD_S1, GOOD_S2])
    result, _ = _run(llm=llm)

    assert llm.calls == 2
    assert [u.unit_id for u in result.units] == ["s1.1", "s1.2", "s2.1"]
    assert result.warnings == []


def test_unknown_or_duplicate_sentence_ids_are_rejected():
    llm = FakeLLM([GOOD_S1, GOOD_S1, GOOD_S2])
    result, _ = _run(llm=llm)
    assert llm.calls == 2 and all(u.fallback for u in result.units)


def test_empty_abstract_makes_no_call():
    llm = FakeLLM("{}")
    result = decompose_abstract("p1", "   ", _settings(), llm=llm)
    assert result.units == [] and llm.calls == 0


def test_cache_hit_skips_the_llm_and_prompt_version_changes_the_key(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    llm = FakeLLM([GOOD_S1, GOOD_S2])

    first = decompose_abstract("p1", ABSTRACT, settings, llm=llm)
    again = decompose_abstract("p2", ABSTRACT, settings, llm=llm)
    assert llm.calls == 1
    assert [u.text for u in again.units] == [u.text for u in first.units]
    assert all(u.paper_id == "p2" for u in again.units)

    monkeypatch.setattr(units_module, "UNITS_PROMPT_VERSION", "v-next")
    decompose_abstract("p1", ABSTRACT, settings, llm=llm)
    assert llm.calls == 2


def test_corrupt_cache_is_a_miss_with_a_warning(tmp_path):
    settings = _settings(tmp_path)
    (tmp_path / "units.json").write_text("{broken", encoding="utf-8")
    result = decompose_abstract("p1", ABSTRACT, settings, llm=FakeLLM([GOOD_S1, GOOD_S2]))
    assert any("cache unreadable" in w for w in result.warnings)
    assert len(result.units) == 3


def test_prompt_lists_every_sentence_with_its_id():
    prompts: list[str] = []

    def llm(prompt: str) -> str:
        prompts.append(prompt)
        return json.dumps({"sentences": [GOOD_S1, GOOD_S2]})

    decompose_abstract("p1", ABSTRACT, _settings(), llm=llm)
    assert f"[s1] {S1}" in prompts[0] and f"[s2] {S2}" in prompts[0]
    assert "<<SENTENCES>>" not in prompts[0]


def test_word_forms_match_common_inflections():
    vocabulary = _vocabulary("The models improved accuracy and uses attention.")
    assert _forms("model") & vocabulary
    assert _forms("improves") & vocabulary
    assert _forms("use") & vocabulary
    assert not (_forms("robustness") & vocabulary)
    assert not (_forms("6") & _vocabulary("accuracy by 5%"))


def test_check_sentence_gate_is_pure_and_returns_spans():
    drafts = [UnitDraft(id="s1.1", text="We propose X.", **{"from": ["We propose X"]})]
    reasons, spans = check_sentence_gate("We propose X.", "We propose X.", drafts)
    assert reasons == [] and spans == [[(0, 12)]]


def test_fragments_match_across_hard_line_breaks_and_keep_exact_offsets():
    abstract = "We propose X, which\nimproves accuracy\n by 5%. " + S2
    wrapped = {
        "id": "s1",
        "units": [
            _unit("s1.1", "We propose X.", ["We propose X"]),
            _unit(
                "s1.2",
                "X improves accuracy by 5%.",
                ["improves accuracy by 5%"],  # the LLM replaced the line breaks with single spaces
                {"to": "s1.1", "marker": "which improves", "relation": "Elaboration"},
            ),
        ],
    }
    llm = FakeLLM([wrapped, GOOD_S2])
    result = decompose_abstract("p1", abstract, _settings(), llm=llm)

    assert result.warnings == [] and result.diagnostics["gate_pass_rate"] == 1.0
    second = result.units[1]
    assert not second.fallback
    assert [abstract[a:b] for a, b in second.from_spans] == ["improves accuracy\n by 5%"]
    assert result.units[0].parent_start == 0 and abstract[: result.units[0].parent_end].endswith("5%.")


def test_whitespace_tolerance_does_not_accept_different_words():
    reasons, spans = check_sentence_gate(
        "We propose\nX.", "We propose\nX.", [UnitDraft(id="s1.1", text="We propose X.", **{"from": ["We propose Y"]})]
    )
    assert any("fragment not in sentence" in r for r in reasons)
    reasons, spans = check_sentence_gate(
        "We propose\nX.", "We propose\nX.", [UnitDraft(id="s1.1", text="We propose X.", **{"from": ["We propose X"]})]
    )
    assert reasons == [] and spans == [[(0, 12)]]
