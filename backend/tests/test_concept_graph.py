from __future__ import annotations

import json
import re

from app.config import Settings
from app.models import EntityMention, SentenceUnit
from app.services import concept_graph as graph_module
from app.services.concept_graph import _cache_key, _mark, build_concept_graph


def _settings(tmp_path=None) -> Settings:
    cache = str(tmp_path / "concepts.json") if tmp_path is not None else None
    return Settings(llm_api_key="test-key", concepts_cache_path=cache)


def _unit(paper_id: str, text: str, mentions: list[tuple[str, str]], unit_id: str = "s1.1") -> SentenceUnit:
    found = []
    for term, kind in mentions:
        start = text.index(term)
        found.append(EntityMention(text=term, entity_type=kind, span=(start, start + len(term))))
    return SentenceUnit(
        unit_id=unit_id, paper_id=paper_id, sentence_id=1, parent_start=0, parent_end=len(text), text=text, mentions=found
    )


P1_TEXT = "We tag entities with a CRF model over BERT features for named entity recognition."
P2_TEXT = "A CRF tagger beats a neural language model on named-entity recognition."


def _papers() -> dict[str, list[SentenceUnit]]:
    return {
        "p1": [_unit("p1", P1_TEXT, [("CRF model", "Method"), ("BERT", "Method"), ("named entity recognition", "Task")])],
        "p2": [
            _unit(
                "p2",
                P2_TEXT,
                [("CRF tagger", "Method"), ("neural language model", "Method"), ("named-entity recognition", "Task")],
            )
        ],
    }


# Method mention ids: CRF model 1, BERT 2, CRF tagger 3, neural language model 4. Task ids: 1 (p1), 2 (p2).
METHOD_GOOD = {
    "concepts": [
        {"id": "c1", "name": "CRF model", "mentions": [1, 3], "parents": []},
        {"id": "c2", "name": "neural language model", "mentions": [4], "parents": []},
        {"id": "c3", "name": "BERT", "mentions": [2], "parents": ["c2"]},
    ]
}
TASK_GOOD = {"concepts": [{"id": "c1", "name": "named entity recognition", "mentions": [1, 2], "parents": []}]}


class FakeLLM:
    """Answers per entity type (read from the prompt); the last answer of a type repeats."""

    def __init__(self, method=None, task=None):
        self.answers = {"Method": list(method or [METHOD_GOOD]), "Task": list(task or [TASK_GOOD])}
        self.prompts: dict[str, list[str]] = {"Method": [], "Task": []}

    def __call__(self, prompt: str) -> str:
        kind = "Method" if "Every Method mention" in prompt else "Task"
        self.prompts[kind].append(prompt)
        answers = self.answers[kind]
        answer = answers[min(len(self.prompts[kind]) - 1, len(answers) - 1)]
        return answer if isinstance(answer, str) else json.dumps(answer)


def _by_name(result):
    return {c.concept_id: c for c in result.concepts}


def test_mark_wraps_one_type_and_shares_ids_per_paper_and_string():
    units = _papers()
    units["p1"].append(_unit("p1", "BERT is reused here.", [("BERT", "Method")], unit_id="s2.1"))
    marked = _mark(units, "Method")

    assert marked.lines[0].text == (
        'We tag entities with a <m id="1">CRF model</m> over <m id="2">BERT</m> features for named entity recognition.'
    )
    assert marked.lines[1].text == '<m id="2">BERT</m> is reused here.'  # same (paper, string): same id
    assert marked.lines[2].text.startswith('A <m id="3">CRF tagger</m> beats a <m id="4">neural language model</m>')
    assert "<m" not in marked.lines[2].text.split("on ")[1]  # the Task mention stays plain text
    assert len(marked.occurrences[2]) == 2


def test_graph_clusters_parents_definitions_and_concept_ids_on_mentions():
    llm = FakeLLM()
    result = build_concept_graph(_papers(), _settings(), llm=llm)

    assert not result.graph_dropped and not result.warnings
    concepts = _by_name(result)
    assert set(concepts) == {"method-1", "method-2", "method-3", "task-1"}
    assert [m.text for m in concepts["method-1"].member_mentions] == ["CRF model", "CRF tagger"]
    assert concepts["method-3"].parent_concept_ids == ["method-2"]
    assert concepts["method-1"].definition == P1_TEXT  # verbatim unit text of the first member mention
    assert concepts["task-1"].definition == P1_TEXT

    ids = {(u.paper_id, m.text): m.concept_id for u in result.units for m in u.mentions}
    assert ids[("p1", "BERT")] == "method-3"
    assert ids[("p2", "CRF tagger")] == "method-1"
    assert ids[("p2", "named-entity recognition")] == "task-1"
    for unit in result.units:
        for mention in unit.mentions:
            assert unit.text[mention.span[0] : mention.span[1]] == mention.text
    assert result.diagnostics["shared_concepts"] == 2
    assert len(llm.prompts["Method"]) == 1 and len(llm.prompts["Task"]) == 1


def test_graph_accepts_direct_json_array_output():
    # Directly returned JSON array instead of {"concepts": [...]}
    method_array = [
        {"id": "c1", "name": "CRF model", "mentions": [1, 3], "parents": []},
        {"id": "c2", "name": "neural language model", "mentions": [4], "parents": []},
        {"id": "c3", "name": "BERT", "mentions": [2], "parents": ["c2"]},
    ]
    task_array = [{"id": "c1", "name": "named entity recognition", "mentions": [1, 2], "parents": []}]
    llm = FakeLLM(method=[method_array], task=[task_array])
    result = build_concept_graph(_papers(), _settings(), llm=llm)

    assert not result.graph_dropped and not result.warnings
    concepts = _by_name(result)
    assert set(concepts) == {"method-1", "method-2", "method-3", "task-1"}
    assert [m.text for m in concepts["method-1"].member_mentions] == ["CRF model", "CRF tagger"]
    assert concepts["method-3"].parent_concept_ids == ["method-2"]


def test_validation_repairs_and_counts_bad_answers():
    method = {
        "concepts": [
            {"id": "c1", "name": "CRF family", "mentions": [1, 3, 99], "parents": []},
            {"id": "c2", "name": "BERT", "mentions": [2, 3, 4], "parents": ["c2", "zzz", "c1", "c1"]},
            {"id": "c3", "name": "unused", "mentions": [], "parents": []},
        ]
    }
    result = build_concept_graph(_papers(), _settings(), llm=FakeLLM(method=[method]))

    concepts = _by_name(result)
    assert [c.concept_id for c in concepts.values() if c.concept_id.startswith("method")] == ["method-1", "method-2"]
    assert concepts["method-1"].member_mentions[0].text == "CRF model"
    assert {m.text for m in concepts["method-1"].member_mentions} == {"CRF model", "CRF tagger"}  # name fixed, 3 not stolen
    assert concepts["method-2"].parent_concept_ids == ["method-1"]  # self, unknown and repeated parents dropped
    counters = result.diagnostics["method"]
    assert counters["unknown_id"] == 1
    assert counters["duplicate_id"] == 1
    assert counters["empty_concept"] == 1
    assert counters["name_fixed"] == 1
    assert counters["bad_parent"] == 2


def test_cycle_is_broken_by_removing_the_edge_that_closes_it():
    method = {
        "concepts": [
            {"id": "c1", "name": "CRF model", "mentions": [1, 3], "parents": ["c2"]},
            {"id": "c2", "name": "neural language model", "mentions": [4, 2], "parents": ["c1"]},
        ]
    }
    result = build_concept_graph(_papers(), _settings(), llm=FakeLLM(method=[method]))

    concepts = _by_name(result)
    assert concepts["method-1"].parent_concept_ids == ["method-2"]
    assert concepts["method-2"].parent_concept_ids == []
    assert result.diagnostics["method"]["cycle_edges"] == 1
    assert any("cycle" in w for w in result.warnings)


def test_missing_ids_are_re_asked_once_with_only_their_units_and_the_existing_concepts():
    first = {"concepts": [{"id": "c1", "name": "CRF model", "mentions": [1, 3], "parents": []}]}
    reask = {
        "concepts": [
            {"id": "c1", "name": "CRF model", "mentions": [2], "parents": []},  # joins the existing concept
            {"id": "c7", "name": "neural language model", "mentions": [4], "parents": ["c1"]},
        ]
    }
    llm = FakeLLM(method=[first, reask])
    result = build_concept_graph(_papers(), _settings(), llm=llm)

    assert len(llm.prompts["Method"]) == 2
    second = llm.prompts["Method"][1]
    assert "EXISTING CONCEPTS" in second and "- c1: CRF model" in second
    assert "The marked ids to place are: 2, 4." in second
    assert "Paper 1" in second and "Paper 2" in second
    concepts = _by_name(result)
    assert {m.text for m in concepts["method-1"].member_mentions} == {"CRF model", "CRF tagger", "BERT"}
    assert concepts["method-2"].parent_concept_ids == ["method-1"]
    assert result.diagnostics["method"]["missing_first_pass"] == 2
    assert result.diagnostics["method"]["missing_after_reask"] == 0
    assert not result.graph_dropped


def test_ids_still_missing_after_the_re_ask_become_singleton_concepts():
    first = {"concepts": [{"id": "c1", "name": "CRF model", "mentions": [1, 3], "parents": []}]}
    llm = FakeLLM(method=[first, "not json at all"])
    result = build_concept_graph(_papers(), _settings(), llm=llm)

    assert len(llm.prompts["Method"]) == 2  # one re-ask only
    concepts = _by_name(result)
    assert [m.text for m in concepts["method-2"].member_mentions] == ["BERT"]
    assert [m.text for m in concepts["method-3"].member_mentions] == ["neural language model"]
    assert concepts["method-2"].parent_concept_ids == [] and concepts["method-3"].parent_concept_ids == []
    assert result.diagnostics["method"]["missing_after_reask"] == 2
    assert result.diagnostics["method"]["reask_failed"] is True
    assert not result.graph_dropped
    assert any("singleton" in w for w in result.warnings)


def test_an_answer_that_places_nothing_counts_as_a_failed_attempt():
    llm = FakeLLM(method=[{"concepts": []}, METHOD_GOOD])
    result = build_concept_graph(_papers(), _settings(), llm=llm)

    assert len(llm.prompts["Method"]) == 2
    assert not result.graph_dropped
    assert "method-3" in _by_name(result)


def test_two_failed_attempts_in_either_call_drop_the_whole_graph():
    papers = _papers()
    llm = FakeLLM(method=["no json", "{broken"])
    result = build_concept_graph(papers, _settings(), llm=llm)

    assert result.graph_dropped
    assert result.concepts == []
    assert len(llm.prompts["Method"]) == 2
    assert [u.mentions for u in result.units] == [u.mentions for p in papers.values() for u in p]
    assert all(m.concept_id is None for u in result.units for m in u.mentions)
    assert any("dropped" in w for w in result.warnings)


def test_a_type_without_mentions_makes_no_call():
    papers = {"p1": [_unit("p1", P1_TEXT, [("CRF model", "Method")])]}
    llm = FakeLLM(method=[{"concepts": [{"id": "c1", "name": "CRF model", "mentions": [1], "parents": []}]}])
    result = build_concept_graph(papers, _settings(), llm=llm)

    assert llm.prompts["Task"] == []
    assert [c.concept_id for c in result.concepts] == ["method-1"]


def test_cache_hit_makes_no_call_keeps_ids_and_a_new_prompt_version_misses(tmp_path, monkeypatch):
    first = build_concept_graph(_papers(), _settings(tmp_path), llm=FakeLLM())

    def forbidden(prompt: str) -> str:
        raise AssertionError("cache hit must not call the LLM")

    again = build_concept_graph(_papers(), _settings(tmp_path), llm=forbidden)
    assert [c.model_dump() for c in again.concepts] == [c.model_dump() for c in first.concepts]
    assert again.diagnostics["method"]["cache_hit"] is True

    monkeypatch.setattr(graph_module, "CONCEPTS_PROMPT_VERSION", "v-next")
    llm = FakeLLM()
    build_concept_graph(_papers(), _settings(tmp_path), llm=llm)
    assert len(llm.prompts["Method"]) == 1


def test_two_type_strings_are_reported():
    papers = {
        "p1": [_unit("p1", "Parsing with a parser.", [("Parsing", "Task")])],
        "p2": [_unit("p2", "Parsing is our method.", [("Parsing", "Method")])],
    }
    llm = FakeLLM(
        method=[{"concepts": [{"id": "c1", "name": "Parsing", "mentions": [1], "parents": []}]}],
        task=[{"concepts": [{"id": "c1", "name": "Parsing", "mentions": [1], "parents": []}]}],
    )
    result = build_concept_graph(papers, _settings(), llm=llm)

    assert result.diagnostics["two_type_strings"] == ["Parsing"]


# --- blocks (DEC-ARCH-28) ---


def _many(count: int) -> dict[str, list[SentenceUnit]]:
    """One paper, `count` units, unit i holds the Method mention `m{i}` (mention id i)."""
    return {
        "p1": [_unit("p1", f"We use m{i} here.", [(f"m{i}", "Method")], unit_id=f"s{i}.1") for i in range(1, count + 1)]
    }


def _block_settings(size: int, tmp_path=None) -> Settings:
    cache = str(tmp_path / "concepts.json") if tmp_path is not None else None
    return Settings(llm_api_key="test-key", concepts_cache_path=cache, concepts_block_size=size)


class BlockLLM:
    """Places every id of the prompt in its own new concept `k{call}-{id}`."""

    def __init__(self):
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        ids = [int(i) for i in re.search(r"ids to place are: ([0-9, ]+)\.", prompt).group(1).split(", ")]
        call = len(self.prompts)
        return json.dumps(
            {"concepts": [{"id": f"k{call}-{i}", "name": f"m{i}", "mentions": [i], "parents": []} for i in ids]}
        )


class ScriptedLLM:
    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        answer = self.answers[len(self.prompts) - 1]
        return answer if isinstance(answer, str) else json.dumps(answer)


def _one(concept_id: str, name: str, mentions: list[int], parents: list[str] | None = None) -> dict:
    return {"id": concept_id, "name": name, "mentions": mentions, "parents": parents or []}


def test_many_mentions_are_split_into_blocks_that_see_the_concepts_built_so_far():
    llm = BlockLLM()
    result = build_concept_graph(_many(250), _block_settings(100), llm=llm)

    assert len(llm.prompts) == 3
    assert "EXISTING CONCEPTS" not in llm.prompts[0]
    assert "EXISTING CONCEPTS" in llm.prompts[1] and "- k1-1: m1" in llm.prompts[1]
    assert "- k2-101: m101" in llm.prompts[2]
    assert ">m101<" in llm.prompts[1] and ">m5<" not in llm.prompts[1]  # only the units of the block
    assert "Other marked ids in the text belong to other blocks" in llm.prompts[1]
    assert len(result.concepts) == 250 and not result.graph_dropped and not result.warnings
    assert sorted(m.concept_id for u in result.units for m in u.mentions) == sorted(c.concept_id for c in result.concepts)
    assert result.diagnostics["method"]["blocks"] == 3 and result.diagnostics["method"]["calls"] == 3


def test_block_size_zero_is_one_call_per_type():
    llm = BlockLLM()
    result = build_concept_graph(_many(250), _block_settings(0), llm=llm)

    assert len(llm.prompts) == 1 and len(result.concepts) == 250
    assert result.diagnostics["method"]["blocks"] == 1


def test_a_later_block_joins_an_existing_concept_by_repeating_its_id():
    llm = ScriptedLLM(
        [
            {"concepts": [_one("c1", "m1", [1]), _one("c2", "m2", [2])]},
            {"concepts": [_one("c1", "m1", [3]), _one("c3", "m4", [4], ["c2"])]},
        ]
    )
    result = build_concept_graph(_many(4), _block_settings(2), llm=llm)

    concepts = _by_name(result)
    assert [m.text for m in concepts["method-1"].member_mentions] == ["m1", "m3"]
    assert [m.text for m in concepts["method-2"].member_mentions] == ["m2"]
    assert concepts["method-3"].parent_concept_ids == ["method-2"]  # a parent may be an earlier block's concept
    assert not result.graph_dropped


def test_a_failing_later_block_leaves_singletons_and_does_not_drop_the_graph():
    llm = ScriptedLLM(
        [{"concepts": [_one("c1", "m1", [1])]}, "no json", "{broken", {"concepts": [_one("c3", "m3", [3])]}]
    )
    result = build_concept_graph(_many(3), _block_settings(1), llm=llm)

    assert not result.graph_dropped and len(llm.prompts) == 4
    assert [m.text for c in result.concepts for m in c.member_mentions] == ["m1", "m3", "m2"]  # singletons come last
    assert result.diagnostics["method"]["blocks_failed"] == 1
    assert result.diagnostics["method"]["missing_after_reask"] == 1
    assert any("block 2 of 3" in w for w in result.warnings)


def test_a_failing_first_block_drops_the_graph():
    llm = ScriptedLLM(["no json", "{broken"])
    result = build_concept_graph(_many(2), _block_settings(1), llm=llm)

    assert result.graph_dropped and result.concepts == []
    assert len(llm.prompts) == 2  # the later block is never tried
    assert any("dropped" in w for w in result.warnings)


def test_a_missing_id_inside_a_block_is_re_asked_with_that_blocks_ids_only():
    llm = ScriptedLLM(
        [
            {"concepts": [_one("c1", "m1", [1])]},
            {"concepts": [_one("c2", "m2", [2])]},  # block 2 answers 3 only, 4 is missing
            {"concepts": [_one("c3", "m3", [3])]},
            {"concepts": [_one("c4", "m4", [4])]},
        ]
    )
    # blocks [1, 2] and [3, 4]; block 1 misses id 2
    result = build_concept_graph(_many(4), _block_settings(2), llm=llm)

    assert "The marked ids to place are: 2." in llm.prompts[1]
    assert "The marked ids to place are: 3, 4." in llm.prompts[2]
    assert result.diagnostics["method"]["missing_first_pass"] == 1 + 1
    assert result.diagnostics["method"]["missing_after_reask"] == 0


def test_block_size_is_part_of_the_cache_key_and_a_changed_size_misses(tmp_path):
    marked = _mark(_many(4), "Method")
    assert _cache_key("m", "Method", marked, 100) != _cache_key("m", "Method", marked, 0)

    first = BlockLLM()
    build_concept_graph(_many(4), _block_settings(100, tmp_path), llm=first)
    again = BlockLLM()
    build_concept_graph(_many(4), _block_settings(100, tmp_path), llm=again)
    other = BlockLLM()
    build_concept_graph(_many(4), _block_settings(2, tmp_path), llm=other)

    assert len(first.prompts) == 1 and again.prompts == [] and len(other.prompts) == 2
