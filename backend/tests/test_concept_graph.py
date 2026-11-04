from __future__ import annotations

import json
import re

from app.config import Settings
from app.models import EntityMention, SentenceUnit
from app.services import concept_graph as graph_module
from app.services.concept_graph import _cache_key, _mark, build_concept_graph


def _settings(tmp_path=None) -> Settings:
    cache = str(tmp_path / "concepts.json") if tmp_path is not None else None
    return Settings(llm_api_key="test-key", concepts_cache_path=cache, concepts_two_step=False, concepts_pregroup=False)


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
    return Settings(
        llm_api_key="test-key", concepts_cache_path=cache, concepts_block_size=size, concepts_two_step=False, concepts_pregroup=False
    )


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


# --- Pre-grouping (DEC-ARCH-29, design 3.2a): real P0c-P2 output of the Q04 run, skipped when that run is absent ---


def _q04_units_by_paper() -> dict[str, list[SentenceUnit]]:
    import sqlite3
    from pathlib import Path

    import pytest

    from app.models import ResearchReport

    db = Path(__file__).resolve().parents[1] / "data" / "bench_vera-core_q04_new_prompts.db"
    if not db.exists():
        pytest.skip("saved Q04 run not available")
    report = ResearchReport.model_validate_json(sqlite3.connect(db).execute("select payload from reports").fetchone()[0])
    by_paper: dict[str, list[SentenceUnit]] = {}
    for unit in report.units:
        by_paper.setdefault(unit.paper_id, []).append(unit.model_copy(update={"mentions": [m.model_copy(update={"concept_id": None}) for m in unit.mentions]}))
    return by_paper


def test_pregroup_gives_one_id_to_a_task_and_its_abbreviation_across_papers():
    from app.services.concept_graph import _key

    units = _q04_units_by_paper()
    plain, grouped = _mark(units, "Task"), _mark(units, "Task", pregroup=True)

    assert plain.merged == 0 and grouped.merged > 0
    assert len(grouped.occurrences) == len(plain.occurrences) - grouped.merged

    absa = {"aspect based sentiment analysis", "absa"}
    ids = {mention_id for mention_id, occs in grouped.occurrences.items() if any(_key(o[2].text) in absa for o in occs)}
    assert len(ids) == 1  # every spelling of the question's own task is one id, in every paper
    (absa_id,) = ids
    assert {o[0] for o in grouped.occurrences[absa_id]} >= {"2404.03259v3"} or len({o[0] for o in grouped.occurrences[absa_id]}) > 5
    assert len({_key(o[2].text) for o in grouped.occurrences[absa_id]} - absa) == 0


def test_pregroup_only_joins_an_abbreviation_with_its_expansion_and_keeps_every_mention_verbatim():
    from app.services.concept_graph import _key

    units = _q04_units_by_paper()
    for kind in ("Method", "Task"):
        marked = _mark(units, kind, pregroup=True)
        for mention_id, occs in marked.occurrences.items():
            keys = {_key(o[2].text) for o in occs}
            assert len(keys) == 1 or any(" " not in key for key in keys), (kind, keys)  # an abbreviation bridges the spellings
            for _, _, mention, unit_text in occs:
                assert unit_text[mention.span[0] : mention.span[1]] == mention.text
        flat = [unit for paper_units in units.values() for unit in paper_units]
        assert [re.sub(r"</?m[^>]*>", "", line.text) for line in marked.lines] == [unit.text for unit in flat]


def test_pregroup_graph_puts_all_absa_mentions_in_one_concept_and_tells_the_model_about_shared_ids():
    units = _q04_units_by_paper()
    prompts: list[str] = []

    def one_concept_per_id(prompt: str) -> str:
        prompts.append(prompt)
        ids = [int(i) for i in re.search(r"ids to place are: ([0-9, ]+)\.", prompt).group(1).split(",")]
        return json.dumps([{"id": f"c{i}", "name": "x", "mentions": [i], "parents": []} for i in ids])

    settings = Settings(llm_api_key="test-key", concepts_cache_path=None, concepts_pregroup=True, concepts_two_step=False)
    result = build_concept_graph(units, settings, llm=one_concept_per_id)

    assert not result.graph_dropped
    absa_concepts = {
        m.concept_id
        for u in result.units
        for m in u.mentions
        if m.entity_type == "Task" and m.text in {"ABSA", "Aspect-Based Sentiment Analysis (ABSA)", "Aspect-based sentiment analysis"}
    }
    assert len(absa_concepts) == 1
    assert result.diagnostics["task"]["pregroup_merged"] > 0
    assert all("share one id" in prompt for prompt in prompts)
    for unit in result.units:
        for mention in unit.mentions:
            assert unit.text[mention.span[0] : mention.span[1]] == mention.text


# --- Two-step graph (DEC-ARCH-30, design 3.3b): real Q04 units, scripted model answers ---


class TwoStepLLM:
    """Cluster calls put every id of the prompt in its own concept named after its tagged text; the tree call links the
    first concept to the second and the second back to the first (a cycle), plus an unknown id."""

    def __init__(self, tree_fails: bool = False):
        self.cluster: list[str] = []
        self.tree: list[str] = []
        self.tree_fails = tree_fails

    def __call__(self, prompt: str) -> str:
        if "link every concept" in prompt:
            self.tree.append(prompt)
            if self.tree_fails:
                return "not json"
            items = json.loads(prompt.split("### INPUT\n", 1)[1])
            if len(items) < 2:
                return "[]"
            return json.dumps(
                [
                    {"id": items[0]["id"], "parents": [items[1]["id"], items[0]["id"], "nope"]},
                    {"id": items[1]["id"], "parents": [items[0]["id"]]},
                    {"id": "unknown-9", "parents": [items[0]["id"]]},
                ]
            )
        self.cluster.append(prompt)
        ids = [int(i) for i in re.search(r"ids to place are: ([0-9, ]+)\.", prompt).group(1).split(", ")]
        text = {int(i): t for i, t in re.findall(r'<m id=\\"(\d+)\\">(.*?)</m>', prompt)}
        call = len(self.cluster)
        return json.dumps([{"id": f"k{call}-{i}", "name": text[i], "mentions": [i]} for i in ids])


def _two_step_settings(**extra) -> Settings:
    return Settings(llm_api_key="test-key", concepts_cache_path=None, concepts_two_step=True, concepts_pregroup=False, **extra)


def test_two_step_clusters_in_small_blocks_without_parents_then_links_names_only():
    units = _q04_units_by_paper()
    llm = TwoStepLLM()
    result = build_concept_graph(units, _two_step_settings(), llm=llm)

    method_ids, task_ids = len(_mark(units, "Method").occurrences), len(_mark(units, "Task").occurrences)
    block = graph_module.TWO_STEP_BLOCK_SIZE
    assert not result.graph_dropped
    assert len(llm.cluster) >= -(-method_ids // block) + -(-task_ids // block)  # one call per block, plus re-asks
    assert all("build no hierarchy" in prompt and "parents" not in prompt.split("### 6. OUTPUT FORMAT")[1].split("### 7")[0] for prompt in llm.cluster)
    assert len(llm.tree) == 2  # one call per type
    for prompt in llm.tree:
        listing = prompt.split("### INPUT\n", 1)[1]
        assert "<m id" not in listing and all(set(item) == {"id", "name"} for item in json.loads(listing))
    for kind in ("method", "task"):
        counters = result.diagnostics[kind]
        assert counters["two_step"] and counters["tree_calls"] == 1 and not counters["tree_failed"]
        assert counters["unknown_id"] >= 1 and counters["cycle_edges"] == 1 and counters["bad_parent"] >= 2
        assert counters["tree_links"] == 1
    assert sum(1 for c in result.concepts if c.parent_concept_ids) == 2  # one edge per type survives the repairs


def test_two_step_tree_failure_keeps_the_concepts_without_parents():
    llm = TwoStepLLM(tree_fails=True)
    result = build_concept_graph(_q04_units_by_paper(), _two_step_settings(), llm=llm)

    assert not result.graph_dropped and result.concepts
    assert all(not c.parent_concept_ids for c in result.concepts)
    assert result.diagnostics["method"]["tree_failed"] and result.diagnostics["task"]["tree_failed"]
    assert sum("parent links unusable" in w for w in result.warnings) == 2
    assert len(llm.tree) == 2 * graph_module.CONCEPTS_ATTEMPTS


def test_two_step_has_its_own_cache_entry(tmp_path):
    units = _q04_units_by_paper()
    settings = _two_step_settings().model_copy(update={"concepts_cache_path": str(tmp_path / "concepts.json")})
    first, second = TwoStepLLM(), TwoStepLLM()
    build_concept_graph(units, settings, llm=first)
    build_concept_graph(units, settings, llm=second)
    assert first.cluster and not second.cluster and not second.tree  # cache hit: no call

    one_step = Settings(llm_api_key="test-key", concepts_cache_path=settings.concepts_cache_path, concepts_two_step=False)
    marked = _mark(units, "Task")
    assert _cache_key("m", "Task", marked, 0) != _cache_key("m", "Task", marked, 0, f"two-step-{graph_module.CONCEPTS_TWO_STEP_VERSION}")
    assert one_step.concepts_two_step is False


def test_two_step_block_that_restarts_its_numbering_does_not_join_unrelated_earlier_concepts():
    units = _q04_units_by_paper()
    method_ids = sorted(_mark(units, "Method").occurrences)
    block = graph_module.TWO_STEP_BLOCK_SIZE
    second_block = method_ids[block : 2 * block]
    seen: list[str] = []

    class RestartingLLM(TwoStepLLM):
        def __call__(self, prompt: str) -> str:
            if "link every concept" in prompt or "Every Method mention" not in prompt:
                return super().__call__(prompt)
            seen.append(prompt)
            ids = [int(i) for i in re.search(r"ids to place are: ([0-9, ]+)\.", prompt).group(1).split(", ")]
            # every block names its concepts c1, c2, ... again, as the real model did
            return json.dumps([{"id": f"c{n}", "name": "x", "mentions": [i]} for n, i in enumerate(ids, start=1)])

    result = build_concept_graph(units, _two_step_settings(), llm=RestartingLLM())

    methods = [c for c in result.concepts if c.concept_id.startswith("method-")]
    assert len(seen) >= 2 and "b1-c1" in seen[1]  # the second block sees the first block's concepts under their prefixed ids
    assert len(methods) == len(method_ids)  # all-different answers must stay all-different, not merge by id
    assert all(len(c.member_mentions) >= 1 for c in methods)
    assert second_block  # the real data has a second block


# --- Two-step prompts ts3: few-shot examples obey their own rules; shortlist of earlier concepts (real Q04 units) ---


def _examples(prompt: str) -> list[tuple[str, str, list, list]]:
    """(header, text, input items, output items) of every few-shot example in a prompt template."""
    found = []
    for text in prompt.split("Example ")[1:]:
        match = re.search(r"INPUT:\n(\[.*?\n\])\n(?:Ids in this block:[^\n]*\n)?Output:\n(\[.*?\n\])", text, re.S)
        found.append((text.split("\n", 1)[0], text, json.loads(match.group(1)), json.loads(match.group(2))))
    return found


def test_cluster_prompt_examples_place_every_id_once_with_verbatim_names_and_no_parents():
    examples = _examples(graph_module.CLUSTER_PROMPT)
    assert len(examples) == 3
    for header, text, items, output in examples:
        tagged = {}
        for item in items:
            for mention_id, surface in re.findall(r'<m id="(\d+)">(.*?)</m>', item["text"]):
                tagged[int(mention_id)] = surface
        assert sorted(i for concept in output for i in concept["mentions"]) == sorted(tagged), header
        assert all(set(concept) == {"id", "name", "mentions"} for concept in output), header
        listed = set(re.findall(r"^- (b\d+-c\d+):", text, re.M))
        for concept in output:
            if concept["id"].startswith("b"):  # joins a listed concept: the listed name is repeated
                assert concept["id"] in listed, header
            else:
                assert concept["name"] in {tagged[i] for i in concept["mentions"]}, header


def test_tree_prompt_examples_use_listed_ids_only_direct_parents_and_no_cycle():
    examples = _examples(graph_module.TREE_PROMPT)
    assert len(examples) == 2
    for header, _, items, output in examples:
        ids = {item["id"] for item in items}
        parents = {link["id"]: link["parents"] for link in output}
        assert set(parents) <= ids and all(parents.values()), header

        def ancestors(node: str) -> set[str]:
            seen: set[str] = set()
            stack = list(parents.get(node, []))
            while stack:
                current = stack.pop()
                if current not in seen:
                    seen.add(current)
                    stack.extend(parents.get(current, []))
            return seen

        for child, direct in parents.items():
            assert set(direct) <= ids and child not in direct and child not in ancestors(child), header
            for p in direct:  # direct parents only: no listed parent is an ancestor of another listed parent
                assert all(p == q or p not in ancestors(q) for q in direct), header


def _first_block_state(marked, ids: list[int]) -> dict:
    """What a first clustering block leaves behind: one concept per marked id, named after its first text."""
    return {
        f"b1-c{i}": graph_module._Concept(key=f"b1-c{i}", name=marked.occurrences[i][0][2].text, mentions=[i]) for i in ids
    }


def test_cluster_listing_shortlists_by_shared_words_with_one_verbatim_sentence_each():
    import pytest

    marked = _mark(_q04_units_by_paper(), "Method")
    ids = sorted(marked.occurrences)
    size = graph_module.TWO_STEP_BLOCK_SIZE
    first, later = ids[:size], ids[size : 2 * size]
    state = _first_block_state(marked, first)

    def words(mention_id: int) -> set[str]:
        return set().union(*(graph_module._concept_tokens(occ[2].text) for occ in marked.occurrences[mention_id]))

    pair = next(((l, f) for l in later for f in first if words(l) & words(f)), None)
    if pair is None:
        pytest.skip("no later mention shares a word with an earlier concept in the saved run")
    one, match = pair

    listing = graph_module._cluster_listing(state, marked, [one])
    lines = listing.split("\n")
    assert len(state) > graph_module.CLUSTER_CANDIDATES_PER_ID  # so the list is a real shortlist
    assert 1 <= len(lines) <= graph_module.CLUSTER_CANDIDATES_PER_ID
    assert any(line.startswith(f"- b1-c{match}:") for line in lines) or len(lines) == graph_module.CLUSTER_CANDIDATES_PER_ID
    for line in lines:
        key, rest = line[2:].split(": ", 1)
        mention_id = int(key.split("-c")[1])
        assert words(one) & words(mention_id)  # every listed concept shares a word with the id
        sentence = json.loads(rest.split(" | ", 1)[1])
        assert sentence == marked.occurrences[mention_id][0][3]  # the unit text, verbatim


def test_cluster_listing_shows_every_concept_when_few_and_nothing_when_none():
    marked = _mark(_q04_units_by_paper(), "Method")
    ids = sorted(marked.occurrences)
    block = ids[: graph_module.TWO_STEP_BLOCK_SIZE]
    assert graph_module._cluster_listing({}, marked, block) == ""
    few = _first_block_state(marked, ids[-3:])
    assert len(graph_module._cluster_listing(few, marked, block).split("\n")) == 3


def test_two_step_later_block_prompt_lists_earlier_concepts_with_a_sentence():
    seen: list[str] = []

    class Spy(TwoStepLLM):
        def __call__(self, prompt: str) -> str:
            if "Every Method mention" in prompt and "link every concept" not in prompt:
                seen.append(prompt)
            return super().__call__(prompt)

    build_concept_graph(_q04_units_by_paper(), _two_step_settings(), llm=Spy())

    assert "### INPUT: EXISTING CONCEPTS" not in seen[0]
    listed = seen[1].split("### INPUT: EXISTING CONCEPTS", 1)[1].split("### 4. INSTRUCTION", 1)[0]
    lines = [line for line in listed.split("\n") if line.startswith("- b1-")]
    assert lines and all(' | "' in line for line in lines)


# --- Default configuration (option A, plan.md DEC-ARCH-29/30/31): all three switches are on ---


def test_defaults_turn_on_admission_pregroup_and_the_two_step_graph():
    settings = Settings(llm_api_key="test-key")
    assert settings.mentions_admission and settings.concepts_pregroup and settings.concepts_two_step


def test_default_settings_cluster_the_pregrouped_ids_in_blocks_and_tell_the_model_about_shared_ids():
    units = _q04_units_by_paper()
    llm = TwoStepLLM()
    result = build_concept_graph(units, Settings(llm_api_key="test-key", concepts_cache_path=None), llm=llm)

    assert not result.graph_dropped and llm.tree  # two-step ran
    assert result.diagnostics["task"]["pregroup_merged"] > 0
    assert all("share one id" in prompt for prompt in llm.cluster)
    assert len(_mark(units, "Task", True).occurrences) < len(_mark(units, "Task").occurrences)
