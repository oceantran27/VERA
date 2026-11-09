from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.config import Settings
from app.models import Paper
from app.services.outline import (
    CLUSTER_NEIGHBOURS,
    CLUSTER_RESOLUTION,
    CLUSTER_SEED,
    embed_papers,
    group_papers,
    paper_embedding_texts,
)

# The paper sets are the real input of the OARelatedWork dev targets (the cited papers of each target with their
# abstracts, `scripts/oarw_prepare.py`); the grouping reads nothing else, so no earlier phase has to be mocked. The data
# is not in git, so the tests skip when it is absent.
PAPERS_FILE = Path(__file__).resolve().parents[1] / "data" / "oarw" / "sample" / "papers.json"

pytestmark = pytest.mark.skipif(not PAPERS_FILE.exists(), reason="data/oarw/sample/papers.json is not available")


@pytest.fixture(scope="module")
def targets() -> list[tuple[list[Paper], np.ndarray]]:
    raw = json.loads(PAPERS_FILE.read_text(encoding="utf-8"))
    settings = Settings()
    result = []
    for papers in raw.values():
        paper_list = [Paper(**paper) for paper in papers]
        embeddings = embed_papers(paper_list, settings)
        result.append((paper_list, embeddings @ embeddings.T))
    return result


def _years(papers: list[Paper]) -> list:
    return [paper.year for paper in papers]


def test_embedding_text_is_title_then_abstract(targets) -> None:
    paper = targets[0][0][0]
    assert paper_embedding_texts([paper])[0] == f"{paper.title}. {paper.abstract}".strip()


@pytest.mark.parametrize("neighbours", [1, 3, 5])
def test_every_paper_in_exactly_one_group_within_the_bound(targets, neighbours: int) -> None:
    for papers, similarity in targets:
        groups, diagnostics = group_papers(similarity, _years(papers), neighbours=neighbours)
        placed = [index for group in groups for index in group]
        assert sorted(placed) == list(range(len(papers)))  # no paper left out, none twice
        assert 1 <= len(groups) <= max(1, len(papers) // 2)
        assert all(group == sorted(group) for group in groups)
        if len(groups) > 1:
            assert all(len(group) >= 2 for group in groups)  # a one-paper group is merged into its closest group
        assert diagnostics["groups"] == [len(group) for group in groups]


def test_same_input_and_seed_give_the_same_groups(targets) -> None:
    for papers, similarity in targets:
        first = group_papers(similarity, _years(papers))
        second = group_papers(similarity, _years(papers))
        assert first == second
        assert first[1]["neighbours"] == CLUSTER_NEIGHBOURS
        assert first[1]["resolution"] == CLUSTER_RESOLUTION
        assert first[1]["seed"] == CLUSTER_SEED


def test_groups_are_ordered_by_mean_year_then_size(targets) -> None:
    for papers, similarity in targets:
        years = _years(papers)
        groups, _ = group_papers(similarity, years)

        def mean_year(group: list[int]) -> float:
            known = [years[i] for i in group if years[i] is not None]
            return sum(known) / len(known) if known else float("inf")

        keys = [(mean_year(group), -len(group), group[0]) for group in groups]
        assert keys == sorted(keys)


def test_a_single_paper_is_one_group(targets) -> None:
    papers, similarity = targets[0]
    groups, _ = group_papers(similarity[:1, :1], _years(papers)[:1])
    assert groups == [[0]]


def test_no_paper_gives_no_group(targets) -> None:
    papers, similarity = targets[0]
    assert group_papers(similarity[:0, :0], []) == ([], {})


# --- cluster outline without the LLM: cards, the fallback names and the build path with a namer that fails -------------
import asyncio  # noqa: E402

from app.models import OutlineGroupNameDraft, OutlineGroupsDraft  # noqa: E402
from app.services.outline import (  # noqa: E402
    CLUSTER_CARD_SENTENCES,
    CLUSTER_FALLBACK_QUESTION,
    CLUSTER_OUTLINE_ATTEMPTS,
    build_cluster_outline,
    build_group_cards,
    fallback_group_names,
    group_name_faults,
)


def test_cards_show_the_original_first_sentences(targets) -> None:
    papers, similarity = targets[0]
    groups, _ = group_papers(similarity, _years(papers))
    cards = build_group_cards(groups, papers)
    assert [card["id"] for card in cards] == list(range(1, len(groups) + 1))
    for card, group in zip(cards, groups):
        assert [member["title"] for member in card["papers"]] == [papers[i].title for i in group]
        for member, index in zip(card["papers"], group):
            assert len(member["sentences"]) <= CLUSTER_CARD_SENTENCES
            assert all(sentence in papers[index].abstract for sentence in member["sentences"])  # nothing is rewritten


def test_fallback_names_use_a_title_of_the_group(targets) -> None:
    papers, similarity = targets[0]
    groups, _ = group_papers(similarity, _years(papers))
    names = fallback_group_names(groups, similarity, papers)
    assert len(names) == len(groups)
    for (name, question), group in zip(names, groups):
        assert name in {papers[i].title for i in group}
        assert question == CLUSTER_FALLBACK_QUESTION


def test_name_faults_flag_missing_empty_and_repeated_entries(targets) -> None:
    papers, similarity = targets[0]
    groups, _ = group_papers(similarity, _years(papers))
    names = fallback_group_names(groups, similarity, papers)
    entries = [OutlineGroupNameDraft(id=n, name=name, question=question) for n, (name, question) in enumerate(names, start=1)]
    assert group_name_faults(OutlineGroupsDraft(groups=entries), len(groups)) == []
    assert group_name_faults(OutlineGroupsDraft(groups=entries[:-1]), len(groups))  # an id is missing
    assert group_name_faults(OutlineGroupsDraft(groups=entries[:-1] + [entries[-1].model_copy(update={"name": " "})]), len(groups))
    if len(entries) > 1:
        repeated = entries[:-1] + [entries[-1].model_copy(update={"name": entries[0].name.upper()})]
        assert group_name_faults(OutlineGroupsDraft(groups=repeated), len(groups))


def test_failing_namer_gives_a_valid_outline_with_fallback_names(targets) -> None:
    calls: list[str | None] = []

    def failing_namer(question, cards, correction=None):
        calls.append(correction)
        raise ValueError("no usable answer")

    for papers, _ in targets:
        calls.clear()
        settings = Settings().model_copy(update={"outline_cache_path": None})
        outline = asyncio.run(build_cluster_outline("question", papers, [], settings, namer=failing_namer))
        placed = [paper_id for section in outline.sections for paper_id in section.paper_ids]
        assert sorted(placed) == sorted(paper.id for paper in papers)  # every paper once, no empty section
        assert all(section.paper_ids for section in outline.sections)
        assert outline.diagnostics["naming_fallback"] is True and outline.diagnostics["attempts"] == CLUSTER_OUTLINE_ATTEMPTS
        assert len(calls) == CLUSTER_OUTLINE_ATTEMPTS
        assert any("fallback names" in warning for warning in outline.warnings)
