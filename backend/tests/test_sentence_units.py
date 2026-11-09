from __future__ import annotations

import json
from pathlib import Path
import pytest

from app.services.sentence_units import sentences_as_units
from app.utils.sentence_splitter import split_abstract_into_sentences

S1 = "We propose X, which improves accuracy by 5%."
S2 = "Experiments on CIFAR-10 show it does not overfit."
ABSTRACT = f"{S1} {S2}"


def test_sentences_as_units_basic() -> None:
    units = sentences_as_units("p1", ABSTRACT)
    assert len(units) == 2
    assert [u.unit_id for u in units] == ["s1.1", "s2.1"]
    assert [u.sentence_id for u in units] == [1, 2]
    assert units[0].text == S1
    assert units[1].text == S2
    assert ABSTRACT[units[0].parent_start : units[0].parent_end] == S1
    assert ABSTRACT[units[1].parent_start : units[1].parent_end] == S2
    assert all(u.paper_id == "p1" for u in units)


def test_sentences_as_units_empty_abstract() -> None:
    assert sentences_as_units("p1", "") == []
    assert sentences_as_units("p1", "   ") == []


def test_sentences_as_units_keeps_every_original_sentence() -> None:
    papers_file = Path(__file__).resolve().parents[1] / "data" / "oarw" / "sample" / "papers.json"
    if not papers_file.exists():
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
