from __future__ import annotations

from unittest.mock import MagicMock

from app.models import CanonicalConcept, Claim, EntityMention, RhetoricalType
from app.services.hierarchy_resolution import CoverageGap, build_coverage_gaps
from app.services.pipeline import GapPhraser


def _concept(name: str, entity_type: str, parents: list[str] | None = None) -> CanonicalConcept:
    return CanonicalConcept(
        member_mentions=[EntityMention(text=name, entity_type=entity_type, span=(0, len(name)))],
        definition=name,
        parent_concept_ids=parents or [],
    )


def _paper(paper_id: str, *concepts: CanonicalConcept) -> Claim:
    entities = [
        EntityMention(text=c.definition, entity_type=c.member_mentions[0].entity_type, span=(0, len(c.definition)), concept_id=c.concept_id)
        for c in concepts
    ]
    return Claim(paper_id=paper_id, text="x", rhetorical_type=RhetoricalType.METHOD, entities=entities)


def _names(gaps: list[CoverageGap]) -> set[tuple[str, str]]:
    return {(g.method_name, g.task_name) for g in gaps}


def test_simple_gap_when_row_and_column_have_other_cells() -> None:
    crf, bert = _concept("CRF", "Method"), _concept("BERT", "Method")
    ner, qa = _concept("NER", "Task"), _concept("QA", "Task")
    claims = [_paper("p1", crf, ner), _paper("p2", bert, ner), _paper("p3", bert, qa)]

    gaps = build_coverage_gaps(claims, [crf, bert, ner, qa], max_gaps=5)

    assert _names(gaps) == {("CRF", "QA")}
    assert gaps[0].other_tasks == ("NER",)
    assert gaps[0].other_methods == ("BERT",)


def test_no_gap_when_child_concept_fills_the_cell() -> None:
    lstm = _concept("LSTM", "Method")
    bilstm = _concept("BiLSTM", "Method", parents=[lstm.concept_id])
    bert = _concept("BERT", "Method")
    ner, qa = _concept("NER", "Task"), _concept("QA", "Task")
    claims = [_paper("p1", lstm, ner), _paper("p2", bilstm, qa), _paper("p3", bert, ner), _paper("p4", bert, qa)]

    gaps = build_coverage_gaps(claims, [lstm, bilstm, bert, ner, qa], max_gaps=5)

    assert ("LSTM", "QA") not in _names(gaps)


def test_no_gap_when_ancestor_method_already_fills_the_cell() -> None:
    lstm = _concept("LSTM", "Method")
    bilstm = _concept("BiLSTM", "Method", parents=[lstm.concept_id])
    ner, qa = _concept("NER", "Task"), _concept("QA", "Task")
    claims = [_paper("p1", lstm, ner), _paper("p2", lstm, qa), _paper("p3", bilstm, ner)]

    gaps = build_coverage_gaps(claims, [lstm, bilstm, ner, qa], max_gaps=5)

    assert ("BiLSTM", "QA") not in _names(gaps)


def test_no_gap_without_another_cell_in_row_or_column() -> None:
    crf, bert = _concept("CRF", "Method"), _concept("BERT", "Method")
    ner, qa = _concept("NER", "Task"), _concept("QA", "Task")
    # CRF only with NER, BERT only with QA: every empty cell has an empty row-or-column partner? No:
    # row CRF has NER filled and column QA has BERT filled, so both gaps exist.
    claims = [_paper("p1", crf, ner), _paper("p2", bert, qa)]
    assert _names(build_coverage_gaps(claims, [crf, bert, ner, qa], max_gaps=5)) == {("CRF", "QA"), ("BERT", "NER")}

    # A method with no filled cell at all (paper has no Task) is never a row of a gap.
    lone = _concept("SVM", "Method")
    claims = [_paper("p1", crf, ner), _paper("p2", lone)]
    assert build_coverage_gaps(claims, [crf, lone, ner, qa], max_gaps=5) == []


def test_ranking_and_cap() -> None:
    a, b = _concept("A", "Method"), _concept("B", "Method")
    t1, t2, t3 = _concept("T1", "Task"), _concept("T2", "Task"), _concept("T3", "Task")
    claims = [
        _paper("p1", a, t1), _paper("p2", a, t1), _paper("p3", b, t2), _paper("p4", b, t3), _paper("p5", a, t2),
    ]

    gaps = build_coverage_gaps(claims, [a, b, t1, t2, t3], max_gaps=2)

    assert len(gaps) == 2
    assert gaps[0].support >= gaps[1].support
    assert build_coverage_gaps(claims, [a, b, t1, t2, t3], max_gaps=0) == []


def test_empty_inputs() -> None:
    assert build_coverage_gaps([], [], max_gaps=5) == []


def _gap() -> CoverageGap:
    return CoverageGap("m", "t", "CRF", "QA", ("NER",), ("BERT",), 1)


def test_phraser_accepts_sentence_with_both_names() -> None:
    phraser = GapPhraser()
    phraser.predictor = MagicMock(return_value=MagicMock(sentence="No paper applies CRF to QA."))
    assert phraser(_gap()) == "No paper applies CRF to QA."


def test_phraser_falls_back_to_template() -> None:
    phraser = GapPhraser()
    for bad in ("No paper applies CRF to answering.", "No paper applies CRF to QA [R1]."):
        phraser.predictor = MagicMock(return_value=MagicMock(sentence=bad))
        assert phraser(_gap()) == _gap().template_text()
    phraser.predictor = MagicMock(side_effect=RuntimeError("llm down"))
    assert phraser(_gap()) == _gap().template_text()
