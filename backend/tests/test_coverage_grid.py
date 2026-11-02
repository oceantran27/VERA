from __future__ import annotations

from unittest.mock import MagicMock

from app.models import CanonicalConcept, Claim, EntityMention, RhetoricalType, SentenceUnit
from app.services.hierarchy_resolution import CoverageGap, build_coverage_gaps, build_coverage_grid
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


def test_grid_accepts_sentence_units_from_the_llm_concept_graph() -> None:
    crf, bert = _concept("CRF", "Method"), _concept("BERT", "Method")
    ner, qa = _concept("NER", "Task"), _concept("QA", "Task")

    def unit(paper_id: str, *concepts: CanonicalConcept) -> SentenceUnit:
        mentions = [
            EntityMention(text=c.definition, entity_type=c.member_mentions[0].entity_type, span=(0, len(c.definition)), concept_id=c.concept_id)
            for c in concepts
        ]
        return SentenceUnit(
            unit_id="s1.1", paper_id=paper_id, sentence_id=1, parent_start=0, parent_end=1, text="x", mentions=mentions
        )

    units = [unit("p1", crf, ner), unit("p2", bert, ner), unit("p3", bert, qa)]

    assert _names(build_coverage_gaps(units, [crf, bert, ner, qa], max_gaps=5)) == {("CRF", "QA")}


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


def test_grid_stats_explain_the_gap_count() -> None:
    crf, bert = _concept("CRF", "Method"), _concept("BERT", "Method")
    ner, qa = _concept("NER", "Task"), _concept("QA", "Task")
    claims = [_paper("p1", crf, ner), _paper("p2", bert, ner), _paper("p3", bert, qa)]

    gaps, stats = build_coverage_grid(claims, [crf, bert, ner, qa], max_gaps=5)

    assert len(gaps) == 1
    assert (stats.methods, stats.tasks, stats.filled_cells, stats.empty_cells) == (2, 2, 3, 1)
    assert (stats.dropped_no_neighbor, stats.dropped_by_ancestor, stats.gaps_found) == (0, 0, 1)


def test_grid_stats_count_ancestor_drops_and_pre_cut_gaps() -> None:
    lstm = _concept("LSTM", "Method")
    bilstm = _concept("BiLSTM", "Method", parents=[lstm.concept_id])
    ner, qa = _concept("NER", "Task"), _concept("QA", "Task")
    claims = [_paper("p1", lstm, ner), _paper("p2", lstm, qa), _paper("p3", bilstm, ner)]

    gaps, stats = build_coverage_grid(claims, [lstm, bilstm, ner, qa], max_gaps=5)

    assert gaps == []
    assert stats.dropped_by_ancestor == 1 and stats.gaps_found == 0

    a, b = _concept("A", "Method"), _concept("B", "Method")
    t1, t2, t3 = _concept("T1", "Task"), _concept("T2", "Task"), _concept("T3", "Task")
    many = [_paper("p1", a, t1), _paper("p2", a, t2), _paper("p3", b, t2), _paper("p4", b, t3), _paper("p5", a, t3)]
    capped, capped_stats = build_coverage_grid(many, [a, b, t1, t2, t3], max_gaps=1)
    assert len(capped) == 1 and capped_stats.gaps_found == 1


def test_grid_stats_for_a_grid_without_gaps_and_for_no_input() -> None:
    crf = _concept("CRF", "Method")
    ner = _concept("NER", "Task")
    _, stats = build_coverage_grid([_paper("p1", crf, ner)], [crf, ner], max_gaps=5)
    assert (stats.methods, stats.tasks, stats.filled_cells, stats.gaps_found) == (1, 1, 1, 0)

    _, empty = build_coverage_grid([], [], max_gaps=5)
    assert empty.as_dict() == {k: 0 for k in empty.as_dict()}


def test_ties_are_ordered_by_name() -> None:
    b, a, c = _concept("B", "Method"), _concept("A", "Method"), _concept("C", "Method")
    t1, t2 = _concept("T1", "Task"), _concept("T2", "Task")
    claims = [_paper("p1", a, t1), _paper("p2", b, t2), _paper("p3", c, t1), _paper("p4", c, t2)]

    gaps = build_coverage_gaps(claims, [b, a, c, t1, t2], max_gaps=5)

    assert [(g.method_name, g.task_name, g.support) for g in gaps] == [("A", "T2", 1), ("B", "T1", 1)]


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


def test_gap_phrasing_prompt_canonical_sections() -> None:
    from app.services.pipeline import GAP_PHRASING_PROMPT, GAP_PHRASING_PROMPT_VERSION

    assert GAP_PHRASING_PROMPT_VERSION == "v7"
    for section in [
        "### ROLE",
        "### TASK",
        "### CONTEXT",
        "### INSTRUCTIONS",
        "### REASONING PROCESS",
        "### OUTPUT FORMAT",
        "### EXAMPLES",
        "### STOP CONDITION",
        "### INPUT",
    ]:
        assert section in GAP_PHRASING_PROMPT, f"Missing section {section}"

    assert "VERA" not in GAP_PHRASING_PROMPT
    assert "Downstream" not in GAP_PHRASING_PROMPT


def test_phrase_gaps_batch_success(monkeypatch) -> None:
    from app.services.pipeline import GapPhraser

    phraser = GapPhraser()
    # Ensure predictor is not a mock so phrase_gaps runs plain prompt path
    phraser.predictor = None

    g1 = CoverageGap("m1", "t1", "CRF", "QA", ("NER",), ("BERT",), 1)
    g2 = CoverageGap("m2", "t2", "SVM", "NER", (), (), 1)

    mock_llm_response = """[
        {"id": 1, "sentence": "While CRF is applied to NER, it has not been tested on QA in the surveyed corpus."},
        {"id": 2, "sentence": "No surveyed study evaluates SVM on the task of NER."}
    ]"""

    monkeypatch.setattr("app.services.pipeline.complete_text", lambda settings, prompt: mock_llm_response)

    results = phraser.phrase_gaps([g1, g2])
    assert len(results) == 2
    assert results[0] == "While CRF is applied to NER, it has not been tested on QA in the surveyed corpus."
    assert results[1] == "No surveyed study evaluates SVM on the task of NER."


def test_phrase_gaps_batch_validation_and_fallback(monkeypatch) -> None:
    from app.services.pipeline import GapPhraser

    phraser = GapPhraser()
    phraser.predictor = None

    g1 = CoverageGap("m1", "t1", "CRF", "QA", ("NER",), ("BERT",), 1)
    g2 = CoverageGap("m2", "t2", "SVM", "NER", (), (), 1)
    g3 = CoverageGap("m3", "t3", "BERT", "Translation", (), (), 1)

    # g1: violates verbatim (missing QA), g2: violates citation (contains [R1]), g3: valid
    mock_llm_response = """[
        {"id": 1, "sentence": "CRF has not been tested on question answering."},
        {"id": 2, "sentence": "SVM is not evaluated on NER [R1]."},
        {"id": 3, "sentence": "BERT has not been applied to Translation."}
    ]"""

    monkeypatch.setattr("app.services.pipeline.complete_text", lambda settings, prompt: mock_llm_response)

    results = phraser.phrase_gaps([g1, g2, g3])
    assert results[0] == g1.template_text()
    assert results[1] == g2.template_text()
    assert results[2] == "BERT has not been applied to Translation."


def test_phrase_gaps_batch_llm_exception_fallback(monkeypatch) -> None:
    from app.services.pipeline import GapPhraser

    phraser = GapPhraser()
    phraser.predictor = None

    g1 = CoverageGap("m1", "t1", "CRF", "QA", (), (), 1)

    def _fail(settings, prompt):
        raise RuntimeError("API timeout")

    monkeypatch.setattr("app.services.pipeline.complete_text", _fail)

    results = phraser.phrase_gaps([g1])
    assert results == [g1.template_text()]
    assert phraser.phrase_gaps([]) == []
