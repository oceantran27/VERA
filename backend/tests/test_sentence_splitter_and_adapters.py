import pytest
from app.models import Paper, RhetoricalType
from app.services.extraction_adapters import (
    build_claims_with_entities,
    map_csabstruct_label,
    map_scierc_label,
    spans_contained,
    spans_overlap,
)
from app.services.scierc_service import RawEntitySpan
from app.utils.sentence_splitter import SplitSentence, split_abstract_into_sentences


def test_split_abstract_into_sentences_exact_offsets():
    raw_text = (
        "We propose GraphAlign, a graph neural network for cross-document coreference resolution. "
        "GraphAlign is evaluated on the SciCo benchmark e.g. achieving 78.3 B-cubed F1, outperforming prior classifiers. "
        "Our code is available at https://github.com/example."
    )
    sentences = split_abstract_into_sentences(raw_text)
    assert len(sentences) == 3

    for sent in sentences:
        # Guarantee 100% exact substring match
        extracted = raw_text[sent.start_char : sent.end_char]
        assert extracted == sent.text
        assert sent.text in raw_text

    assert sentences[0].text.startswith("We propose GraphAlign")
    assert "e.g." in sentences[1].text  # Check abbreviation was protected
    assert sentences[2].text.startswith("Our code is available")


def test_split_abstract_empty_and_whitespace():
    assert split_abstract_into_sentences("") == []
    assert split_abstract_into_sentences("   \n\t  ") == []


def test_label_mappings():
    assert map_csabstruct_label("BACKGROUND") == RhetoricalType.BACKGROUND
    assert map_csabstruct_label("OBJECTIVE") == RhetoricalType.OBJECTIVE
    assert map_csabstruct_label("METHOD") == RhetoricalType.METHOD
    assert map_csabstruct_label("RESULT") == RhetoricalType.RESULT
    assert map_csabstruct_label("OTHER") == RhetoricalType.OTHER

    assert map_scierc_label("Task") == "Task"
    assert map_scierc_label("Method") == "Method"
    assert map_scierc_label("Material") == "Material"
    assert map_scierc_label("Metric") == "Metric"
    assert map_scierc_label("OtherScientificTerm") == "OtherScientificTerm"
    assert map_scierc_label("Generic") == "Generic"


def test_spans_containment_and_overlap():
    assert spans_contained((10, 20), (5, 30)) is True
    assert spans_contained((5, 30), (10, 20)) is False
    assert spans_overlap((10, 20), (15, 25)) is True
    assert spans_overlap((10, 20), (20, 30)) is False


def test_build_claims_with_entities():
    abstract = (
        "We propose GraphAlign for coreference resolution. "
        "GraphAlign achieves 78.3 F1 on SciCo."
    )
    sentences = split_abstract_into_sentences(abstract)
    assert len(sentences) == 2

    # Simulated entities with exact spans
    # sentence 1: "We propose GraphAlign for coreference resolution." (span: 0 to 49)
    # sentence 2: "GraphAlign achieves 78.3 F1 on SciCo." (span: 50 to 86)
    entities = [
        RawEntitySpan(text="GraphAlign", label="Method", start=11, end=21, confidence=0.99),
        RawEntitySpan(text="coreference resolution", label="Task", start=26, end=48, confidence=0.98),
        RawEntitySpan(text="GraphAlign", label="Method", start=50, end=60, confidence=0.99),
        RawEntitySpan(text="SciCo", label="Material", start=79, end=84, confidence=0.95),
    ]

    claims = build_claims_with_entities(
        paper_id="paper_123",
        sentences=sentences,
        sentence_roles=["METHOD", "RESULT"],
        entities=entities,
    )

    assert len(claims) == 2
    assert claims[0].rhetorical_type == RhetoricalType.METHOD
    assert len(claims[0].entities) == 2
    assert claims[0].entities[0].text == "GraphAlign"
    assert claims[0].entities[0].entity_type == "Method"
    assert claims[0].entities[1].text == "coreference resolution"
    assert claims[0].entities[1].entity_type == "Task"

    assert claims[1].rhetorical_type == RhetoricalType.RESULT
    assert len(claims[1].entities) == 2
    assert claims[1].entities[0].text == "GraphAlign"
    assert claims[1].entities[1].text == "SciCo"
    assert claims[1].entities[1].entity_type == "Material"


def test_unknown_labels_fail_fast():
    with pytest.raises(ValueError):
        map_csabstruct_label("UNKNOWN")
    with pytest.raises(ValueError):
        map_scierc_label("Dataset")
