import pytest
import torch
from app.services.scibert_service import SciBERTService, SentenceRolePrediction
from app.services.scierc_service import SciERCService, RawEntitySpan


@pytest.fixture(autouse=True)
def reset_services():
    """Reset singletons before and after each test."""
    SciBERTService.reset_instance()
    SciERCService.reset_instance()
    yield
    SciBERTService.reset_instance()
    SciERCService.reset_instance()


def test_scibert_service_singleton():
    s1 = SciBERTService.get_instance()
    s2 = SciBERTService.get_instance()
    assert s1 is s2


def test_scierc_service_singleton():
    s1 = SciERCService.get_instance()
    s2 = SciERCService.get_instance()
    assert s1 is s2


def test_scibert_service_predict_roles_batch():
    service = SciBERTService.get_instance()
    sentences = [
        "Retrieval-Augmented Generation (RAG) is a widely used paradigm in question answering.",
        "We propose GraphAlign, an end-to-end framework for multi-document synthesis.",
        "GraphAlign achieves 78.3 B-cubed F1 on the SciCo benchmark, outperforming prior baselines.",
        "A key limitation is that our method does not yet scale to full-text documents.",
    ]

    predictions = service.predict_roles_batch(sentences, batch_size=2)
    assert len(predictions) == len(sentences)

    for sent, pred in zip(sentences, predictions):
        assert isinstance(pred, SentenceRolePrediction)
        assert pred.sentence == sent
        assert pred.label in {"BACKGROUND", "OBJECTIVE", "METHOD", "RESULT", "OTHER"}
        assert 0.0 <= pred.confidence <= 1.0


def test_scibert_service_empty_input():
    service = SciBERTService.get_instance()
    assert service.predict_roles_batch([]) == []


def test_scierc_service_extract_entities_exact_spans():
    service = SciERCService.get_instance()
    abstract = (
        "We propose GraphAlign, a neural method for cross-document synthesis. "
        "GraphAlign is evaluated on SciCo and achieves 78.3 B-cubed F1."
    )

    entities = service.extract_entities(abstract)
    assert len(entities) > 0

    for ent in entities:
        assert isinstance(ent, RawEntitySpan)
        assert ent.text == abstract[ent.start : ent.end]
        assert 0.0 <= ent.confidence <= 1.0
        assert ent.label in {
            "Task",
            "Method",
            "Metric",
            "Material",
            "OtherScientificTerm",
            "Generic",
        }


def test_scierc_service_empty_input():
    service = SciERCService.get_instance()
    assert service.extract_entities("") == []
    assert service.extract_entities("   \n\t") == []
