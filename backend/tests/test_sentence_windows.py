from app.services.scierc_service import RawEntitySpan, SciERCService
from app.utils.sentence_splitter import split_abstract_into_sentences

ABSTRACT = (
    "We propose GraphAlign for coreference. GraphAlign is evaluated on SciCo. "
    "It beats pairwise classifiers by a wide margin."
)


def _stub_service(terms: list[tuple[str, str]]):
    """A SciERCService whose tagger just marks every occurrence of known terms; records its inputs."""
    service = SciERCService.__new__(SciERCService)  # skip model loading
    service.calls = []

    def fake_extract(text: str) -> list[RawEntitySpan]:
        service.calls.append(text)
        spans = []
        for term, label in terms:
            start = text.find(term)
            while start != -1:
                spans.append(RawEntitySpan(text=term, label=label, start=start, end=start + len(term), confidence=0.9))
                start = text.find(term, start + 1)
        return spans

    service.extract_entities = fake_extract
    return service


def test_each_span_is_returned_once_in_abstract_coordinates():
    sentences = split_abstract_into_sentences(ABSTRACT)
    service = _stub_service([("GraphAlign", "Method"), ("SciCo", "Material")])

    for window in (0, 1, 3):
        spans = service.extract_entities_in_sentences(ABSTRACT, sentences, window=window)
        assert [(s.text, s.start) for s in spans] == [
            ("GraphAlign", ABSTRACT.index("GraphAlign")),
            ("GraphAlign", ABSTRACT.index("GraphAlign", 20)),
            ("SciCo", ABSTRACT.index("SciCo")),
        ]
        for span in spans:
            assert ABSTRACT[span.start : span.end] == span.text


def test_window_controls_how_much_text_the_tagger_sees():
    sentences = split_abstract_into_sentences(ABSTRACT)
    assert len(sentences) == 3

    alone = _stub_service([("SciCo", "Material")])
    alone.extract_entities_in_sentences(ABSTRACT, sentences, window=0)
    assert alone.calls == [s.text for s in sentences]

    context = _stub_service([("SciCo", "Material")])
    context.extract_entities_in_sentences(ABSTRACT, sentences, window=1)
    assert context.calls[0] == ABSTRACT[sentences[0].start_char : sentences[1].end_char]
    assert context.calls[1] == ABSTRACT[sentences[0].start_char : sentences[2].end_char]
    assert context.calls[2] == ABSTRACT[sentences[1].start_char : sentences[2].end_char]


def test_context_sentences_never_leak_spans_into_the_target_sentence():
    sentences = split_abstract_into_sentences(ABSTRACT)
    service = _stub_service([("pairwise classifiers", "Method")])
    spans = service.extract_entities_in_sentences(ABSTRACT, sentences, window=3)
    assert len(spans) == 1
    assert sentences[2].start_char <= spans[0].start < spans[0].end <= sentences[2].end_char


def test_span_crossing_a_sentence_boundary_is_dropped():
    sentences = split_abstract_into_sentences(ABSTRACT)
    boundary = sentences[0].end_char

    service = SciERCService.__new__(SciERCService)
    service.extract_entities = lambda text: [
        RawEntitySpan(text="x", label="Method", start=boundary - 3 - 0, end=boundary + 4, confidence=0.9)
    ]
    # offsets above are in the 2-sentence window that starts at 0, i.e. already abstract coordinates
    assert service.extract_entities_in_sentences(ABSTRACT, sentences[:2], window=1) == []


def test_empty_inputs():
    service = _stub_service([])
    assert service.extract_entities_in_sentences("", []) == []
    assert service.extract_entities_in_sentences(ABSTRACT, []) == []
