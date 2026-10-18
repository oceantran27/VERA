import pytest

from app.services.scierc_service import RawEntitySpan, clean_entity_spans


def _span(text: str, fragment: str, label: str = "Method", occurrence: int = 0) -> RawEntitySpan:
    start = -1
    for _ in range(occurrence + 1):
        start = text.index(fragment, start + 1)
    return RawEntitySpan(text=fragment, label=label, start=start, end=start + len(fragment), confidence=0.9)


def _clean(text: str, fragment: str, **kwargs) -> list[str]:
    return [s.text for s in clean_entity_spans(text, [_span(text, fragment, **kwargs)])]


# Broken spans taken from the Phase 2 gold_blind.csv / span audit.
@pytest.mark.parametrize(
    "text, fragment, expected",
    [
        ("We use a Random Forest (RF) classifier.", "Random Forest (RF", ["Random Forest (RF)"]),
        ("Neural networks (RNNs) are used.", "Neural networks (RNNs", ["Neural networks (RNNs)"]),
        ("We cluster with microclustering) models.", "microclustering)", ["microclustering"]),
        ("This is a task of identifying and classifying entities.", "identifying and", ["identifying"]),
        ("We report ROUGE and BLEU scores.", "ROUGE and", ["ROUGE"]),
        ("We apply Fine-tuning to the encoder.", "Fine-", ["Fine-tuning"]),
        ("based on ROGUE scores.", "GUE scores", ["ROGUE scores"]),
        ("a model-based value expansion", "model", []),  # bare generic noun, even inside a longer word run
        ("in natural language processing (NLP). With", "(NLP", ["NLP"]),
        ("a non-linear mapping", "-linear", ["non-linear"]),
        ("where $k-$ best lists are used", "$k-$", []),
        ("It uses the model for training.", "model", []),
    ],
)
def test_broken_spans_are_repaired_or_dropped(text, fragment, expected):
    assert _clean(text, fragment) == expected


@pytest.mark.parametrize(
    "text, fragment",
    [
        ("We report the F1-score on the test set.", "F1-score"),
        ("Beam search is widely used.", "Beam"),
        ("We apply KD to the student.", "KD"),
        ("The NerAxom dataset is new.", "NerAxom"),
        ("Fine-tuning a pre-trained model.", "Fine-tuning"),
        ("We use low-rank adaptation (LoRA) here.", "low-rank adaptation (LoRA)"),
    ],
)
def test_valid_spans_are_left_untouched(text, fragment):
    assert _clean(text, fragment) == [fragment]


def test_cleaned_spans_stay_exact_substrings_of_the_source():
    text = "We use Random Forest (RF) and a non-linear mapping; ROGUE scores and (NLP) are reported."
    spans = [
        _span(text, "Random Forest (RF"),
        _span(text, "-linear"),
        _span(text, "GUE scores"),
        _span(text, "(NLP", label="Task"),
        _span(text, "mapping", label="Task"),
    ]
    for cleaned in clean_entity_spans(text, spans):
        assert text[cleaned.start : cleaned.end] == cleaned.text
        assert cleaned.label in {"Method", "Task"}


def test_duplicates_after_cleaning_keep_the_more_confident_span():
    text = "We compare ROUGE and BLEU."
    low = RawEntitySpan(text="ROUGE", label="Metric", start=11, end=16, confidence=0.6)
    high = RawEntitySpan(text="ROUGE and", label="Metric", start=11, end=20, confidence=0.9)
    cleaned = clean_entity_spans(text, [low, high])
    assert [(s.text, s.confidence) for s in cleaned] == [("ROUGE", 0.9)]


def test_clean_spans_never_leave_the_text():
    text = "word"
    span = RawEntitySpan(text="word", label="Task", start=0, end=4, confidence=1.0)
    assert clean_entity_spans(text, [span]) == [span]
    assert clean_entity_spans("", []) == []


def test_same_offsets_with_different_types_collapse_to_the_most_confident():
    text = "We add dropout to the encoder."
    method = RawEntitySpan(text="drop", label="Method", start=7, end=11, confidence=0.7)
    task = RawEntitySpan(text="dropout", label="Task", start=7, end=14, confidence=0.9)
    cleaned = clean_entity_spans(text, [method, task])
    assert [(s.text, s.label) for s in cleaned] == [("dropout", "Task")]
