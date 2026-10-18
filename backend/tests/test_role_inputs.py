import pytest
import torch
from transformers import BertConfig, BertForTokenClassification, BertTokenizerFast

from app.services.role_inputs import (
    DATASET_LABEL_ORDER,
    IGNORE_INDEX,
    LABELS,
    build_chunk_inputs,
    chunk_document,
    dataset_label_to_vera,
    f1_summary,
    pad_batch,
    predict_document_roles,
    split_into_chunks,
)

WORDS = "we propose a new method for text classification . it works well on many tasks and is fast".split()


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    path = tmp_path_factory.mktemp("vocab") / "vocab.txt"
    path.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS), encoding="utf-8")
    return BertTokenizerFast(vocab_file=str(path), do_lower_case=True)


@pytest.fixture(scope="module")
def tiny_model(tokenizer):
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=len(tokenizer),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=512,
        num_labels=len(LABELS),
        id2label={i: label for i, label in enumerate(LABELS)},
        label2id={label: i for i, label in enumerate(LABELS)},
    )
    return BertForTokenClassification(config)


def test_split_into_chunks_bisects_recursively_and_keeps_order():
    chunks = split_into_chunks(list(range(25)), max_items=10)
    assert [len(c) for c in chunks] == [6, 6, 6, 7]
    assert [x for chunk in chunks for x in chunk] == list(range(25))
    assert split_into_chunks(list(range(10)), 10) == [list(range(10))]
    assert split_into_chunks([], 10) == [[]]


def test_dataset_labels_map_to_vera_names():
    assert [dataset_label_to_vera(i) for i in range(5)] == ["BACKGROUND", "METHOD", "OBJECTIVE", "OTHER", "RESULT"]
    assert dataset_label_to_vera("result") == "RESULT"
    assert DATASET_LABEL_ORDER == sorted(DATASET_LABEL_ORDER)
    with pytest.raises(ValueError):
        dataset_label_to_vera("conclusion")


def test_chunk_input_layout_and_labels_only_at_sep(tokenizer):
    sentences = ["we propose a new method .", "it works well .", "it is fast ."]
    out = build_chunk_inputs(tokenizer, sentences, labels=[0, 2, 4])

    ids = out["input_ids"]
    assert ids[0] == tokenizer.cls_token_id
    assert ids.count(tokenizer.sep_token_id) == 3
    assert [ids[p] for p in out["sep_positions"]] == [tokenizer.sep_token_id] * 3
    labeled = [(i, v) for i, v in enumerate(out["labels"]) if v != IGNORE_INDEX]
    assert labeled == list(zip(out["sep_positions"], [0, 2, 4]))
    assert len(ids) == len(out["attention_mask"]) == len(out["token_type_ids"]) == len(out["labels"])


def test_overlong_chunk_is_shortened_but_keeps_every_sep(tokenizer):
    long_sentence = " ".join(["method"] * 600)
    sentences = [long_sentence, "it works well .", long_sentence]
    out = build_chunk_inputs(tokenizer, sentences, labels=[0, 1, 2], max_length=64)

    assert len(out["input_ids"]) <= 64
    assert len(out["sep_positions"]) == 3
    assert out["input_ids"].count(tokenizer.sep_token_id) == 3
    short = out["sep_positions"][1] - out["sep_positions"][0] - 1
    assert short == len(tokenizer("it works well .", add_special_tokens=False)["input_ids"])  # short one untouched


def test_chunk_document_maps_back_to_sentence_order(tokenizer):
    sentences = [f"sentence {i} is fast ." for i in range(23)]
    chunks = chunk_document(tokenizer, sentences, labels=[i % 5 for i in range(23)])

    assert max(len(c["sentence_indices"]) for c in chunks) <= 10
    assert [i for c in chunks for i in c["sentence_indices"]] == list(range(23))
    for chunk in chunks:
        assert len(chunk["sep_positions"]) == len(chunk["sentence_indices"])


def test_pad_batch_pads_to_longest(tokenizer):
    a = build_chunk_inputs(tokenizer, ["it is fast ."], labels=[0])
    b = build_chunk_inputs(tokenizer, ["it is fast .", "we propose a new method ."], labels=[0, 1])
    padded = pad_batch([a, b], tokenizer.pad_token_id)
    widths = {len(row) for key in padded for row in padded[key]}
    assert widths == {len(b["input_ids"])}
    assert padded["labels"][0][-1] == IGNORE_INDEX


def test_predict_document_roles_returns_one_label_per_sentence_across_chunks(tokenizer, tiny_model):
    sentences = [f"we propose a new method {i % 3} ." for i in range(23)]
    result = predict_document_roles(tiny_model, tokenizer, sentences, max_sentences=10, batch_size=2)

    assert len(result) == 23
    for label, confidence in result:
        assert label in LABELS
        assert 0.0 < confidence <= 1.0
    assert predict_document_roles(tiny_model, tokenizer, []) == []


def test_predict_document_roles_is_order_stable_between_chunk_sizes(tokenizer, tiny_model):
    sentences = ["we propose a new method .", "it works well on many tasks .", "it is fast ."]
    together = predict_document_roles(tiny_model, tokenizer, sentences, max_sentences=10)
    assert [label for label, _ in together] == [label for label, _ in predict_document_roles(tiny_model, tokenizer, sentences, max_sentences=10, batch_size=1)]


def test_f1_summary_matches_hand_computation():
    y_true = ["BACKGROUND", "BACKGROUND", "METHOD", "RESULT", "RESULT", "RESULT"]
    y_pred = ["BACKGROUND", "METHOD", "METHOD", "RESULT", "RESULT", "BACKGROUND"]
    report = f1_summary(y_true, y_pred)

    assert report["micro_f1"] == pytest.approx(4 / 6)
    assert report["per_class"]["METHOD"]["precision"] == pytest.approx(0.5)
    assert report["per_class"]["METHOD"]["recall"] == pytest.approx(1.0)
    assert report["per_class"]["BACKGROUND"]["f1"] == pytest.approx(0.5)
    # OBJECTIVE and OTHER have no gold support, so macro-F1 averages only the 3 present classes
    expected_macro = (0.5 + 2 / 3 + 0.8) / 3
    assert report["macro_f1"] == pytest.approx(expected_macro)


# --- SciBERTService dispatch between the per-sentence and the document-level shape (DEC-MODEL-08) ---


def _service(monkeypatch, document_model):
    from types import SimpleNamespace

    from app.services import scibert_service
    from app.services.scibert_service import SciBERTService

    monkeypatch.setattr(scibert_service, "get_settings", lambda: SimpleNamespace(scibert_role_document_model=document_model))
    return SciBERTService.__new__(SciBERTService)  # skip loading the real checkpoint


def test_predict_roles_uses_the_per_sentence_path_when_no_document_model_is_configured(monkeypatch):
    service = _service(monkeypatch, None)
    called = {}
    service.predict_roles_batch = lambda sentences, batch_size=None: called.setdefault("batch", sentences) and ["batch"]
    service.predict_roles_document = lambda sentences: pytest.fail("document path must not run")

    assert service.predict_roles(["a ."]) == ["batch"]
    assert called["batch"] == ["a ."]


def test_predict_roles_uses_the_document_model_when_configured(monkeypatch, tokenizer, tiny_model):
    from app.services.scibert_service import SentenceRolePrediction

    service = _service(monkeypatch, "user/model@abc123")
    service._document_model, service._document_tokenizer = tiny_model, tokenizer
    service.predict_roles_batch = lambda *a, **k: pytest.fail("per-sentence path must not run")

    sentences = [f"we propose a new method {i % 3} ." for i in range(12)]  # 12 sentences -> two chunks
    result = service.predict_roles(sentences)

    assert [r.sentence for r in result] == sentences
    assert all(isinstance(r, SentenceRolePrediction) and r.label in LABELS and 0 < r.confidence <= 1 for r in result)
    assert service.predict_roles_document([]) == []
