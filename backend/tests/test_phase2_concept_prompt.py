from __future__ import annotations

import copy
import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import phase2_common  # noqa: E402
import phase2_prelabel_gemini as prelabel  # noqa: E402
from phase2_concept_prompt import (  # noqa: E402
    EXAMPLES,
    PARENTS,
    build_messages,
    check_examples,
    load_example_pair,
    parse_result,
    render_pair,
    validate_result,
)
from phase2_export_csv import labeled_rows  # noqa: E402

POOL_AVAILABLE = (phase2_common.PHASE2_DIR / "pool_Q12.json").exists()
needs_pool = pytest.mark.skipif(not POOL_AVAILABLE, reason="phase2 pool files are not in the checkout (data dir is git-ignored)")


def _pair() -> dict:
    side = lambda text, sentence, paper: {  # noqa: E731
        "text": text, "context_claim": sentence, "paper_title": paper, "entity_type": "Method", "definition": "SECRET DEFINITION",
    }
    return {"pair_id": "Qx-P1", "mention_a": side("DQN", "Sentence A.", "Paper A"), "mention_b": side("Double DQN", "Sentence B.", "Paper B")}


def _good() -> dict:
    return copy.deepcopy(EXAMPLES[2]["output"])  # PARENT_CHILD, both spans OK


def test_render_pair_shows_only_what_the_annotator_sees() -> None:
    text = render_pair(_pair())

    assert text.splitlines()[0] == "Entity type: Method"
    assert 'Mention A: "DQN"' in text and '  Sentence containing mention B: "Sentence B."' in text
    assert '  Paper B: "Paper B"' in text
    assert "SECRET DEFINITION" not in text


def test_build_messages_puts_instructions_and_examples_in_system_and_the_pair_in_user() -> None:
    if not POOL_AVAILABLE:
        pytest.skip("pool not available")
    system, user = build_messages(_pair())

    assert system["role"] == "system" and user["role"] == "user"
    assert system["content"].startswith("# 1. ROLE")
    assert all(f"Example {i}\n" in system["content"] for i in range(1, len(EXAMPLES) + 1))
    assert system["content"].rstrip().endswith("Add no explanation, greeting, markdown fence or comment.")
    assert user["content"].endswith("\nOutput:") and 'Mention A: "DQN"' in user["content"]


def test_there_are_ten_examples_with_unique_pairs() -> None:
    ids = [e["pair_id"] for e in EXAMPLES]

    assert len(ids) == 10 and len(set(ids)) == 10


def test_no_two_neighbouring_examples_share_a_label() -> None:
    labels = [e["output"]["label"] for e in EXAMPLES]

    assert all(a != b for a, b in zip(labels, labels[1:]))


def test_mandatory_rules_are_numbered_consecutively_and_references_exist() -> None:
    import re

    from phase2_concept_prompt import INSTRUCTIONS

    section = INSTRUCTIONS.split("## 4.4 Mandatory rules")[1].split("# 5.")[0]
    numbers = [int(n) for n in re.findall(r"(?m)^(\d+)\. ", section)]

    assert numbers == list(range(1, len(numbers) + 1)) == list(range(1, 9))
    # every "rule N" mentioned in the instructions or the examples points at an existing rule
    text = INSTRUCTIONS + " ".join(e["output"]["reasoning"] + str(e["output"]["span_a"]) for e in EXAMPLES)
    assert all(int(n) <= len(numbers) for n in re.findall(r"rule (\d+)", text))


def test_the_closed_list_of_generic_words_is_gone() -> None:
    from phase2_concept_prompt import INSTRUCTIONS

    assert "closed list" not in INSTRUCTIONS and "umbrella" not in INSTRUCTIONS
    # generic trailing words never narrow, and the words listed are only examples of a whole family
    assert "never narrows by itself" in INSTRUCTIONS and "any similar generic noun" in INSTRUCTIONS
    # striking the generic word is only step A: the leftovers must still be compared
    assert "Step B: compare what is left" in INSTRUCTIONS and "Never conclude SAME_CONCEPT just because a generic word was struck out" in INSTRUCTIONS
    assert "If the sentences themselves present the two phrases as one" in INSTRUCTIONS


def test_the_sentence_meaning_beats_the_standard_meaning() -> None:
    from phase2_concept_prompt import INSTRUCTIONS

    assert "The meaning in the sentence beats the standard meaning." in INSTRUCTIONS


@needs_pool
def test_shipped_examples_are_valid_cover_the_cases_and_match_the_pool() -> None:
    assert check_examples() == []


@needs_pool
def test_swapped_example_uses_the_authors_ab_order_and_text_comes_from_the_pool() -> None:
    swapped = next(e for e in EXAMPLES if e["swap"])
    pair = load_example_pair(swapped)

    assert pair["mention_a"]["text"] == "convolutional neural networks (CNNs) based"
    assert pair["mention_b"]["text"] == "3D fully convolutional networks (FCNs)"
    rendered = render_pair(pair)
    assert pair["mention_a"]["context_claim"] in rendered and pair["mention_b"]["paper_title"] in rendered


def test_parse_result_accepts_a_fenced_reply_and_rejects_garbage() -> None:
    assert parse_result('```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(ValueError):
        parse_result("no json here")
    with pytest.raises(json.JSONDecodeError):
        parse_result("{not json}")
    with pytest.raises(ValueError):
        parse_result("[1, 2]")


def test_validate_result_accepts_a_good_answer() -> None:
    assert validate_result(_good()) == ([], [])


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.pop("confidence"),
        lambda r: r.update(label="UNRELATED"),
        lambda r: r.update(parent="C"),
        lambda r: r.update(confidence="certain"),
        lambda r: r["span_a"].update(status="BROKEN"),
        lambda r: r.update(reasoning=""),
        lambda r: r.update(extra=1),
    ],
)
def test_validate_result_flags_unusable_answers_as_hard_problems(mutate) -> None:
    result = _good()
    mutate(result)

    hard, _soft = validate_result(result)

    assert hard


def test_validate_result_reports_rule_violations_as_soft_problems() -> None:
    unrecoverable = _good()
    unrecoverable["span_b"] = {"status": "FRAGMENT_UNRECOVERABLE", "intended_term": None, "issue": "too generic"}
    unrecoverable["concept_b"] = None
    recoverable_high = _good()
    recoverable_high["span_a"] = {"status": "FRAGMENT_RECOVERABLE", "intended_term": "DQN", "issue": "cut"}
    no_parent = _good()
    no_parent["parent"] = None

    assert any("UNRECOVERABLE" in s for s in validate_result(unrecoverable)[1])  # label is PARENT_CHILD
    assert any("caps confidence" in s for s in validate_result(recoverable_high)[1])  # confidence is high
    assert any("without a parent" in s for s in validate_result(no_parent)[1])
    assert PARENTS == ("A", "B", None)


def test_validate_result_checks_ok_span_matches_the_mention() -> None:
    result = _good()
    result["span_a"]["intended_term"] = "something else"

    assert any("differs from the mention" in s for s in validate_result(result, {"mention_a": {"text": "Double DQN (DDQN)"}, "mention_b": {"text": "DQN"}})[1])


def test_labeled_rows_counts_only_rows_with_a_human_label(tmp_path: Path) -> None:
    path = tmp_path / "gold.csv"
    path.write_text("pair_id,my_label\np1,SAME_CONCEPT\np2,\np3, \n", encoding="utf-8-sig")

    assert labeled_rows(path) == 1
    assert labeled_rows(tmp_path / "missing.csv") == 0


# ---- apply_relabel -----------------------------------------------------------------------------


def _fields(label: str) -> dict:
    return {
        "model_label": label, "model_parent": "B" if label == "PARENT_CHILD" else None, "model_rationale": "why",
        "model_confidence": "high", "model_span_a": {"status": "OK"}, "model_span_b": {"status": "OK"}, "model_soft_violations": [],
    }


@pytest.fixture
def phase2_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(phase2_common, "PHASE2_DIR", tmp_path)
    monkeypatch.setattr(prelabel, "PHASE2_DIR", tmp_path)
    for name, ids in (("test", ["t1"]), ("audit", ["a1"]), ("dev", ["d1", "d2"])):
        rows = [{"pair_id": i, **_fields("NO_RELATION")} for i in ids]
        (tmp_path / f"selected_{name}.json").write_text(json.dumps(rows), encoding="utf-8")
    with (tmp_path / "gold_rest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["pair_id", "model_label", "model_parent", "my_label", "my_parent", "note"])
        writer.writeheader()
        writer.writerow({"pair_id": "t1", "model_label": "NO_RELATION", "model_parent": "", "my_label": "SAME_CONCEPT", "my_parent": "", "note": "kept"})
        writer.writerow({"pair_id": "d1", "model_label": "NO_RELATION", "model_parent": "", "my_label": "", "my_parent": "", "note": ""})
    return tmp_path


def _relabel(tmp_path: Path, ids_labels: dict[str, str]) -> None:
    data = {i: {"set": "x", **_fields(label)} for i, label in ids_labels.items()}
    (tmp_path / "relabel_v2.json").write_text(json.dumps(data), encoding="utf-8")


def test_apply_relabel_updates_model_columns_only_and_backs_up(phase2_dir: Path) -> None:
    _relabel(phase2_dir, {"t1": "SAME_CONCEPT", "a1": "NO_RELATION", "d1": "PARENT_CHILD", "d2": "NO_RELATION"})
    original_csv = (phase2_dir / "gold_rest.csv").read_bytes()

    prelabel.apply_relabel()

    rows = {r["pair_id"]: r for r in csv.DictReader((phase2_dir / "gold_rest.csv").open(encoding="utf-8-sig", newline=""))}
    assert rows["t1"]["model_label"] == "SAME_CONCEPT" and rows["t1"]["my_label"] == "SAME_CONCEPT" and rows["t1"]["note"] == "kept"
    assert rows["d1"]["model_label"] == "PARENT_CHILD" and rows["d1"]["model_parent"] == "B" and rows["d1"]["my_label"] == ""
    dev = json.loads((phase2_dir / "selected_dev.json").read_text(encoding="utf-8"))
    assert [p["model_label"] for p in dev] == ["PARENT_CHILD", "NO_RELATION"] and dev[0]["model_confidence"] == "high"
    assert (phase2_dir / "gold_rest.v1_model_labels.csv").read_bytes() == original_csv
    assert (phase2_dir / "_before_prompt_v2" / "selected_dev.json").exists()


def test_apply_relabel_refuses_when_a_selected_pair_is_missing_and_writes_nothing(phase2_dir: Path) -> None:
    _relabel(phase2_dir, {"t1": "SAME_CONCEPT", "a1": "NO_RELATION", "d1": "PARENT_CHILD"})  # d2 missing
    original_csv = (phase2_dir / "gold_rest.csv").read_bytes()

    with pytest.raises(SystemExit):
        prelabel.apply_relabel()

    assert (phase2_dir / "gold_rest.csv").read_bytes() == original_csv
    assert not (phase2_dir / "gold_rest.v1_model_labels.csv").exists()
    assert not (phase2_dir / "_before_prompt_v2").exists()


def test_model_fields_maps_a_hit_and_nulls_the_parent_unless_parent_child() -> None:
    hit = {"result": {**_good(), "label": "SAME_CONCEPT", "parent": None}, "soft_violations": ["x"]}

    fields = prelabel.model_fields(hit)

    assert fields["model_label"] == "SAME_CONCEPT" and fields["model_parent"] is None
    assert fields["model_rationale"] == hit["result"]["reasoning"] and fields["model_soft_violations"] == ["x"]
    assert set(prelabel.model_fields(None)) == set(prelabel.MODEL_FIELDS)
    assert prelabel.model_fields(None)["model_label"] is None
