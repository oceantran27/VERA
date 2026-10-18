from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from gold30_build import (  # noqa: E402
    entity_rows,
    import_gold,
    is_eligible,
    locate,
    role_rows,
    sample_abstracts,
    split_sentences,
)

ABSTRACT = (
    "Entity linking maps mentions to knowledge bases. We propose GraphAlign for linking. "
    "GraphAlign is evaluated on SciCo and on AIDA. It beats BERT on SciCo by a wide margin. "
    "Code is released."
)


def _pool(n_questions: int = 35) -> list[dict]:
    pool = []
    for q in range(n_questions):
        pool.append({"question_id": f"Q{q:02d}", "paper_id": f"p{q}a", "title": "t", "abstract": ABSTRACT.replace("GraphAlign", f"Model{q}")})
        pool.append({"question_id": f"Q{q:02d}", "paper_id": f"p{q}b", "title": "t", "abstract": "Too short. Only two."})
    return pool


def test_sampling_is_deterministic_one_per_question_and_eligible():
    first = sample_abstracts(_pool(), n=30, seed=17)
    second = sample_abstracts(_pool(), n=30, seed=17)

    assert [d["paper_id"] for d in first] == [d["paper_id"] for d in second]
    assert len(first) == 30
    assert len({d["question_id"] for d in first}) == 30
    assert [d["abstract_id"] for d in first][:3] == ["G01", "G02", "G03"]
    assert all(is_eligible(d["abstract"], d["sentences"]) for d in first)
    assert {d["paper_id"] for d in first} <= {f"p{q}a" for q in range(35)}  # short abstracts never picked
    assert sample_abstracts(_pool(), n=30, seed=1) != first


def _docs() -> list[dict]:
    return [
        {"abstract_id": "G01", "paper_id": "p1", "question_id": "Q01", "title": "t", "abstract": ABSTRACT, "sentences": split_sentences(ABSTRACT)}
    ]


def _predict(abstract, sentences):
    spans = []
    for term, label in (("GraphAlign", "Method"), ("SciCo", "Material"), ("BERT", "Method")):
        at = abstract.find(term)
        while at != -1:
            spans.append(SimpleNamespace(start=at, end=at + len(term), text=term, label=label))
            at = abstract.find(term, at + 1)
    return sorted(spans, key=lambda s: s.start)


def _fill_roles(docs):
    rows = role_rows(docs)
    cycle = ["BACKGROUND", "OBJECTIVE", "METHOD", "RESULT", "OTHER"]
    for i, row in enumerate(rows):
        row["my_role"] = cycle[i % 5].lower()  # lowercase on purpose: import must normalize
    return rows


def test_unedited_suggestions_round_trip_to_the_same_offsets():
    docs = _docs()
    ents = entity_rows(docs, _predict)
    gold = import_gold(docs, _fill_roles(docs), ents)[0]

    assert [(e["start"], e["end"], e["type"]) for e in gold["entities"]] == [(s.start, s.end, s.label) for s in _predict(ABSTRACT, None)]
    for e in gold["entities"]:
        assert ABSTRACT[e["start"] : e["end"]] == e["text"]
        sent = gold["sentences"][e["sent_idx"]]
        assert sent["start"] <= e["start"] and e["end"] <= sent["end"]
    assert [s["role"] for s in gold["sentences"]][:2] == ["BACKGROUND", "OBJECTIVE"]


def test_deleted_retyped_and_corrected_rows():
    docs = _docs()
    ents = entity_rows(docs, _predict)
    scico = [r for r in ents if r["pred_text"] == "SciCo"]
    scico[0]["final_text"] = ""  # annotator deletes the first SciCo
    scico[1]["final_type"] = "Task"  # retypes the second
    bert = next(r for r in ents if r["pred_text"] == "BERT")
    bert["final_text"] = "BERT on SciCo"  # widens the boundary

    gold = import_gold(docs, _fill_roles(docs), ents)[0]
    by_text = {(e["text"], e["type"]) for e in gold["entities"]}

    assert ("BERT on SciCo", "Method") in by_text
    assert sum(1 for e in gold["entities"] if e["text"] == "SciCo") == 1
    assert ("SciCo", "Task") in by_text


def test_added_entity_needs_occurrence_when_the_text_repeats():
    docs = _docs()
    sent = docs[0]["sentences"][2]  # "GraphAlign is evaluated on SciCo and on AIDA."
    base = entity_rows(docs, lambda a, s: [])
    row = {"abstract_id": "G01", "sent_idx": 2, "sentence": sent["text"], "pred_start": "", "pred_end": "", "pred_text": "",
           "pred_type": "", "final_text": "on", "final_type": "OtherScientificTerm", "occurrence": "", "note": ""}

    with pytest.raises(ValueError, match="occurs 2 times"):
        import_gold(docs, _fill_roles(docs), base + [row])

    row["occurrence"] = "2"
    gold = import_gold(docs, _fill_roles(docs), base + [row])[0]
    start = sent["start"] + sent["text"].index("on AIDA")
    assert gold["entities"] == [{"start": start, "end": start + 2, "text": "on", "type": "OtherScientificTerm", "sent_idx": 2}]


def test_locate_errors_and_bounds():
    assert locate("a b a", 100, "b", "") == (102, 103)
    assert locate("a b a", 100, "a", "2") == (104, 105)
    with pytest.raises(ValueError, match="does not occur"):
        locate("a b a", 0, "zzz", "")
    with pytest.raises(ValueError, match="requested but it occurs"):
        locate("a b a", 0, "a", "3")


def test_invalid_labels_are_rejected_with_a_clear_message():
    docs = _docs()
    roles = _fill_roles(docs)
    roles[0]["my_role"] = "CONCLUSION"
    with pytest.raises(ValueError, match="my_role"):
        import_gold(docs, roles, [])

    ents = entity_rows(docs, _predict)
    ents[0]["final_type"] = "Dataset"
    with pytest.raises(ValueError, match="final_type"):
        import_gold(docs, _fill_roles(docs), ents)

    with pytest.raises(ValueError, match="no role row"):
        import_gold(docs, _fill_roles(docs)[:-1], [])


def test_count_matches_strict_vs_relaxed():
    from eval_gold30 import count_matches, prf

    gold = [(0, 10, "Method"), (20, 30, "Task"), (40, 45, "Metric")]
    pred = [(0, 10, "Method"), (21, 33, "Task"), (40, 45, "Method"), (50, 55, "Task")]

    strict, relaxed = count_matches(pred, gold)
    assert strict == 1  # only the exact Method span
    assert relaxed == 2  # plus the overlapping Task; the wrong-type Metric and the stray span do not match
    assert prf(1, 4, 3)[0] == 0.25
    # one gold span can be claimed only once
    assert count_matches([(0, 5, "Task"), (2, 8, "Task")], [(0, 10, "Task")])[1] == 1
