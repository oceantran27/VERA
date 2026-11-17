"""Tests for scripts/exam_eval.py: target draw, drafting checks, key placement, freeze, quote check and the exact test; no LLM call.
Papers are the saved real ones (skipped when absent)."""
import json
from pathlib import Path

import pytest

from scripts import exam_eval
from scripts.exam_eval import (DraftAnswer, DraftEvidence, DraftQuestion, ReaderAnswer, build_questions, draft_check, draw_targets, exam_hash,
                               freeze, grade, load_frozen, mcnemar_exact, numbered_papers, score)

DATA = Path("data/oarw/test_50")
needs_data = pytest.mark.skipif(not (DATA / "papers.json").exists(), reason="saved papers absent")


def test_mcnemar_exact_known_values():
    assert mcnemar_exact(9, 3) == pytest.approx(0.146, abs=1e-3)
    assert mcnemar_exact(27, 9) == pytest.approx(0.0039, abs=1e-4)
    assert mcnemar_exact(0, 0) == 1.0 and mcnemar_exact(5, 5) == 1.0


def test_quote_must_occur_in_the_text_after_whitespace_normalisation():
    q = {"key": "B"}
    text = "Method X  improves the score.\nIt is evaluated on data Y."
    assert grade(q, ReaderAnswer(answer="B", quote="improves the SCORE. It is evaluated"), text)["correct"]
    assert not grade(q, ReaderAnswer(answer="B", quote="improves the score greatly"), text)["correct"]
    wrapped = ReaderAnswer(answer="B", quote="“\"improves the score.” ")
    assert grade(q, wrapped, text)["correct"] and grade(q, ReaderAnswer(answer="B", quote='"'' '), text)["abstain"]
    assert grade(q, ReaderAnswer(answer="not_stated"), text)["abstain"]
    assert grade(q, ReaderAnswer(answer="B"), None)["correct"] and not grade(q, ReaderAnswer(answer="C"), None)["correct"]


@needs_data
def test_draw_is_reproducible_and_drafting_is_checked_and_keyed_by_code():
    questions = json.loads((DATA / "questions.json").read_text(encoding="utf-8"))
    ids = [q["id"] for q in questions]
    assert draw_targets(ids, 20, 20261117) == draw_targets(ids[::-1], 20, 20261117) and len(set(draw_targets(ids, 20, 20261117))) == 20
    papers = json.loads((DATA / "papers.json").read_text(encoding="utf-8"))[questions[0]["question"]]
    listing, sentences = numbered_papers(papers)
    assert listing.startswith("PAPER 1:") and "P1.1 " in listing and len(sentences) == len(papers)
    single = DraftQuestion(kind="single", stem="Which method does the first work propose?", correct="Right", distractors=["W1", "W2", "W3"],
                           evidence=[DraftEvidence(paper=1, sentence=1)])
    comparison = DraftQuestion(kind="comparison", stem="How do the works differ?", correct="Right2", distractors=["X1", "X2", "X3"],
                               evidence=[DraftEvidence(paper=1, sentence=1), DraftEvidence(paper=2, sentence=1)])
    check = draft_check(sentences, {"single": 1, "comparison": 1})
    assert check(DraftAnswer(questions=[single, comparison])) is None
    assert check(DraftAnswer(questions=[single, single])) is not None
    assert check(DraftAnswer(questions=[single.model_copy(update={"stem": "What does P1 do?"}), comparison])) is not None
    assert check(DraftAnswer(questions=[single.model_copy(update={"evidence": [DraftEvidence(paper=1, sentence=99)]}), comparison])) is not None
    built = build_questions("O01", DraftAnswer(questions=[single, comparison]), papers, sentences, 1, 20261117)
    assert [b["id"] for b in built] == ["O01-01", "O01-02"]
    for b, q in zip(built, (single, comparison)):
        assert b["options"][b["key"]] == q.correct and sorted(b["options"].values()) == sorted([q.correct, *q.distractors])
    assert built == build_questions("O01", DraftAnswer(questions=[single, comparison]), papers, sentences, 1, 20261117)


def _question(target, kind, n, checked=True):
    return {"id": f"{target}-{n}", "target_id": target, "kind": kind, "stem": "s", "options": {}, "key": "A", "papers": [], "evidence": [], "checked": checked}


def test_freeze_needs_full_checked_exam_and_detects_changes(tmp_path):
    full = [_question("T1", "single", i) for i in range(3)] + [_question("T1", "comparison", i + 3) for i in range(3)]
    frozen = freeze({"questions": full}, ["T1"])
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps(frozen), encoding="utf-8")
    assert load_frozen(str(path))["sha256"] == exam_hash(full)
    path.write_text(json.dumps({**frozen, "questions": full[:-1] + [{**full[-1], "key": "B"}]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_frozen(str(path))
    with pytest.raises(ValueError):
        freeze({"questions": full[:-1]}, ["T1"])
    assert freeze({"questions": full[:2] + full[3:5]}, ["T1"], short_ok=("T1",))["sha256"]  # a stated exception: 2 + 2 questions
    with pytest.raises(ValueError):
        freeze({"questions": full[:3]}, ["T1"], short_ok=("T1",))  # still needs one question of each kind
    with pytest.raises(ValueError):
        freeze({"questions": [{**full[0], "checked": False}, *full[1:]]}, ["T1"])


def test_score_reports_accuracy_mcnemar_and_per_target_signs():
    qs = [{"id": f"T{t}-{i}", "target_id": f"T{t}", "kind": "single" if i < 2 else "comparison"} for t in (1, 2) for i in range(4)]
    frozen = {"sha256": "h", "questions": qs}

    def arm(flags):
        return {"sha256": "h", "words": {"T1": 100, "T2": 120}, "results": {q["id"]: {"correct": f, "abstain": False} for q, f in zip(qs, flags)}}

    report = score(frozen, {"vera": arm([True] * 8), "other": arm([True, True, False, False, True, False, False, False])}, "vera")
    assert report["arms"]["vera"]["accuracy"] == 1.0 and report["arms"]["other"]["accuracy"] == 0.375
    assert report["arms"]["other"]["baseline_only_right"] == 5 and report["arms"]["other"]["targets_baseline_higher"] == 2
    assert report["arms"]["other"]["holm_p_mcnemar_vs_baseline"] == pytest.approx(mcnemar_exact(5, 0))


@needs_data
def test_draft_plan_only_makes_no_llm_call(monkeypatch, tmp_path):
    monkeypatch.setattr(exam_eval, "call_json", lambda *a, **k: pytest.fail("an LLM call was made without --run"))
    questions = json.loads((DATA / "questions.json").read_text(encoding="utf-8"))
    papers = json.loads((DATA / "papers.json").read_text(encoding="utf-8"))
    exam_eval.draft([questions[0]["id"]], questions, papers, str(tmp_path / "exam.json"), "", 1, execute=False)
    assert not (tmp_path / "exam.json").exists()


@needs_data
def test_q2_checks_equal_length_key_not_longest_and_specific_names():
    from scripts.exam_eval import key_is_longest, names_paper, terms

    questions = json.loads((DATA / "questions.json").read_text(encoding="utf-8"))
    papers = json.loads((DATA / "papers.json").read_text(encoding="utf-8"))[questions[0]["question"]]
    others = papers[1:]
    other_terms = set().union(*[terms(o["title"]) for o in others])
    own = sorted(terms(papers[0]["title"]) - other_terms)
    assert own, "the first paper has no term of its title that no other title has"
    assert names_paper(f"What does the work on {own[0]} propose?", papers[0], others)
    shared = sorted(terms(papers[0]["title"]) & other_terms)
    assert shared and not names_paper(f"What does the paper on {shared[0]} propose?", papers[0], others)
    assert not names_paper("What does the first paper propose?", papers[0], others)
    sentences = [["s"] * 3] * len(papers)
    base = dict(kind="single", stem=f"What does the work on {own[0]} propose?", evidence=[DraftEvidence(paper=1, sentence=1)])
    wide = DraftQuestion(**base, correct="one two three four five six seven eight nine", distractors=["a b", "c d", "e f"])
    assert draft_check(sentences, {"single": 1}, papers)(DraftAnswer(questions=[wide])) is not None  # a spread of 7 words is over the limit of 6
    longer = DraftQuestion(**base, correct="one two three four five", distractors=["a b c d", "e f g", "h i j"])
    assert key_is_longest(longer.correct, longer.distractors)
    assert draft_check(sentences, {"single": 1}, papers, longest_allowed=0)(DraftAnswer(questions=[longer])) is not None
    assert draft_check(sentences, {"single": 1}, papers, longest_allowed=1)(DraftAnswer(questions=[longer])) is None
