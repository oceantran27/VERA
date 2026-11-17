"""Reading-comprehension exam of the arms (DEC-EVAL-29; design.md section 6 item 8).

draw       draw the exam targets with a stated seed (0 LLM calls)
draft      a model drafts, from the given abstracts alone, 3 single-paper and 3 comparison questions per target (fills up to that
           number; code builds the option order and the key); plan only without --run
sheet      write the check sheet for the supervisor (accept column y/n)       apply-check   read it back, move rejected questions out
freeze     refuse unless every target holds 3 + 3 checked questions; store date and sha256; the reader runs only on a frozen exam
read       a fixed reader model answers each question from the prepared prose of one arm (or with no text: --closed-book), quotes one
           passage, code checks the quote occurs in the text; plan only without --run
score      accuracy with exact intervals, by kind, abstain rate, words, closed-book floor, exact McNemar of the baseline against each arm

The reader is a test taker with a fixed key, not a judge. The prompt pause of DEC-EVAL-21 applies to both prompts; a paid run needs
the author's approval.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import statistics
from collections import defaultdict
from datetime import date
from math import comb
from pathlib import Path

from pydantic import BaseModel, model_validator

from app.utils.sentence_splitter import split_abstract_into_sentences
from scripts.blind_compare import clopper_pearson
from scripts.cached_llm import AgentAnswerMissing, call_json, import_answers, script_settings, write_jobs
from scripts.nugget_eval import holm
from scripts.ref_metrics import load_texts

DRAFT_PROMPT_VERSION = "q2"
READER_PROMPT_VERSION = "r1"
PER_KIND = 3
DRAFT_ROUNDS = 10
LETTERS = "ABCD"

DRAFT_PROMPT = """ROLE
You write multiple-choice reading questions for an exam about a set of scientific papers.

TASK
From the PAPERS below, write <<NEED>> new questions. Every sentence of an abstract is numbered "P<paper>.<sentence>".

RULES
1. kind "single": a question about ONE paper (its method, data, finding or limit). kind "comparison": a question that needs TWO OR MORE papers (how they differ, what they share, which one builds on or contradicts another).
2. Every question must be answerable from the abstracts alone. Use no outside knowledge. List in "evidence" the abstract sentences that decide the answer (paper number and sentence number); a comparison needs evidence from at least two papers.
3. The reader never sees the numbering and never sees the abstracts, only a related-work text about these papers. So never write "P3", "paper 3" or a sentence number in a question or an option. Identify every paper by the specific method, technique, task or dataset name that its title contains (for example "the paper on Cost-based Centering"). Never identify a paper by a generic topic word that other papers in the list share (not "the paper on centering"), and never by its position ("the first paper").
4. Write the three wrong options first ("distractors"), each of 8 to 14 words, then write the correct option ("correct") with 8 to 14 words and no more words than the longest wrong option. The four options of a question have the same style, and the longest and the shortest differ by at most 4 words. A wrong option must be clearly wrong according to the abstracts and still plausible for someone who has not read them. The correct option must not be recognisable by its length: it is the longest of its four options in no more than 3 of the 6 questions of this target. None of the options contains the words "all of the above" or "none of the above".
5. Do not repeat or rephrase the questions listed under ALREADY WRITTEN.
6. Write exactly the number of questions of each kind that NEED asks for.

OUTPUT FORMAT
One JSON object and nothing else:
{"questions": [{"kind": "single", "stem": "...", "distractors": ["...", "...", "..."], "correct": "...", "evidence": [{"paper": 1, "sentence": 2}]}]}

NEED
<<NEED>>

ALREADY WRITTEN
<<EXISTING>>

PAPERS
<<PAPERS>>
"""

READER_PROMPT = """ROLE
You answer a multiple-choice question about a text.

TASK
Read the TEXT, then answer the QUESTION with one letter.

RULES
1. Use only the TEXT. Do not use outside knowledge.
2. If the TEXT does not state what is needed to answer, answer "not_stated".
3. In "quote" copy ONE passage of the TEXT that supports your answer, word for word, at most 60 words. Leave it empty when the answer is "not_stated".

OUTPUT FORMAT
One JSON object and nothing else: {"answer": "B", "quote": "passage copied from the text"}

TEXT
<<TEXT>>

QUESTION
<<QUESTION>>
"""

CLOSED_BOOK_PROMPT = """ROLE
You answer a multiple-choice question.

TASK
No text is given. Answer the QUESTION from your own knowledge with the most likely letter.

OUTPUT FORMAT
One JSON object and nothing else: {"answer": "B"}

QUESTION
<<QUESTION>>
"""


class DraftEvidence(BaseModel):
    paper: int
    sentence: int


class DraftQuestion(BaseModel):
    kind: str
    stem: str
    correct: str
    distractors: list[str]
    evidence: list[DraftEvidence]

    @model_validator(mode="after")
    def keep_three_closest_in_length(self):
        """A model sometimes writes four wrong options: keep the three closest in length to the correct one (the length rule needs them)."""
        if len(self.distractors) > 3:
            size = len(self.correct.split())
            self.distractors = sorted(self.distractors, key=lambda d: abs(len(d.split()) - size))[:3]
        return self


class DraftAnswer(BaseModel):
    questions: list[DraftQuestion]

    @model_validator(mode="before")
    @classmethod
    def unwrap_list(cls, value):
        """A model sometimes returns [{"questions": [...]}] or the bare list of questions instead of the object."""
        if isinstance(value, list):
            if len(value) == 1 and isinstance(value[0], dict) and "questions" in value[0]:
                return value[0]
            return {"questions": value}
        return value


class ReaderAnswer(BaseModel):
    answer: str
    quote: str = ""


# ---- targets and drafting ------------------------------------------------------------------------------------------------------


def draw_targets(question_ids: list[str], n: int, seed: int) -> list[str]:
    return sorted(random.Random(seed).sample(sorted(question_ids), n))


def numbered_papers(papers: list[dict]) -> tuple[str, list[list[str]]]:
    sentences = [[s.text for s in split_abstract_into_sentences(p["abstract"])] for p in papers]
    blocks = []
    for number, (paper, texts) in enumerate(zip(papers, sentences), 1):
        lines = "\n".join(f"P{number}.{i} {t}" for i, t in enumerate(texts, 1))
        blocks.append(f"PAPER {number}: {paper['title']} ({paper.get('year') or 'n.d.'})\n{lines}")
    return "\n\n".join(blocks), sentences


STOP = frozenset("""the and for with from that this these those into onto over under between among their there which while about using based
also than then them they have has had are was were been being such more most each other both only very can may""".split())
MAX_SPREAD = 6  # words between the longest and the shortest option of one question
MAX_KEY_LONGEST = 3  # questions of one target whose correct option is strictly the longest


def terms(text: str) -> set[str]:
    """Words of at least 5 letters, acronyms of at least 3 capitals and bigrams of non-stopwords, lower case, a plural s removed:
    the vocabulary that can name a paper."""
    raw = re.findall(r"[A-Za-z][A-Za-z\-]+", text)
    words = [w.lower().rstrip("s") if len(w) > 4 and not w.lower().endswith("ss") else w.lower() for w in raw]
    content = [w for w in words if w not in STOP and len(w) >= 3]
    acronyms = {w.lower() for w in raw if len(w) >= 3 and w.isupper()}
    return {w for w in content if len(w) >= 5} | acronyms | {f"{a} {b}" for a, b in zip(words, words[1:]) if a in content and b in content}


def names_paper(stem: str, paper: dict, others: list[dict]) -> bool:
    """The stem names `paper`: either it holds terms of its title that no other title holds all of, or a term of its title or
    abstract that occurs in no other paper of the target (a method named only in the abstract, for example a dataset name)."""
    shared = terms(stem) & terms(paper["title"])
    if shared and not any(shared <= terms(o["title"]) for o in others):
        return True
    other_all = set().union(*[terms(o["title"] + " " + o["abstract"]) for o in others]) if others else set()
    return bool((terms(stem) & terms(paper["title"] + " " + paper["abstract"])) - other_all)


def key_is_longest(correct: str, distractors: list[str]) -> bool:
    return len(correct.split()) > max(len(d.split()) for d in distractors)


def question_problem(q: DraftQuestion, papers_sentences: list[list[str]], papers: list[dict] | None) -> str | None:
    """Faults of one drafted question that do not depend on the other questions (None when it is valid)."""
    options = [q.correct, *q.distractors]
    if q.kind not in ("single", "comparison") or not q.stem.strip() or len(q.distractors) != 3:
        return f"the question needs kind 'single' or 'comparison' (got {q.kind!r}), a stem and exactly three distractors (got {len(q.distractors)})"
    if len({o.strip().casefold() for o in options}) != 4 or any(not o.strip() for o in options):
        return "options are empty or not distinct"
    if re.search(r"\b[Pp]\d+\b|\bpaper \d+\b", " ".join([q.stem, *options])):
        return "a paper number appears in the question"
    lengths = [len(o.split()) for o in options]
    if max(lengths) - min(lengths) > MAX_SPREAD:
        return f"the options of '{q.stem[:50]}' differ by {max(lengths) - min(lengths)} words (at most {MAX_SPREAD})"
    if not q.evidence:
        return "no evidence"
    for e in q.evidence:
        if not (1 <= e.paper <= len(papers_sentences) and 1 <= e.sentence <= len(papers_sentences[e.paper - 1])):
            return f"evidence P{e.paper}.{e.sentence} does not exist"
    owners = {e.paper for e in q.evidence}
    if (q.kind == "single" and len(owners) != 1) or (q.kind == "comparison" and len(owners) < 2):
        return f"a {q.kind} question needs {'one' if q.kind == 'single' else 'at least two'} papers of evidence"
    if papers is not None:
        unnamed = []
        for number in sorted(owners):
            others = [p for i, p in enumerate(papers, 1) if i != number]
            if not names_paper(q.stem, papers[number - 1], others):
                unnamed.append(number)
        named = len(owners) - len(unnamed)
        if (q.kind == "single" and unnamed) or (q.kind == "comparison" and named < 2):
            number = unnamed[0]
            title = papers[number - 1]["title"]
            hint = sorted(terms(title) - set().union(*[terms(o["title"]) for i, o in enumerate(papers, 1) if i != number]))[:5]
            return (f"the question '{q.stem[:60]}' does not name paper {number} (title: '{title}'); a single question must name its paper and a "
                    f"comparison question at least two of its papers; write the specific name or method in the question, for example one of {hint}"
                    + (' Do not write "Which papers ..." questions: name two papers and ask how they differ or what they share.' if q.kind == "comparison" else ""))
    return None


def draft_check(papers_sentences: list[list[str]], need: dict[str, int], papers: list[dict] | None = None, longest_allowed: int = MAX_KEY_LONGEST):
    """Batch check: every question valid, the kinds as needed, and the correct option the longest in at most `longest_allowed` of them."""
    def check(answer: DraftAnswer):
        kinds = defaultdict(int)
        for q in answer.questions:
            kinds[q.kind] += 1
            problem = question_problem(q, papers_sentences, papers)
            if problem:
                return problem
        longest = sum(key_is_longest(q.correct, q.distractors) for q in answer.questions)
        if longest > longest_allowed:
            return f"the correct option is the longest in {longest} questions (at most {longest_allowed} for this target)"
        return None if dict(kinds) == {k: v for k, v in need.items() if v} else f"kinds {dict(kinds)} are not {need}"

    return check


def build_questions(target_id: str, answer: DraftAnswer, papers: list[dict], sentences: list[list[str]], first_index: int, seed: int) -> list[dict]:
    """Shuffle the options of each drafted question with a seed per question, so the key letter is chosen by code, not by the model."""
    built = []
    for offset, q in enumerate(answer.questions):
        qid = f"{target_id}-{first_index + offset:02d}"
        options = [q.correct.strip(), *[d.strip() for d in q.distractors]]
        random.Random(f"{seed}-{qid}").shuffle(options)
        owners = sorted({e.paper for e in q.evidence})
        built.append({
            "id": qid, "target_id": target_id, "kind": q.kind, "stem": q.stem.strip(),
            "options": dict(zip(LETTERS, options)), "key": LETTERS[options.index(q.correct.strip())],
            "papers": [papers[i - 1]["id"] for i in owners],
            "evidence": [{"paper_id": papers[e.paper - 1]["id"], "sentence": sentences[e.paper - 1][e.sentence - 1]} for e in q.evidence],
            "checked": False,
        })
    return built


def draft(targets: list[str], questions: list[dict], papers_by_question: dict[str, list[dict]], exam_path: str, model: str, seed: int, execute: bool) -> None:
    exam = json.loads(Path(exam_path).read_text(encoding="utf-8")) if Path(exam_path).exists() else {"questions": []}
    settings, cache = script_settings(model), str(Path(exam_path).with_name("exam_cache.json"))
    by_id = {q["id"]: q for q in questions}
    shortfalls: list[str] = []
    jobs: list[dict] = []  # drafts an agent model ("agent:<who>") still has to write
    for target in targets:
        have = [q for q in exam["questions"] if q["target_id"] == target]
        need = {k: PER_KIND - sum(q["kind"] == k for q in have) for k in ("single", "comparison")}
        if not any(need.values()):
            continue
        papers = papers_by_question[by_id[target]["question"]]
        listing, sentences = numbered_papers(papers)
        allowed = MAX_KEY_LONGEST - sum(key_is_longest(q["options"][q["key"]], [v for c, v in q["options"].items() if c != q["key"]]) for q in have)
        print(f"{target}: need {need}")
        if not execute:
            continue
        accepted: list[DraftQuestion] = []
        remaining, feedback = dict(need), ""
        for attempt in range(1, DRAFT_ROUNDS + 1):  # keep the valid questions of a round and ask again only for the missing ones
            existing = "\n".join([f"- {q['stem']}" for q in have] + [f"- {q.stem}" for q in accepted]) or "(none)"
            prompt = (DRAFT_PROMPT.replace("<<NEED>>", json.dumps(remaining)).replace("<<EXISTING>>", existing).replace("<<PAPERS>>", listing))
            if feedback:  # at temperature 0 a plain retry would repeat the answer, so the faults are shown to the model
                prompt += f"\nYOUR PREVIOUS ANSWER HAD THESE FAULTS: {feedback}\nWrite new questions (attempt {attempt}) and fix exactly this.\n"
            try:
                answer, _ = call_json(settings, prompt, DraftAnswer, DRAFT_PROMPT_VERSION, cache, attempts=1, extra={"target": target, "need": remaining})
            except AgentAnswerMissing as absent:
                jobs.append(absent.job)
                break
            except ValueError as exc:
                feedback = f"the answer was not one JSON object {{\"questions\": [...]}} of valid questions ({str(exc)[:120]})"
                continue
            faults = []
            for q in answer.questions:
                problem = question_problem(q, sentences, papers)
                if problem is None and remaining.get(q.kind, 0) <= 0:
                    problem = f"no more {q.kind} questions are needed"
                if problem is None and key_is_longest(q.correct, q.distractors):
                    if allowed <= 0:
                        problem = f"the correct option of '{q.stem[:50]}' is the longest; make the correct option no longer than a wrong one"
                    else:
                        allowed -= 1
                if problem:
                    faults.append(problem)
                else:
                    accepted.append(q)
                    remaining[q.kind] -= 1
            feedback = "; ".join(faults[:4])
            print(f"  round: {len(accepted)} accepted, missing {remaining}" + (f", faults: {feedback[:160]}" if feedback else ""))
            if not any(remaining.values()):
                break
        if any(remaining.values()) and jobs and jobs[-1]["extra"].get("target") == target:
            pass  # waiting for the agent: not a shortfall
        elif any(remaining.values()):  # keep what is valid, go on with the other targets and report the shortfall at the end
            shortfalls.append(f"{target}: missing {remaining} after {DRAFT_ROUNDS} rounds ({feedback[:200]})")
        used = [int(q["id"].rsplit("-", 1)[1]) for q in exam["questions"] + exam.get("rejected", []) if q["target_id"] == target]
        built = build_questions(target, DraftAnswer(questions=accepted), papers, sentences, max(used, default=0) + 1, seed)
        exam["questions"] += [{**b, "drafted_by": settings.llm_model} for b in built]
        Path(exam_path).write_text(json.dumps(exam, ensure_ascii=False, indent=2), encoding="utf-8")  # keep the targets done so far
    if execute:
        Path(exam_path).write_text(json.dumps(exam, ensure_ascii=False, indent=2), encoding="utf-8")
        if jobs:
            jobs_path = str(Path(exam_path).with_name("draft_jobs.jsonl"))
            print(f"{write_jobs(jobs, jobs_path)} draft jobs for the agent written to {jobs_path}; import the answers, then run draft again")
        if shortfalls:
            raise ValueError("incomplete targets: " + " | ".join(shortfalls))
    else:
        print("plan only; add --run to call the model")


# ---- supervisor check, freeze --------------------------------------------------------------------------------------------------


def write_sheet(exam: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "kind", "stem", "A", "B", "C", "D", "key", "evidence", "accept (y/n)", "note"])
        for q in exam["questions"]:
            if not q["checked"]:
                w.writerow([q["id"], q["kind"], q["stem"], *[q["options"][c] for c in LETTERS], q["key"],
                            " || ".join(e["sentence"] for e in q["evidence"]), "", ""])


def apply_check(exam: dict, sheet_path: str) -> dict:
    rows = {r["id"]: r for r in csv.DictReader(open(sheet_path, encoding="utf-8-sig"))}
    kept, rejected = [], exam.get("rejected", [])
    for q in exam["questions"]:
        row = rows.get(q["id"])
        if q["checked"] or row is None:
            kept.append(q)
            continue
        verdict = row["accept (y/n)"].strip().lower()
        if verdict == "y":
            kept.append({**q, "checked": True})
        elif verdict == "n":
            rejected.append({**q, "note": row["note"]})
        else:
            raise ValueError(f"{q['id']}: accept column must be y or n")
    exam["questions"], exam["rejected"] = kept, rejected
    return {"kept": len(kept), "rejected": len(rejected)}


def exam_hash(questions: list[dict]) -> str:
    return hashlib.sha256(json.dumps(questions, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def freeze(exam: dict, targets: list[str], short_ok: tuple[str, ...] = ()) -> dict:
    """`short_ok` names targets accepted with fewer than 3 + 3 questions (at least one of each kind), a stated exception."""
    counts = defaultdict(int)
    for q in exam["questions"]:
        if not q["checked"]:
            raise ValueError(f"{q['id']} is not checked")
        counts[(q["target_id"], q["kind"])] += 1
    short = [(t, k) for t in targets for k in ("single", "comparison")
             if (counts[(t, k)] != PER_KIND if t not in short_ok else not 1 <= counts[(t, k)] <= PER_KIND)]
    if short:
        raise ValueError(f"targets without {PER_KIND}+{PER_KIND} checked questions: {short}")
    return {"frozen_on": date.today().isoformat(), "sha256": exam_hash(exam["questions"]), "targets": targets, "questions": exam["questions"]}


def load_frozen(path: str) -> dict:
    frozen = json.loads(Path(path).read_text(encoding="utf-8"))
    if exam_hash(frozen["questions"]) != frozen["sha256"]:
        raise ValueError("the exam changed after the freeze")
    return frozen


# ---- reader --------------------------------------------------------------------------------------------------------------------


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def format_question(q: dict) -> str:
    return q["stem"] + "\n" + "\n".join(f"{c}. {q['options'][c]}" for c in LETTERS)


def reader_check(answer: ReaderAnswer, closed: bool = False):
    allowed = set(LETTERS) | (set() if closed else {"not_stated"})
    return None if answer.answer in allowed else f"answer {answer.answer!r} is not one of {sorted(allowed)}"


def grade(q: dict, answer: ReaderAnswer, text: str | None) -> dict:
    """Correct only if the letter equals the key and (with a text) the quote occurs in it; no valid quote counts as not stated."""
    if text is None:
        return {"answer": answer.answer, "quote_valid": None, "abstain": False, "correct": answer.answer == q["key"]}
    quote = answer.quote.strip("\"'“”’‘ ")  # a model may wrap the quote in quotation marks
    valid = bool(norm(quote)) and norm(quote) in norm(text)
    abstain = answer.answer == "not_stated" or not valid
    return {"answer": answer.answer, "quote": answer.quote, "quote_valid": valid, "abstain": abstain,
            "correct": (not abstain) and answer.answer == q["key"]}


def read_arm(frozen: dict, texts: dict[str, str] | None, id_to_question: dict[str, str], model: str, out: str, execute: bool) -> dict:
    settings, cache = script_settings(model), str(Path(out).with_name("reader_cache.json"))
    closed = texts is None
    results, missing = {}, []
    print(f"{len(frozen['questions'])} reader calls ({'closed book' if closed else 'with text'})")
    if not execute:
        print("plan only; add --run to call the model")
        return {}
    for q in frozen["questions"]:
        text = None if closed else texts[id_to_question[q["target_id"]]]
        base = CLOSED_BOOK_PROMPT if closed else READER_PROMPT.replace("<<TEXT>>", text)
        prompt = base.replace("<<QUESTION>>", format_question(q))
        try:
            answer, _ = call_json(settings, prompt, ReaderAnswer, READER_PROMPT_VERSION, cache, check=lambda a: reader_check(a, closed),
                                  extra={"closed": closed})
        except AgentAnswerMissing as absent:  # the reader is an agent: collect what it still has to answer
            missing.append(absent.job)
            continue
        results[q["id"]] = grade(q, answer, text)
    if missing:
        jobs_path = str(Path(out).with_name(f"{Path(out).stem}_jobs.jsonl"))
        print(f"{write_jobs(missing, jobs_path)} reader jobs for the agent written to {jobs_path}; import the answers, then run again")
        return {}
    payload = {"model": settings.llm_model, "closed_book": closed, "sha256": frozen["sha256"], "words": (
        None if closed else {t: len(texts[id_to_question[t]].split()) for t in frozen["targets"]}), "results": results}
    Path(out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


# ---- scoring -------------------------------------------------------------------------------------------------------------------


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact p of the discordant pairs (only_a right in A only, only_b right in B only)."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n)


def score(frozen: dict, arms: dict[str, dict], baseline: str) -> dict:
    questions = {q["id"]: q for q in frozen["questions"]}
    report: dict = {"questions": len(questions), "arms": {}}
    for name, payload in arms.items():
        if payload["sha256"] != frozen["sha256"]:
            raise ValueError(f"{name}: read on another exam")
        res = payload["results"]
        correct = sum(r["correct"] for r in res.values())
        low, high = clopper_pearson(correct, len(res))
        row = {"accuracy": correct / len(res), "interval": [low, high], "abstain_rate": statistics.mean(bool(r["abstain"]) for r in res.values()),
               "by_kind": {k: statistics.mean(r["correct"] for i, r in res.items() if questions[i]["kind"] == k) for k in ("single", "comparison")}}
        if payload["words"]:
            row["mean_words"] = statistics.mean(payload["words"].values())
        report["arms"][name] = row
    p_values = {}
    for name, payload in arms.items():
        if name in (baseline, "closed-book"):
            continue
        a, b = arms[baseline]["results"], payload["results"]
        only_a = sum(a[i]["correct"] and not b[i]["correct"] for i in a)
        only_b = sum(b[i]["correct"] and not a[i]["correct"] for i in a)
        p_values[name] = mcnemar_exact(only_a, only_b)
        per_target = defaultdict(lambda: [0, 0, 0])
        for i in a:
            per_target[questions[i]["target_id"]][0] += a[i]["correct"]
            per_target[questions[i]["target_id"]][1] += b[i]["correct"]
            per_target[questions[i]["target_id"]][2] += 1
        diffs = [(x - y) / n for x, y, n in per_target.values()]
        report["arms"][name].update({"baseline_only_right": only_a, "arm_only_right": only_b, "targets_baseline_higher": sum(d > 0 for d in diffs),
                                     "targets_baseline_lower": sum(d < 0 for d in diffs), "mean_target_difference": statistics.mean(diffs)})
    for name, p in holm(p_values).items():
        report["arms"][name]["holm_p_mcnemar_vs_baseline"] = p
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--questions-file", required=True)
    d.add_argument("--n", type=int, default=20)
    d.add_argument("--seed", type=int, default=20261117)
    d.add_argument("--out", required=True)
    f = sub.add_parser("draft")
    for a in ("--questions-file", "--papers-file", "--targets-file", "--exam"):
        f.add_argument(a, required=True)
    f.add_argument("--model", default="")
    f.add_argument("--seed", type=int, default=20261117)
    f.add_argument("--run", action="store_true")
    s = sub.add_parser("sheet")
    s.add_argument("--exam", required=True)
    s.add_argument("--out", required=True)
    c = sub.add_parser("apply-check")
    c.add_argument("--exam", required=True)
    c.add_argument("--sheet", required=True)
    z = sub.add_parser("freeze")
    z.add_argument("--exam", required=True)
    z.add_argument("--targets-file", required=True)
    z.add_argument("--out", required=True)
    z.add_argument("--short-ok", nargs="*", default=[], help="targets accepted with fewer than 3 + 3 questions (stated in plan.md)")
    r = sub.add_parser("read")
    r.add_argument("--frozen", required=True)
    r.add_argument("--questions-file", required=True)
    r.add_argument("--arm", help="name=path/to/db")
    r.add_argument("--closed-book", action="store_true")
    r.add_argument("--model", default="")
    r.add_argument("--out", required=True)
    r.add_argument("--run", action="store_true")
    i = sub.add_parser("import-answers", help="validate and cache the answers an agent wrote for a reader jobs file")
    i.add_argument("--jobs", required=True)
    i.add_argument("--answers", required=True)
    i.add_argument("--cache", required=True)
    j = sub.add_parser("import-drafts", help="validate and cache the questions an agent wrote for draft_jobs.jsonl (schema only; `draft` checks every question)")
    j.add_argument("--jobs", required=True)
    j.add_argument("--answers", required=True)
    j.add_argument("--cache", required=True)
    o = sub.add_parser("score")
    o.add_argument("--frozen", required=True)
    o.add_argument("--results", action="append", required=True, help="name=path/to/results.json (repeat; the closed book is named closed-book)")
    o.add_argument("--baseline", default="vera")
    args = parser.parse_args()
    load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))  # noqa: E731
    if args.command == "draw":
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(draw_targets([q["id"] for q in load(args.questions_file)], args.n, args.seed)), encoding="utf-8")
    elif args.command == "draft":
        draft(load(args.targets_file), load(args.questions_file), load(args.papers_file), args.exam, args.model, args.seed, args.run)
    elif args.command == "sheet":
        write_sheet(load(args.exam), args.out)
    elif args.command == "apply-check":
        exam = load(args.exam)
        print(apply_check(exam, args.sheet))
        Path(args.exam).write_text(json.dumps(exam, ensure_ascii=False, indent=2), encoding="utf-8")
    elif args.command == "freeze":
        Path(args.out).write_text(json.dumps(freeze(load(args.exam), load(args.targets_file), tuple(args.short_ok)), ensure_ascii=False, indent=2), encoding="utf-8")
    elif args.command == "read":
        frozen = load_frozen(args.frozen)
        id_to_question = {q["id"]: q["question"] for q in load(args.questions_file)}
        texts = None if args.closed_book else load_texts(args.arm.split("=", 1)[1])
        read_arm(frozen, texts, id_to_question, args.model, args.out, args.run)
    elif args.command == "import-answers":
        print(json.dumps(import_answers(args.jobs, args.answers, args.cache, ReaderAnswer,
                                        lambda job: (lambda a: reader_check(a, job["extra"]["closed"]))), indent=2))
    elif args.command == "import-drafts":
        print(json.dumps(import_answers(args.jobs, args.answers, args.cache, DraftAnswer, lambda job: (lambda a: None if a.questions else "no questions")), indent=2))
    else:
        arms = {n: load(p) for n, p in (a.split("=", 1) for a in args.results)}
        print(json.dumps(score(load_frozen(args.frozen), arms, args.baseline), indent=2))


if __name__ == "__main__":
    main()
