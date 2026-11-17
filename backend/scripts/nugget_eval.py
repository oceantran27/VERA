"""Nugget coverage of the arms against the human text (DEC-EVAL-32).

A model splits the human related-work section of a target into nuggets (essential statements); a judge model marks each
nugget present or absent in the prepared prose of an arm (headings, reference list and citation marks removed, the form of
`scripts/ref_metrics.py prepare`); the score of a target is the share present. Controls: the human text judged against its own
nuggets (`human`) and the human text of the next target judged against these nuggets (`mismatch`, the false-positive rate of
the judge). Without `--run` the commands only print the plan (calls and cache hits) and make no LLM call; the prompt pause
of DEC-EVAL-21 applies to both prompts, and a paid run needs the author's approval.

    PYTHONPATH=. python scripts/nugget_eval.py run --human data/oarw/test_50/human.db --arm vera=data/oarw/test_50/vera-v9-r2.db \
        --arm vera-direct=data/oarw/test_50/vera-direct.db --nugget-model M1 --judge-model M2 --out data/oarw/test_50/nugget/results.json [--run]
    PYTHONPATH=. python scripts/nugget_eval.py compare --results data/oarw/test_50/nugget/results.json --baseline vera
    PYTHONPATH=. python scripts/nugget_eval.py sample --results ... --out-dir data/oarw/test_50/nugget/handcheck   # then label, then:
    PYTHONPATH=. python scripts/nugget_eval.py check --dir data/oarw/test_50/nugget/handcheck
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from pathlib import Path

from pydantic import BaseModel

from scripts.blind_compare import wilcoxon_signed_rank
from scripts.cached_llm import AgentAnswerMissing, cache_key, call_json, import_answers, script_settings, write_jobs
from scripts.ref_metrics import load_texts

NUGGET_PROMPT_VERSION = "n1"
JUDGE_PROMPT_VERSION = "j1"
CONTROLS = ("human", "mismatch")

NUGGET_PROMPT = """ROLE
You split a related-work section into nuggets: the essential statements a reader should take from it.

TASK
Read the TEXT and list its nuggets.

RULES
1. A nugget is one self-contained statement about the work the text reports: what a method does, what a study finds, how works relate (one builds on, differs from or agrees with another), or what a group of works has in common.
2. One idea per nugget, at most 30 words. It must be understandable without the text: name the method or topic, never write "they", "this" or "the authors".
3. Use only what the TEXT states. Add no fact, number or judgement of your own.
4. No duplicate nuggets. Skip sentences that only announce structure ("this section reviews...").
5. Give between 5 and 30 nuggets, in the order of the text.

OUTPUT FORMAT
One JSON object and nothing else: {"nuggets": ["first statement", "second statement"]}

TEXT
<<TEXT>>
"""

JUDGE_PROMPT = """ROLE
You check whether a text contains given statements.

TASK
For each numbered NUGGET decide whether the TEXT states it.

RULES
1. present is true only if the TEXT states the whole nugget: every part of it (who, what, which relation) is there, in the same or an equivalent wording.
2. A nugget that the TEXT only hints at, states in part, or that you could infer only with outside knowledge is false.
3. Judge each nugget alone. The order of the nuggets means nothing.
4. Decide from the TEXT only.

OUTPUT FORMAT
One JSON object and nothing else, one entry per nugget, ids 1..N: {"judgments": [{"id": 1, "present": true}, {"id": 2, "present": false}]}

TEXT
<<TEXT>>

NUGGETS
<<NUGGETS>>
"""


class NuggetList(BaseModel):
    nuggets: list[str]


class Judgment(BaseModel):
    id: int
    present: bool


class JudgeAnswer(BaseModel):
    judgments: list[Judgment]


def check_nuggets(answer: NuggetList):
    if not 3 <= len(answer.nuggets) <= 40 or any(not n.strip() for n in answer.nuggets):
        return f"{len(answer.nuggets)} nuggets or an empty nugget"
    return None


def nugget_prompt(text: str) -> str:
    return NUGGET_PROMPT.replace("<<TEXT>>", text)


def judge_prompt(text: str, nuggets: list[str]) -> str:
    listing = "\n".join(f"{i}. {n}" for i, n in enumerate(nuggets, 1))
    return JUDGE_PROMPT.replace("<<TEXT>>", text).replace("<<NUGGETS>>", listing)


def judge_check(count: int):
    def check(answer: JudgeAnswer):
        ids = sorted(j.id for j in answer.judgments)
        return None if ids == list(range(1, count + 1)) else f"ids {ids[:6]}... are not 1..{count}"

    return check


def mismatched(texts: dict[str, str]) -> dict[str, str]:
    """The text of the next target (sorted order, wrapping) for every target: the false-positive control."""
    questions = sorted(texts)
    return {q: texts[questions[(i + 1) % len(questions)]] for i, q in enumerate(questions)}


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p values (no scipy needed)."""
    adjusted, running = {}, 0.0
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    for rank, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * p))
        adjusted[name] = running
    return adjusted


def share(flags: list[bool]) -> float:
    return sum(flags) / len(flags)


def run(human_db: str, arms: dict[str, str], nugget_model: str, judge_model: str, out: str, execute: bool) -> dict:
    human = load_texts(human_db)
    texts: dict[str, dict[str, str]] = {"human": human, "mismatch": mismatched(human)}
    for name, path in arms.items():
        loaded = load_texts(path)
        if set(loaded) != set(human):
            raise ValueError(f"{name}: its questions differ from the human reports ({len(loaded)} against {len(human)})")
        texts[name] = loaded
    cache = str(Path(out).with_name("nugget_cache.json"))
    nugget_settings, judge_settings = script_settings(nugget_model), script_settings(judge_model)
    cached = json.loads(Path(cache).read_text(encoding="utf-8")) if Path(cache).exists() else {}
    calls = [(nugget_settings, NUGGET_PROMPT_VERSION, nugget_prompt(t)) for t in human.values()]
    print(f"nugget calls: {len(calls)}; judge calls: {len(texts) * len(human)} (nuggets must exist first)")
    if not execute:
        hits = sum(cache_key(s.llm_model, v, p) in cached for s, v, p in calls)
        print(f"plan only: {hits} of {len(calls)} nugget calls are cached; add --run to call the models")
        return {}
    nuggets = {q: call_json(nugget_settings, nugget_prompt(t), NuggetList, NUGGET_PROMPT_VERSION, cache, check=check_nuggets)[0].nuggets
               for q, t in human.items()}
    result: dict = {"meta": {"nugget_model": nugget_model or nugget_settings.llm_model, "judge_model": judge_model or judge_settings.llm_model,
                             "nugget_prompt": NUGGET_PROMPT_VERSION, "judge_prompt": JUDGE_PROMPT_VERSION},
                    "nuggets": nuggets, "arms": {}}
    missing: list[dict] = []
    for name, by_question in texts.items():
        per_target = {}
        for question, text in by_question.items():
            try:
                answer, _ = call_json(judge_settings, judge_prompt(text, nuggets[question]), JudgeAnswer, JUDGE_PROMPT_VERSION, cache,
                                      check=judge_check(len(nuggets[question])), extra={"n": len(nuggets[question])})
            except AgentAnswerMissing as absent:  # the judge is an agent: collect what it still has to answer
                missing.append(absent.job)
                continue
            flags = [j.present for j in sorted(answer.judgments, key=lambda j: j.id)]
            per_target[question] = {"present": flags, "words": len(text.split())}
        result["arms"][name] = per_target
        if per_target:
            print(f"{name}: mean share {statistics.mean(share(v['present']) for v in per_target.values()):.3f}")
    if missing:
        jobs_path = str(Path(out).with_name("judge_jobs.jsonl"))
        print(f"{write_jobs(missing, jobs_path)} judge jobs for the agent written to {jobs_path}; import the answers, then run again")
        return {}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def compare(results: dict, baseline: str) -> dict:
    arms = results["arms"]
    questions = sorted(arms[baseline])
    scores = {a: [share(arms[a][q]["present"]) for q in questions] for a in arms}
    report = {a: {"mean_share": statistics.mean(s), "sd": statistics.pstdev(s), "mean_words": statistics.mean(arms[a][q]["words"] for q in questions)}
              for a, s in scores.items()}
    p_values = {a: wilcoxon_signed_rank([x - y for x, y in zip(scores[baseline], scores[a])])
                for a in arms if a != baseline and a not in CONTROLS}
    for a, p in holm(p_values).items():
        report[a]["holm_p_vs_baseline"] = p
        report[a]["targets_baseline_higher"] = sum(x > y for x, y in zip(scores[baseline], scores[a]))
        report[a]["targets_baseline_lower"] = sum(x < y for x, y in zip(scores[baseline], scores[a]))
    return report


def sample(results: dict, texts: dict[str, dict[str, str]], n: int, seed: int, out_dir: str) -> None:
    """Blind sheet of n judge decisions drawn at random from the non-control arms (arm and judge label only in key.csv)."""
    pool = [(a, q, i) for a, per in results["arms"].items() if a not in CONTROLS for q, v in per.items() for i in range(len(v["present"]))]
    drawn = random.Random(seed).sample(pool, n)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(out_dir) / "sheet.csv", "w", encoding="utf-8-sig", newline="") as f, open(Path(out_dir) / "key.csv", "w", encoding="utf-8-sig", newline="") as k:
        sheet, key = csv.writer(f), csv.writer(k)
        sheet.writerow(["row", "nugget", "text", "label"])
        key.writerow(["row", "arm", "question", "nugget_index", "judge"])
        for row, (arm, question, i) in enumerate(drawn, 1):
            sheet.writerow([row, results["nuggets"][question][i], texts[arm][question], ""])
            key.writerow([row, arm, question, i, "present" if results["arms"][arm][question]["present"][i] else "absent"])


def check(sheet_dir: str) -> dict:
    sheet = list(csv.DictReader(open(Path(sheet_dir) / "sheet.csv", encoding="utf-8-sig")))
    key = {r["row"]: r["judge"] for r in csv.DictReader(open(Path(sheet_dir) / "key.csv", encoding="utf-8-sig"))}
    pairs = [(key[r["row"]], r["label"].strip().lower()) for r in sheet]
    if any(label not in ("present", "absent") for _, label in pairs):
        raise ValueError("every row needs the label present or absent")
    return {"n": len(pairs), "agree": sum(j == h for j, h in pairs),
            "judge_present_author_absent": sum(j == "present" and h == "absent" for j, h in pairs),
            "judge_absent_author_present": sum(j == "absent" and h == "present" for j, h in pairs)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--human", required=True)
    r.add_argument("--arm", action="append", required=True, help="name=path/to/db (repeat)")
    r.add_argument("--nugget-model", default="")
    r.add_argument("--judge-model", default="")
    r.add_argument("--out", required=True)
    r.add_argument("--run", action="store_true", help="call the models (paid); without it only the plan is printed")
    c = sub.add_parser("compare")
    c.add_argument("--results", required=True)
    c.add_argument("--baseline", default="vera")
    s = sub.add_parser("sample")
    s.add_argument("--results", required=True)
    s.add_argument("--human", required=True)
    s.add_argument("--arm", action="append", required=True)
    s.add_argument("--n", type=int, default=60)
    s.add_argument("--seed", type=int, default=20261117)
    s.add_argument("--out-dir", required=True)
    i = sub.add_parser("import-answers", help="validate and cache the answers an agent wrote for judge_jobs.jsonl")
    i.add_argument("--jobs", required=True)
    i.add_argument("--answers", required=True)
    i.add_argument("--cache", required=True)
    k = sub.add_parser("check")
    k.add_argument("--dir", required=True)
    args = parser.parse_args()
    if args.command == "run":
        run(args.human, dict(a.split("=", 1) for a in args.arm), args.nugget_model, args.judge_model, args.out, args.run)
    elif args.command == "compare":
        print(json.dumps(compare(json.loads(Path(args.results).read_text(encoding="utf-8")), args.baseline), indent=2))
    elif args.command == "import-answers":
        print(json.dumps(import_answers(args.jobs, args.answers, args.cache, JudgeAnswer, lambda job: judge_check(job["extra"]["n"])), indent=2))
    elif args.command == "sample":
        texts = {"human": load_texts(args.human), **{n: load_texts(p) for n, p in (a.split("=", 1) for a in args.arm)}}
        sample(json.loads(Path(args.results).read_text(encoding="utf-8")), texts, args.n, args.seed, args.out_dir)
    else:
        print(json.dumps(check(args.dir), indent=2))


if __name__ == "__main__":
    main()
