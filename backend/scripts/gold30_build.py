"""Build the 30-abstract gold set for P1/P2 extraction quality (DEC-EVAL-02). Research tooling.

Roles (P1) are labeled from scratch with NO model column, so the labeling is independent.
Entities (P2) are corrected from the current tagger's output (faster; disclose that the P2 gold is
"reviewer-corrected", which can flatter the model it started from).

  sample  pick 30 abstracts (seeded, one per question, 4-12 sentences) from the saved retrieval caches
  export  write gold30_roles.csv, gold30_entities.csv, gold30_guide.md (runs the CURRENT P2 pipeline)
  import  read the labeled CSVs, locate character offsets, write gold30.json

Files live in app/evaluation/data/gold30/. Usage (from backend/):
    python scripts/gold30_build.py sample
    python scripts/gold30_build.py export
    python scripts/gold30_build.py import
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.role_inputs import LABELS  # noqa: E402
from app.utils.sentence_splitter import split_abstract_into_sentences  # noqa: E402

ENTITY_TYPES = ("Task", "Method", "Metric", "Material", "OtherScientificTerm", "Generic")
SEED = 17
N_ABSTRACTS = 30
MIN_SENTENCES, MAX_SENTENCES = 4, 12
MAX_CHARS = 1800  # keeps every abstract well under 512 wordpieces

GOLD_DIR = Path("app/evaluation/data/gold30")
CACHE_GLOB = "app/evaluation/data/phase2/_v2_whole_abstract/run_cache/Q*.json"  # stable copy, not the live cache

ROLE_FIELDS = ["abstract_id", "sent_idx", "sentence", "my_role"]
ENTITY_FIELDS = [
    "abstract_id", "sent_idx", "sentence", "pred_start", "pred_end", "pred_text", "pred_type",
    "final_text", "final_type", "occurrence", "note",
]


def split_sentences(abstract: str) -> list[dict]:
    return [
        {"idx": i, "start": s.start_char, "end": s.end_char, "text": s.text}
        for i, s in enumerate(split_abstract_into_sentences(abstract))
    ]


def is_eligible(abstract: str, sentences: list[dict]) -> bool:
    return MIN_SENTENCES <= len(sentences) <= MAX_SENTENCES and len(abstract) <= MAX_CHARS


def sample_abstracts(pool: list[dict], n: int = N_ABSTRACTS, seed: int = SEED) -> list[dict]:
    """One eligible abstract from each of `n` randomly ordered questions. pool items need
    question_id, paper_id, title, abstract."""
    rng = random.Random(seed)
    by_question: dict[str, list[dict]] = {}
    for item in pool:
        by_question.setdefault(item["question_id"], []).append(item)
    questions = sorted(by_question)
    rng.shuffle(questions)
    docs: list[dict] = []
    seen_papers: set[str] = set()
    for qid in questions:
        candidates = sorted(by_question[qid], key=lambda x: x["paper_id"])
        rng.shuffle(candidates)
        for item in candidates:
            sentences = split_sentences(item["abstract"])
            if item["paper_id"] in seen_papers or not is_eligible(item["abstract"], sentences):
                continue
            seen_papers.add(item["paper_id"])
            docs.append({**item, "abstract_id": f"G{len(docs) + 1:02d}", "sentences": sentences})
            break
        if len(docs) == n:
            break
    return docs


def role_rows(docs: list[dict]) -> list[dict]:
    return [
        {"abstract_id": d["abstract_id"], "sent_idx": s["idx"], "sentence": s["text"], "my_role": ""}
        for d in docs
        for s in d["sentences"]
    ]


def entity_rows(docs: list[dict], predict: Callable[[str, list[dict]], list]) -> list[dict]:
    """One row per predicted span, prefilled so the annotator only edits. `predict(abstract, sentences)`
    returns objects with start/end/text/label (document coordinates)."""
    rows = []
    for d in docs:
        for span in predict(d["abstract"], d["sentences"]):
            sent = next(s for s in d["sentences"] if s["start"] <= span.start and span.end <= s["end"])
            rows.append(
                {
                    "abstract_id": d["abstract_id"], "sent_idx": sent["idx"], "sentence": sent["text"],
                    "pred_start": span.start, "pred_end": span.end, "pred_text": span.text, "pred_type": span.label,
                    "final_text": span.text, "final_type": span.label, "occurrence": "", "note": "",
                }
            )
    return rows


def locate(sentence_text: str, sentence_start: int, text: str, occurrence: str) -> tuple[int, int]:
    """Document offsets of `text` inside the sentence; `occurrence` (1-based) picks one when repeated."""
    positions, at = [], sentence_text.find(text)
    while at != -1:
        positions.append(at)
        at = sentence_text.find(text, at + 1)
    if not positions:
        raise ValueError(f"{text!r} does not occur in the sentence")
    if occurrence.strip():
        k = int(occurrence)
        if not 1 <= k <= len(positions):
            raise ValueError(f"occurrence {k} of {text!r} requested but it occurs {len(positions)} time(s)")
        at = positions[k - 1]
    elif len(positions) == 1:
        at = positions[0]
    else:
        raise ValueError(f"{text!r} occurs {len(positions)} times in the sentence; fill the occurrence column (1-based)")
    return sentence_start + at, sentence_start + at + len(text)


def import_gold(docs: list[dict], roles: list[dict], entities: list[dict]) -> list[dict]:
    by_id = {d["abstract_id"]: d for d in docs}
    role_of: dict[tuple[str, int], str] = {}
    for row in roles:
        label = row["my_role"].strip().upper()
        if label not in LABELS:
            raise ValueError(f"{row['abstract_id']} sentence {row['sent_idx']}: my_role {row['my_role']!r} is not one of {LABELS}")
        role_of[(row["abstract_id"], int(row["sent_idx"]))] = label

    gold_entities: dict[str, set[tuple[int, int, str, int]]] = {d["abstract_id"]: set() for d in docs}
    for row in entities:
        final_text = row["final_text"].strip()
        if not final_text:
            continue  # deleted by the annotator
        doc = by_id[row["abstract_id"]]
        sent = doc["sentences"][int(row["sent_idx"])]
        etype = row["final_type"].strip()
        if etype not in ENTITY_TYPES:
            raise ValueError(f"{row['abstract_id']} {final_text!r}: final_type {etype!r} is not one of {ENTITY_TYPES}")
        unchanged = row.get("pred_text") == final_text and str(row.get("pred_start", "")).strip() != ""
        if unchanged:
            start, end = int(row["pred_start"]), int(row["pred_end"])
        else:
            start, end = locate(sent["text"], sent["start"], final_text, row.get("occurrence", ""))
        gold_entities[doc["abstract_id"]].add((start, end, etype, sent["idx"]))

    gold = []
    for d in docs:
        sentences = []
        for s in d["sentences"]:
            role = role_of.get((d["abstract_id"], s["idx"]))
            if role is None:
                raise ValueError(f"{d['abstract_id']} sentence {s['idx']} has no role row")
            sentences.append({**s, "role": role})
        ents = []
        for start, end, etype, sent_idx in sorted(gold_entities[d["abstract_id"]]):
            if not d["abstract"][start:end]:
                raise ValueError(f"{d['abstract_id']}: empty span at {start}:{end}")
            ents.append({"start": start, "end": end, "text": d["abstract"][start:end], "type": etype, "sent_idx": sent_idx})
        gold.append({**{k: d[k] for k in ("abstract_id", "paper_id", "question_id", "title", "abstract")}, "sentences": sentences, "entities": ents})
    return gold


GUIDE = """# Gold-30 labeling guide

## gold30_roles.csv  (P1, label from scratch)
Fill `my_role` for every sentence with one of: BACKGROUND, OBJECTIVE, METHOD, RESULT, OTHER
(CSAbstruct, Cohan et al. 2019). Read each abstract as a whole: the role depends on where the sentence sits.
There is deliberately no model column.

## gold30_entities.csv  (P2, correct the suggestions)
Each row is a span the current tagger proposed, prefilled in `final_text` / `final_type`.
- Wrong boundary: edit `final_text` to the right span (it must occur in `sentence`).
- Not an entity: empty `final_text` (the row is dropped).
- Wrong type: edit `final_type`: Task, Method, Metric, Material, OtherScientificTerm, Generic.
- Missed entity: add a row at the bottom with `abstract_id`, `sent_idx`, `sentence`, `final_text`, `final_type`.
- Same text twice in one sentence: fill `occurrence` with 1, 2, ... (1-based).
- Keep `pred_*` columns untouched.

SciERC convention (Luan et al. 2018, Appendix A): take the longest span; no determiners (the, a) or
pronouns (this, its, such) at the edges; `Generic` terms (model, approach, it) only when they take part in a
relation, otherwise leave them out. Task = problems/applications; Method = methods/models/systems/tools;
Metric = measures of quality (F1, BLEU, accuracy); Material = data/datasets/corpora;
OtherScientificTerm = any other scientific term.
"""


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_pool() -> list[dict]:
    from glob import glob

    pool, seen = [], set()
    for path in sorted(glob(CACHE_GLOB)):
        cache = json.loads(Path(path).read_text(encoding="utf-8"))
        qid = Path(path).stem
        for paper in cache["papers"]:
            if paper.get("abstract") and (qid, paper["id"]) not in seen:
                seen.add((qid, paper["id"]))
                pool.append({"question_id": qid, "paper_id": paper["id"], "title": paper.get("title", ""), "abstract": paper["abstract"]})
    return pool


def refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"{path} already exists; refusing to overwrite hand-labeled data.")


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["sample", "export", "import"])
    parser.add_argument("--out", default=str(GOLD_DIR), help="output folder (default: %(default)s)")
    parser.add_argument("--n", type=int, default=N_ABSTRACTS)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    docs_path = out / "gold30_abstracts.json"

    if args.command == "sample":
        refuse_overwrite(docs_path)
        docs = sample_abstracts(load_pool(), args.n)
        docs_path.write_text(json.dumps(docs, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"sampled {len(docs)} abstracts ({sum(len(d['sentences']) for d in docs)} sentences) -> {docs_path}")

    elif args.command == "export":
        docs = json.loads(docs_path.read_text(encoding="utf-8"))
        roles_path, ents_path = out / "gold30_roles.csv", out / "gold30_entities.csv"
        refuse_overwrite(roles_path)
        refuse_overwrite(ents_path)
        from app.services.scierc_service import SciERCService

        service = SciERCService.get_instance()
        entities = entity_rows(docs, lambda abstract, sentences: service.extract_entities_in_sentences(abstract, _as_sentences(sentences)))
        write_csv(roles_path, ROLE_FIELDS, role_rows(docs))
        write_csv(ents_path, ENTITY_FIELDS, entities)
        (out / "gold30_guide.md").write_text(GUIDE, encoding="utf-8")
        print(f"wrote {roles_path.name} ({sum(len(d['sentences']) for d in docs)} rows), {ents_path.name} ({len(entities)} rows), gold30_guide.md")

    else:
        docs = json.loads(docs_path.read_text(encoding="utf-8"))
        gold = import_gold(docs, read_csv(out / "gold30_roles.csv"), read_csv(out / "gold30_entities.csv"))
        (out / "gold30.json").write_text(json.dumps(gold, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"wrote gold30.json: {len(gold)} abstracts, {sum(len(g['sentences']) for g in gold)} sentences, {sum(len(g['entities']) for g in gold)} entities")


class _Sentence:
    def __init__(self, start: int, end: int) -> None:
        self.start_char, self.end_char = start, end


def _as_sentences(sentences: list[dict]) -> list[_Sentence]:
    return [_Sentence(s["start"], s["end"]) for s in sentences]


if __name__ == "__main__":
    main()
