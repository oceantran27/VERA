"""P2 span-quality audit (research tooling, not on the request path).

  sample   draw a seeded random sample of Task/Method/Metric mentions from run_cache into
           span_audit.csv. Fill the `valid` column by hand (1 = a complete term, 0 = broken
           span) and a short `reason` (e.g. connective, unbalanced-paren, mid-word, generic,
           adjective, fragment). Labeling the sample by hand keeps the measurement independent
           of the cleaning rules (otherwise the cleaned output would score 0 broken by design).
  sample-model  same sample/label protocol but the mentions come from re-extracting the cached
           abstracts with another checkpoint (--model), written to span_audit_<tag>.csv. Used to
           compare checkpoints on identical papers before switching SCIERC_TAGGER_MODEL.
  variants compare P2 input granularity on the SAME target sentences: whole abstract, single
           sentence, sentence +-1, sentence +-3 (context sentences are only context: a span is kept
           only if it lies inside the target sentence). Writes span_variants.csv with one row per
           distinct span and a column per variant, so each span is labeled `valid` once.
  report   re-extract every audited mention with the CURRENT SciERCService and classify the
           outcome per row: unchanged / changed / dropped. Prints broken-rate before/after and
           collateral damage (valid spans that were altered or dropped).

Usage (from backend/):
    python scripts/phase2_audit_spans.py sample [--n 120]
    python scripts/phase2_audit_spans.py sample-model --model huyakaz/scibert-ner-scierc --tag huyakaz
    python scripts/phase2_audit_spans.py report [--file span_audit_huyakaz.csv]   # set SCIERC_TAGGER_MODEL to the checkpoint that produced the file
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase2_common import CACHE_DIR, PHASE2_DIR, SEED, load_json  # noqa: E402

P3_ENTITY_TYPES = ("Task", "Method", "Metric")
AUDIT_PATH = PHASE2_DIR / "span_audit.csv"
FIELDS = ["row_id", "run_id", "paper_id", "entity_type", "start", "end", "text", "sentence", "valid", "reason"]


def collect_mentions() -> list[dict]:
    rows: list[dict] = []
    for cache_path in sorted(CACHE_DIR.glob("Q*.json")):
        run_id = cache_path.stem
        cache = load_json(cache_path)
        for claim in cache["claims"]:
            for m in claim["entities"]:
                if m["entity_type"] not in P3_ENTITY_TYPES:
                    continue
                rows.append(
                    {
                        "run_id": run_id,
                        "paper_id": claim["paper_id"],
                        "entity_type": m["entity_type"],
                        "start": m["span"][0],
                        "end": m["span"][1],
                        "text": m["text"],
                        "sentence": claim["text"],
                    }
                )
    # one row per distinct occurrence (a paper can be retrieved by several questions)
    seen: set[tuple] = set()
    unique = []
    for r in rows:
        key = (r["paper_id"], r["start"], r["end"], r["entity_type"])
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique


def cmd_sample(n: int) -> None:
    if AUDIT_PATH.exists():
        raise SystemExit(f"{AUDIT_PATH} already exists; refusing to overwrite hand-labeled data.")
    mentions = collect_mentions()
    rng = random.Random(SEED)
    picked = rng.sample(mentions, min(n, len(mentions)))
    with AUDIT_PATH.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for i, r in enumerate(picked, 1):
            writer.writerow({"row_id": f"S{i:03d}", **r, "valid": "", "reason": ""})
    print(f"Wrote {len(picked)} of {len(mentions)} unique mentions to {AUDIT_PATH}")


def cmd_sample_model(model: str, tag: str, n: int) -> None:
    from app.services.scierc_service import SciERCService  # heavy import, only needed here

    out_path = PHASE2_DIR / f"span_audit_{tag}.csv"
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists; refusing to overwrite hand-labeled data.")
    service = SciERCService(model_name_or_path=model)
    seen: set[tuple] = set()
    mentions: list[dict] = []
    for cache_path in sorted(CACHE_DIR.glob("Q*.json")):
        for paper in load_json(cache_path)["papers"]:
            abstract = paper["abstract"] or ""
            for span in service.extract_entities(abstract):
                if span.label not in P3_ENTITY_TYPES:
                    continue
                key = (paper["id"], span.start, span.end, span.label)
                if key in seen:
                    continue
                seen.add(key)
                lo, hi = max(0, span.start - 45), span.end + 45
                mentions.append(
                    {
                        "run_id": cache_path.stem,
                        "paper_id": paper["id"],
                        "entity_type": span.label,
                        "start": span.start,
                        "end": span.end,
                        "text": span.text,
                        "sentence": abstract[lo : span.start] + "[[" + span.text + "]]" + abstract[span.end : hi],
                    }
                )
    rng = random.Random(SEED)
    picked = rng.sample(mentions, min(n, len(mentions)))
    with out_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for i, r in enumerate(picked, 1):
            writer.writerow({"row_id": f"S{i:03d}", **r, "valid": "", "reason": ""})
    print(f"[{model}] {len(mentions)} unique mentions; wrote {len(picked)} to {out_path}")


VARIANTS = {"whole": None, "sent": 0, "win1": 1, "win3": 3}


def variant_spans(service, abstract: str, sentences, idx: int, variant: str, whole_cache: list) -> set[tuple[int, int]]:
    target = sentences[idx]
    k = VARIANTS[variant]
    if k is None:
        found = whole_cache
        offset = 0
    else:
        lo = sentences[max(0, idx - k)].start_char
        hi = sentences[min(len(sentences) - 1, idx + k)].end_char
        found = service.extract_entities(abstract[lo:hi])
        offset = lo
    return {
        (e.start + offset, e.end + offset)
        for e in found
        if e.label in P3_ENTITY_TYPES and e.start + offset >= target.start_char and e.end + offset <= target.end_char
    }


def cmd_variants(n: int) -> None:
    from app.services.scierc_service import SciERCService  # heavy import, only needed here
    from app.utils.sentence_splitter import split_abstract_into_sentences

    out_path = PHASE2_DIR / "span_variants.csv"
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists; refusing to overwrite hand-labeled data.")
    service = SciERCService.get_instance()
    papers = {}
    for cache_path in sorted(CACHE_DIR.glob("Q*.json")):
        for paper in load_json(cache_path)["papers"]:
            if paper["abstract"]:
                papers[paper["id"]] = paper["abstract"]
    rng = random.Random(SEED)
    ids = sorted(papers)
    rng.shuffle(ids)
    rows, targets = [], []
    for pid in ids:
        abstract = papers[pid]
        sentences = split_abstract_into_sentences(abstract)
        if len(sentences) < 4:
            continue
        idx = rng.randrange(1, len(sentences) - 1)  # interior sentence so every variant has real context
        whole_cache = [e for e in service.extract_entities(abstract)]
        by_variant = {v: variant_spans(service, abstract, sentences, idx, v, whole_cache) for v in VARIANTS}
        union = sorted(set().union(*by_variant.values()))
        if not union:
            continue
        targets.append(pid)
        for start, end in union:
            rows.append(
                {
                    "row_id": f"V{len(rows) + 1:03d}",
                    "paper_id": pid,
                    "sentence_idx": idx,
                    "start": start,
                    "end": end,
                    "text": abstract[start:end],
                    "sentence": abstract[sentences[idx].start_char : start] + "[[" + abstract[start:end] + "]]" + abstract[end : sentences[idx].end_char],
                    **{f"in_{v}": int((start, end) in by_variant[v]) for v in VARIANTS},
                    "valid": "",
                    "reason": "",
                }
            )
        if len(targets) >= n:
            break
    fields = ["row_id", "paper_id", "sentence_idx", "start", "end", "text", "sentence"] + [f"in_{v}" for v in VARIANTS] + ["valid", "reason"]
    with out_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(targets)} target sentences, {len(rows)} distinct spans -> {out_path}")


def cmd_report(audit_file: str) -> None:
    from app.services.scierc_service import SciERCService  # heavy import, only needed here

    rows = list(csv.DictReader((PHASE2_DIR / audit_file).open(encoding="utf-8-sig")))
    if any(r["valid"] not in ("0", "1") for r in rows):
        raise SystemExit("span_audit.csv still has unlabeled rows (valid must be 0 or 1).")

    papers: dict[str, str] = {}
    for cache_path in CACHE_DIR.glob("Q*.json"):
        for p in load_json(cache_path)["papers"]:
            papers[p["id"]] = p["abstract"]

    service = SciERCService.get_instance()
    by_paper: dict[str, list] = {}
    outcomes = Counter()
    detail = []
    for r in rows:
        pid = r["paper_id"]
        if pid not in by_paper:
            by_paper[pid] = service.extract_entities(papers[pid])
        s, e = int(r["start"]), int(r["end"])
        after = [x for x in by_paper[pid] if x.start < e and s < x.end]
        if not after:
            status = "dropped"
        elif len(after) == 1 and (after[0].start, after[0].end) == (s, e):
            status = "unchanged"
        else:
            status = "changed"
        outcomes[(r["valid"], status)] += 1
        detail.append((r["row_id"], r["valid"], status, r["text"], [x.text for x in after]))

    total = len(rows)
    broken = sum(1 for r in rows if r["valid"] == "0")
    print(f"audited={total}  broken before={broken} ({broken / total:.1%})")
    for valid in ("0", "1"):
        for status in ("unchanged", "changed", "dropped"):
            print(f"  valid={valid} {status:9} {outcomes[(valid, status)]}")
    still_broken = outcomes[("0", "unchanged")]
    print(f"broken still present (unchanged): {still_broken} ({still_broken / total:.1%} of audit)")
    harmed = outcomes[("1", "changed")] + outcomes[("1", "dropped")]
    n_valid = total - broken
    print(f"collateral damage: {harmed}/{n_valid} valid spans changed or dropped")
    print("\nrow  valid status    before -> after")
    for row_id, valid, status, before, after in detail:
        if status != "unchanged":
            print(f"{row_id} {valid}     {status:9} {before!r} -> {after}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_sample = sub.add_parser("sample")
    p_sample.add_argument("--n", type=int, default=120)
    p_model = sub.add_parser("sample-model")
    p_model.add_argument("--model", required=True)
    p_model.add_argument("--tag", required=True)
    p_model.add_argument("--n", type=int, default=120)
    p_var = sub.add_parser("variants")
    p_var.add_argument("--n", type=int, default=40)
    p_report = sub.add_parser("report")
    p_report.add_argument("--file", default="span_audit.csv", help="audit csv inside phase2/ (default: baseline sample)")
    args = parser.parse_args()
    if args.cmd == "sample":
        cmd_sample(args.n)
    elif args.cmd == "variants":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        cmd_variants(args.n)
    elif args.cmd == "sample-model":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        cmd_sample_model(args.model, args.tag, args.n)
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        cmd_report(args.file)
