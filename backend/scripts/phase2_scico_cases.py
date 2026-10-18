"""Phase 2: run the SciCo pair model on real candidate pairs with the SciCo-faithful input, save for reading.

Not an evaluation: no gold labels, no thresholds. For N real blocking-candidate pairs (similarity >= 0.85
in the benchmark runs) it builds the input the way SciCo was trained on (see `build_context_window`):
sentences x-1, x, x+1 of the paper's abstract, one <m> ... </m> at the exact span, raw text, native
Longformer attention window, both input orders. It writes the raw probabilities next to the exact input.

Pairing rule (decided with the author): where a concept appears in several papers, pick an occurrence of
each mention from two different papers if there is one, else the first occurrences. Same-paper pairs,
Metric pairs and pairs with broken spans are NOT filtered.

Usage (from backend/):
  python scripts/phase2_scico_cases.py                  # 50 cases -> phase2/scico_cases_50.{json,md}
  python scripts/phase2_scico_cases.py --n 20 --seed 3
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy  # noqa: E402,F401  # must precede the dspy import chain

from app.services.scico_service import SciCoPairScorer, build_context_window, combine_orders  # noqa: E402
from phase2_common import (  # noqa: E402
    CACHE_DIR,
    P3_THRESHOLD,
    PHASE2_DIR,
    SEED,
    all_run_ids,
    load_json,
    load_pool,
    mention_key,
    save_json,
)

DEFAULT_MODEL = "allenai/longformer-scico@30022f11e6d9c4231b64d1495f1ff11b973a4c10"
MAX_PER_RUN = 2
LABELS_VI = ("không liên quan", "cùng khái niệm", "m1 là cha của m2", "m1 là con của m2")
COMBINED_VI = ("không liên quan", "cùng khái niệm", "A là cha của B", "B là cha của A")


def occurrences_by_key(run_id: str) -> tuple[dict, dict]:
    """Every (claim, entity) occurrence of the run keyed like the pipeline: (entity_type, normalized text)."""
    cache = load_json(CACHE_DIR / f"{run_id}.json")
    abstracts = {p["id"]: p["abstract"] for p in cache["papers"]}
    found: dict = defaultdict(list)
    for claim in cache["claims"]:
        for entity in claim["entities"]:
            found[mention_key(entity["entity_type"], entity["text"])].append(
                {"paper_id": claim["paper_id"], "span": tuple(entity["span"]), "text": entity["text"]}
            )
    return found, abstracts


def choose_occurrences(occ_a: list[dict], occ_b: list[dict]) -> tuple[dict, dict, str]:
    for a in occ_a:
        for b in occ_b:
            if a["paper_id"] != b["paper_id"]:
                return a, b, "different_papers"
    return occ_a[0], occ_b[0], "same_paper_only"


def candidate_cases(run_id: str) -> list[dict]:
    found, abstracts = occurrences_by_key(run_id)
    cases = []
    for pair in load_pool(run_id)["pairs"]:
        if pair["similarity"] < P3_THRESHOLD:
            continue
        a, b = pair["mention_a"], pair["mention_b"]
        occ_a = found.get(mention_key(a["entity_type"], a["text"]))
        occ_b = found.get(mention_key(b["entity_type"], b["text"]))
        if not occ_a or not occ_b:
            continue
        pick_a, pick_b, rule = choose_occurrences(occ_a, occ_b)
        passage_a = build_context_window(abstracts[pick_a["paper_id"]], pick_a["span"])
        passage_b = build_context_window(abstracts[pick_b["paper_id"]], pick_b["span"])
        if passage_a is None or passage_b is None:
            continue
        cases.append(
            {
                "pair_id": pair["pair_id"],
                "run_id": run_id,
                "entity_type": a["entity_type"],
                "blocking_similarity": pair["similarity"],
                "mention_a": pick_a["text"],
                "mention_b": pick_b["text"],
                "paper_a": pick_a["paper_id"],
                "paper_b": pick_b["paper_id"],
                "occurrence_rule": rule,
                "same_paper": pick_a["paper_id"] == pick_b["paper_id"],
                "passage_a": passage_a,
                "passage_b": passage_b,
            }
        )
    return cases


def sample_cases(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    pool = []
    for run_id in all_run_ids():
        cases = candidate_cases(run_id)
        rng.shuffle(cases)
        pool.append(cases[:MAX_PER_RUN])
    flat = [case for cases in pool for case in cases]
    rng.shuffle(flat)
    return flat[:n]


def write_markdown(path: Path, cases: list[dict], model: str) -> None:
    lines = [
        "# SciCo trên 50 cặp thực tế (input theo đúng cách SciCo được huấn luyện)",
        "",
        f"Mô hình: `{model}`. Input: câu x-1, x, x+1 của abstract, một cặp `<m> … </m>` tại vị trí chính xác, "
        "văn bản thô, cửa sổ chú ý gốc 512, chấm cả hai chiều. **Không có nhãn vàng, không có ngưỡng.** "
        "Nhãn hiển thị là nhãn có xác suất cao nhất (argmax) của mô hình.",
        "",
        "Cột xác suất theo thứ tự: không liên quan / cùng khái niệm / m1 là cha của m2 / m1 là con của m2.",
        "",
    ]
    for i, c in enumerate(cases, start=1):
        s = c["scores"]
        lines += [
            f"## Cặp {i}: {c['pair_id']} ({c['entity_type']})",
            "",
            f"- **A**: `{c['mention_a']}`  |  **B**: `{c['mention_b']}`",
            f"- Độ giống khi lọc ứng viên: {c['blocking_similarity']:.3f}  |  chung một bài: {'có' if c['same_paper'] else 'không'}"
            f"  |  độ dài input (token): {c['input_tokens_ab']}",
            f"- Đoạn A: {c['passage_a']}",
            f"- Đoạn B: {c['passage_b']}",
            "",
            "| Chiều | không liên quan | cùng khái niệm | m1 cha | m1 con | nhãn argmax |",
            "|---|---|---|---|---|---|",
            f"| (A, B) | {s['prob_ab'][0]:.3f} | {s['prob_ab'][1]:.3f} | {s['prob_ab'][2]:.3f} | {s['prob_ab'][3]:.3f} | {c['argmax_ab']} |",
            f"| (B, A) | {s['prob_ba'][0]:.3f} | {s['prob_ba'][1]:.3f} | {s['prob_ba'][2]:.3f} | {s['prob_ba'][3]:.3f} | {c['argmax_ba']} |",
            f"| **Tổ hợp hai chiều** | {s['not_related']:.3f} | {s['same']:.3f} | A cha: {s['a_parent']:.3f} | B cha: {s['b_parent']:.3f} | **{c['argmax_combined']}** |",
            "",
        ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", default=str(PHASE2_DIR / "scico_cases_50"))
    args = parser.parse_args()

    cases = sample_cases(args.n, args.seed)
    print(f"{len(cases)} cases from {len({c['run_id'] for c in cases})} runs; same-paper: {sum(c['same_paper'] for c in cases)}; "
          f"types: { {t: sum(c['entity_type'] == t for c in cases) for t in ('Task', 'Method', 'Metric', 'Material', 'OtherScientificTerm', 'Generic')} }")

    scorer = SciCoPairScorer(model_name_or_path=args.model, adaptive_window=False)
    raw = scorer.score_pairs_raw([(c["passage_a"], c["passage_b"]) for c in cases])
    for case, (prob_ab, prob_ba) in zip(cases, raw):
        combined = combine_orders(prob_ab, prob_ba)
        combined_vec = [combined.not_related, combined.same, combined.a_parent, combined.b_parent]
        case["scores"] = {
            "prob_ab": [round(p, 4) for p in prob_ab],
            "prob_ba": [round(p, 4) for p in prob_ba],
            "not_related": round(combined.not_related, 4),
            "same": round(combined.same, 4),
            "a_parent": round(combined.a_parent, 4),
            "b_parent": round(combined.b_parent, 4),
        }
        case["argmax_ab"] = LABELS_VI[max(range(4), key=prob_ab.__getitem__)]
        case["argmax_ba"] = LABELS_VI[max(range(4), key=prob_ba.__getitem__)]
        case["argmax_combined"] = COMBINED_VI[max(range(4), key=combined_vec.__getitem__)]
        case["input_tokens_ab"] = len(scorer._tokenizer(f"{case['passage_a']} </s></s> {case['passage_b']}")["input_ids"])

    out = Path(args.out)
    save_json(out.with_suffix(".json"), {"model": args.model, "seed": args.seed, "adaptive_window": False, "cases": cases})
    write_markdown(out.with_suffix(".md"), cases, args.model)
    print("argmax (combined):", {label: sum(c["argmax_combined"] == label for c in cases) for label in COMBINED_VI})
    print(f"wrote {out.with_suffix('.json')} and {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
