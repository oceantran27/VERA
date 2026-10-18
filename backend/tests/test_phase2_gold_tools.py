from __future__ import annotations

import random
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from phase2_common import backup_once, cap_same_paper, is_same_paper, maybe_swap  # noqa: E402
from phase2_export_csv import BLIND_MAX_PER_RUN, choose_blind  # noqa: E402
from phase2_import_csv import agreement, cohen_kappa, read_labels  # noqa: E402
from phase2_sample_gold import DEV_MAX_PER_RUN, floor_warnings, sample_dev  # noqa: E402

HEADER = "pair_id,my_label,my_parent,note\n"


def _csv(tmp_path: Path, rows: str) -> Path:
    path = tmp_path / "labels.csv"
    path.write_text(HEADER + rows, encoding="utf-8-sig")
    return path


def test_read_labels_accepts_valid_rows(tmp_path: Path) -> None:
    path = _csv(tmp_path, "p1,same_concept,,\np2,PARENT_CHILD,b,narrow variant\np3,NO_RELATION,,bad-span\n")

    labels = read_labels(path)

    assert labels["p1"] == {"label": "SAME_CONCEPT", "parent": None, "note": ""}
    assert labels["p2"]["parent"] == "B"
    assert labels["p3"]["note"] == "bad-span"


@pytest.mark.parametrize(
    "row",
    ["p1,,,\n", "p1,MAYBE,,\n", "p1,PARENT_CHILD,,\n", "p1,SAME_CONCEPT,A,\n", "p1,PARENT_CHILD,C,\n"],
)
def test_read_labels_rejects_invalid_rows(tmp_path: Path, row: str) -> None:
    with pytest.raises(ValueError):
        read_labels(_csv(tmp_path, row))


def test_cohen_kappa_is_one_for_identical_and_zero_for_chance_level() -> None:
    labels = ["SAME_CONCEPT", "PARENT_CHILD", "NO_RELATION", "NO_RELATION"]
    assert cohen_kappa(labels, labels) == pytest.approx(1.0)
    assert cohen_kappa(["SAME_CONCEPT", "SAME_CONCEPT"], ["NO_RELATION", "NO_RELATION"]) == pytest.approx(0.0)


def test_agreement_reports_direction_only_for_shared_parent_child() -> None:
    pairs = [
        {"gold_verdict": "PARENT_CHILD", "model_label": "PARENT_CHILD", "parent": "A", "model_parent": "A"},
        {"gold_verdict": "PARENT_CHILD", "model_label": "PARENT_CHILD", "parent": "A", "model_parent": "B"},
        {"gold_verdict": "SAME_CONCEPT", "model_label": "NO_RELATION", "parent": None, "model_parent": None},
    ]
    result = agreement(pairs)
    assert result["raw_agreement"] == pytest.approx(2 / 3)  # both PARENT_CHILD pairs agree on label
    assert result["direction_agreement"] == 0.5


def _pair(
    pair_id: str, label: str, entity_type: str = "Method", run_id: str | None = None, same_paper: bool = False
) -> dict:
    def mention(paper: str) -> dict:
        return {"text": pair_id, "entity_type": entity_type, "context_claim": "c", "paper_title": "t", "paper_ids": [paper]}

    paper_b = f"{pair_id}-a" if same_paper else f"{pair_id}-b"
    return {
        "pair_id": pair_id,
        "run_id": run_id or f"R-{pair_id}",
        "mention_a": mention(f"{pair_id}-a"),
        "mention_b": mention(paper_b),
        "model_label": label,
    }


def test_sample_dev_applies_positive_class_floors_and_metric_topup() -> None:
    candidates = (
        [_pair(f"s{i}", "SAME_CONCEPT") for i in range(40)]
        + [_pair(f"c{i}", "PARENT_CHILD") for i in range(40)]
        + [_pair(f"n{i}", "NO_RELATION") for i in range(120)]
        + [_pair(f"m{i}", "NO_RELATION", "Metric") for i in range(20)]
    )

    chosen = sample_dev(candidates, random.Random(0))

    labels = [p["model_label"] for p in chosen]
    assert len(chosen) == 100
    assert labels.count("SAME_CONCEPT") == 25 and labels.count("PARENT_CHILD") == 25
    assert sum(1 for p in chosen if p["mention_a"]["entity_type"] == "Metric") >= 10
    assert len({p["pair_id"] for p in chosen}) == 100


def test_is_same_paper_detects_shared_paper_ids() -> None:
    assert is_same_paper(_pair("x", "NO_RELATION", same_paper=True))
    assert not is_same_paper(_pair("y", "NO_RELATION"))


def test_cap_same_paper_keeps_all_cross_paper_and_limits_share() -> None:
    pairs = [_pair(f"c{i}", "NO_RELATION") for i in range(30)] + [
        _pair(f"s{i}", "NO_RELATION", same_paper=True) for i in range(60)
    ]

    capped = cap_same_paper(pairs, 0.25, random.Random(0))

    same = [p for p in capped if is_same_paper(p)]
    assert len(capped) - len(same) == 30  # every cross-paper pair kept
    assert len(same) / len(capped) <= 0.25
    again = cap_same_paper(pairs, 0.25, random.Random(0))
    assert [p["pair_id"] for p in capped] == [p["pair_id"] for p in again]


def test_cap_same_paper_leaves_small_same_paper_share_untouched() -> None:
    pairs = [_pair(f"c{i}", "NO_RELATION") for i in range(30)] + [_pair("s0", "NO_RELATION", same_paper=True)]

    assert len(cap_same_paper(pairs, 0.25, random.Random(0))) == 31


def test_sample_dev_caps_pairs_per_run_and_same_paper_share() -> None:
    candidates = (
        [_pair(f"s{i}", "SAME_CONCEPT", run_id=f"R{i % 10}", same_paper=i % 2 == 0) for i in range(60)]
        + [_pair(f"c{i}", "PARENT_CHILD", run_id=f"R{i % 10}", same_paper=i % 2 == 0) for i in range(60)]
        + [_pair(f"n{i}", "NO_RELATION", run_id=f"R{i % 10}", same_paper=i % 2 == 0) for i in range(200)]
    )

    chosen = sample_dev(candidates, random.Random(1))

    runs = Counter(p["run_id"] for p in chosen)
    assert max(runs.values()) <= DEV_MAX_PER_RUN
    assert sum(1 for p in chosen if is_same_paper(p)) <= 25
    assert len({p["pair_id"] for p in chosen}) == len(chosen)


def test_floor_warnings_reports_unmet_constraints() -> None:
    dev = [_pair(f"n{i}", "NO_RELATION") for i in range(5)]

    warnings = floor_warnings(dev)

    assert any("SAME_CONCEPT" in w for w in warnings)
    assert any("PARENT_CHILD" in w for w in warnings)
    assert any("Metric" in w for w in warnings)


def test_choose_blind_is_stratified_by_run_and_reproducible() -> None:
    pairs = [_pair(f"a{i}", "NO_RELATION", run_id="Q1") for i in range(80)] + [
        _pair(f"b{i}", "NO_RELATION", run_id=f"Q{2 + i % 20}") for i in range(40)
    ]

    blind = choose_blind(pairs, random.Random(3))

    per_run = Counter(p["run_id"] for p in pairs if p["pair_id"] in blind)
    assert len(blind) == round(len(pairs) * 0.2)
    assert max(per_run.values()) <= BLIND_MAX_PER_RUN
    assert blind == choose_blind(pairs, random.Random(3))


def test_choose_blind_limits_same_paper_share() -> None:
    pairs = [_pair(f"s{i}", "NO_RELATION", run_id=f"Q{i % 25}", same_paper=True) for i in range(60)] + [
        _pair(f"c{i}", "NO_RELATION", run_id=f"Q{i % 25}") for i in range(60)
    ]

    blind = choose_blind(pairs, random.Random(5))

    same = sum(1 for p in pairs if p["pair_id"] in blind and is_same_paper(p))
    assert same <= int(0.25 * len(blind))


def test_backup_once_copies_and_never_overwrites_a_backup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import phase2_common

    monkeypatch.setattr(phase2_common, "PHASE2_DIR", tmp_path)
    (tmp_path / "f.csv").write_text("v1", encoding="utf-8")
    backup_once(["f.csv", "missing.csv"])
    (tmp_path / "f.csv").write_text("v2", encoding="utf-8")
    backup_once(["f.csv"])

    assert (tmp_path / "_before_rebalance" / "f.csv").read_text(encoding="utf-8") == "v1"
    assert not (tmp_path / "_before_rebalance" / "missing.csv").exists()


def test_maybe_swap_is_deterministic_per_pair_id_and_swaps_both_mentions() -> None:
    pair = {"pair_id": "Q01-P001", "mention_a": {"text": "a"}, "mention_b": {"text": "b"}}

    first, second = maybe_swap(pair), maybe_swap(pair)

    assert first == second
    texts = (first["mention_a"]["text"], first["mention_b"]["text"])
    assert texts == (("b", "a") if first["swapped"] else ("a", "b"))
