from __future__ import annotations

import pytest

from app.models import ClaimRelationEnum
from app.services.claimflow_adapter import ClaimFlowAdapter


@pytest.mark.parametrize(
    ("claimflow_label", "expected"),
    [
        ("supports", ClaimRelationEnum.SUPPORTS),
        ("refutes", ClaimRelationEnum.CONTRADICTS),
        ("extends", ClaimRelationEnum.EXTENDS),
        ("qualifies", ClaimRelationEnum.EXTENDS),
        ("background", ClaimRelationEnum.UNRELATED),
        ("SUPPORTS", ClaimRelationEnum.SUPPORTS),
        ("  extends  ", ClaimRelationEnum.EXTENDS),
    ],
)
def test_map_label(claimflow_label: str, expected: ClaimRelationEnum) -> None:
    assert ClaimFlowAdapter.map_label(claimflow_label) is expected


def test_map_label_rejects_unknown_label() -> None:
    with pytest.raises(ValueError):
        ClaimFlowAdapter.map_label("not_a_real_label")


def test_parse_record_builds_claim_pair_and_relation() -> None:
    record = {
        "claim_a": "X improves Y",
        "claim_b": "X does not improve Y",
        "paper_a_id": "p1",
        "paper_b_id": "p2",
        "concept": "Y",
        "label": "refutes",
    }

    pair, relation = ClaimFlowAdapter.parse_record(record)

    assert pair.claim_a == "X improves Y"
    assert pair.paper_b_id == "p2"
    assert relation is ClaimRelationEnum.CONTRADICTS
