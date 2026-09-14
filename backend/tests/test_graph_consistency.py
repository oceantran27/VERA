from __future__ import annotations

from app.models import ClaimRelationEnum, GraphConsistencyViolationType, GraphEdge
from app.services.graph_consistency import check_consistency


def _edge(source: str, target: str, relation: ClaimRelationEnum) -> GraphEdge:
    return GraphEdge(source_claim_id=source, target_claim_id=target, relation=relation, confidence=0.9)


def test_single_edge_is_consistent() -> None:
    report = check_consistency([_edge("c1", "c2", ClaimRelationEnum.SUPPORTS)])
    assert report.is_consistent
    assert report.violations == []


def test_self_loop_is_flagged() -> None:
    report = check_consistency([_edge("c1", "c1", ClaimRelationEnum.SUPPORTS)])
    assert not report.is_consistent
    assert report.violations[0].violation_type == GraphConsistencyViolationType.SELF_LOOP_OR_MULTI_EDGE


def test_parallel_conflicting_edges_are_flagged() -> None:
    edges = [
        _edge("c1", "c2", ClaimRelationEnum.SUPPORTS),
        _edge("c1", "c2", ClaimRelationEnum.CONTRADICTS),
    ]
    report = check_consistency(edges)
    assert any(v.violation_type == GraphConsistencyViolationType.SELF_LOOP_OR_MULTI_EDGE for v in report.violations)


def test_bidirectional_extends_is_flagged() -> None:
    edges = [
        _edge("c1", "c2", ClaimRelationEnum.EXTENDS),
        _edge("c2", "c1", ClaimRelationEnum.EXTENDS),
    ]
    report = check_consistency(edges)
    assert any(v.violation_type == GraphConsistencyViolationType.INVERSE_RELATION_MISMATCH for v in report.violations)


def test_bidirectional_mutual_support_is_valid() -> None:
    edges = [
        _edge("c1", "c2", ClaimRelationEnum.SUPPORTS),
        _edge("c2", "c1", ClaimRelationEnum.SUPPORTS),
    ]
    report = check_consistency(edges)
    assert not any(
        v.violation_type == GraphConsistencyViolationType.INVERSE_RELATION_MISMATCH for v in report.violations
    )


def test_all_contradicts_triangle_is_unbalanced() -> None:
    edges = [
        _edge("c1", "c2", ClaimRelationEnum.CONTRADICTS),
        _edge("c2", "c3", ClaimRelationEnum.CONTRADICTS),
        _edge("c3", "c1", ClaimRelationEnum.CONTRADICTS),
    ]
    report = check_consistency(edges)
    assert any(v.violation_type == GraphConsistencyViolationType.UNBALANCED_CYCLE for v in report.violations)


def test_all_supports_triangle_is_balanced() -> None:
    edges = [
        _edge("c1", "c2", ClaimRelationEnum.SUPPORTS),
        _edge("c2", "c3", ClaimRelationEnum.SUPPORTS),
        _edge("c3", "c1", ClaimRelationEnum.SUPPORTS),
    ]
    report = check_consistency(edges)
    assert not any(v.violation_type == GraphConsistencyViolationType.UNBALANCED_CYCLE for v in report.violations)


def test_transitivity_conflict_is_flagged() -> None:
    edges = [
        _edge("c1", "c2", ClaimRelationEnum.SUPPORTS),
        _edge("c2", "c3", ClaimRelationEnum.SUPPORTS),
        _edge("c1", "c3", ClaimRelationEnum.CONTRADICTS),
    ]
    report = check_consistency(edges)
    assert any(v.violation_type == GraphConsistencyViolationType.TRANSITIVITY_CONFLICT for v in report.violations)
