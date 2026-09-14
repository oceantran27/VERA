"""RQ2 Sprint 2: Signed Graph Consistency Engine (rq2_spec.md §6.5).

Pure rule-based, no LLM calls. Flags violations only — never auto-removes or
relabels an edge (OI-2, rq1_spec.md §12): a flagged cycle may be a genuine
scientific disagreement across independent papers, not a classifier error.
"""

from __future__ import annotations

from app.models import ClaimRelationEnum, ConsistencyReport, GraphConsistencyViolation, GraphConsistencyViolationType, GraphEdge

_SIGN = {
    ClaimRelationEnum.CONTRADICTS: -1,
    ClaimRelationEnum.SUPPORTS: 1,
    ClaimRelationEnum.EXTENDS: 1,
}


def check_consistency(edges: list[GraphEdge]) -> ConsistencyReport:
    violations: list[GraphConsistencyViolation] = []
    violations.extend(_check_self_loop_and_multi_edge(edges))
    violations.extend(_check_directional_asymmetry(edges))
    violations.extend(_check_unbalanced_cycles(edges))
    violations.extend(_check_transitivity_conflicts(edges))
    return ConsistencyReport(is_consistent=len(violations) == 0, violations=violations)


def _check_self_loop_and_multi_edge(edges: list[GraphEdge]) -> list[GraphConsistencyViolation]:
    violations: list[GraphConsistencyViolation] = []
    for edge in edges:
        if edge.source_claim_id == edge.target_claim_id:
            violations.append(
                GraphConsistencyViolation(
                    violation_type=GraphConsistencyViolationType.SELF_LOOP_OR_MULTI_EDGE,
                    involved_claim_ids=[edge.source_claim_id],
                    description=f"Self-loop edge {edge.source_claim_id} -> {edge.source_claim_id} ({edge.relation.value}).",
                )
            )

    relations_by_directed_pair: dict[tuple[str, str], set[str]] = {}
    for edge in edges:
        if edge.source_claim_id == edge.target_claim_id:
            continue
        key = (edge.source_claim_id, edge.target_claim_id)
        relations_by_directed_pair.setdefault(key, set()).add(edge.relation.value)

    for (source, target), relations in relations_by_directed_pair.items():
        if len(relations) > 1:
            violations.append(
                GraphConsistencyViolation(
                    violation_type=GraphConsistencyViolationType.SELF_LOOP_OR_MULTI_EDGE,
                    involved_claim_ids=[source, target],
                    description=f"Parallel edges {source} -> {target} with conflicting labels: {sorted(relations)}.",
                )
            )
    return violations


def _is_valid_bidirectional_pair(relation_ab: ClaimRelationEnum, relation_ba: ClaimRelationEnum) -> bool:
    """Symmetric closure of the Inverse Relation Semantic Matrix (rq2_spec.md §6.4):
    valid only when both directions carry the identical relation, and that relation
    is not EXTENDS (EXTENDS is a strictly asymmetric relation per the spec).
    """

    return relation_ab == relation_ba and relation_ab != ClaimRelationEnum.EXTENDS


def _check_directional_asymmetry(edges: list[GraphEdge]) -> list[GraphConsistencyViolation]:
    edge_by_directed_pair: dict[tuple[str, str], GraphEdge] = {}
    for edge in edges:
        if edge.source_claim_id != edge.target_claim_id:
            edge_by_directed_pair[(edge.source_claim_id, edge.target_claim_id)] = edge

    violations: list[GraphConsistencyViolation] = []
    seen_pairs: set[frozenset[str]] = set()
    for (source, target), edge_ab in edge_by_directed_pair.items():
        pair_key = frozenset({source, target})
        if pair_key in seen_pairs:
            continue
        edge_ba = edge_by_directed_pair.get((target, source))
        if edge_ba is None:
            continue
        seen_pairs.add(pair_key)
        if not _is_valid_bidirectional_pair(edge_ab.relation, edge_ba.relation):
            violations.append(
                GraphConsistencyViolation(
                    violation_type=GraphConsistencyViolationType.INVERSE_RELATION_MISMATCH,
                    involved_claim_ids=[source, target],
                    description=(
                        f"{source} --{edge_ab.relation.value}--> {target} but {target} "
                        f"--{edge_ba.relation.value}--> {source} is not a valid inverse pairing "
                        "(rq2_spec.md §6.4)."
                    ),
                )
            )
    return violations


def _check_unbalanced_cycles(edges: list[GraphEdge]) -> list[GraphConsistencyViolation]:
    adjacency: dict[str, list[GraphEdge]] = {}
    for edge in edges:
        if edge.source_claim_id != edge.target_claim_id:
            adjacency.setdefault(edge.source_claim_id, []).append(edge)

    violations: list[GraphConsistencyViolation] = []
    seen_cycles: set[tuple[str, ...]] = set()

    def dfs(start: str, current: str, path: list[str], path_edges: list[GraphEdge]) -> None:
        for edge in adjacency.get(current, []):
            next_node = edge.target_claim_id
            if next_node == start and len(path) >= 2:
                cycle_edges = path_edges + [edge]
                sign_product = 1
                for cycle_edge in cycle_edges:
                    sign_product *= _SIGN.get(cycle_edge.relation, 1)
                if sign_product < 0:
                    normalized = _normalize_cycle(path)
                    if normalized not in seen_cycles:
                        seen_cycles.add(normalized)
                        violations.append(
                            GraphConsistencyViolation(
                                violation_type=GraphConsistencyViolationType.UNBALANCED_CYCLE,
                                involved_claim_ids=list(path),
                                description=(
                                    f"Unbalanced signed cycle {' -> '.join(path + [start])}: "
                                    "product of edge signs is negative."
                                ),
                            )
                        )
            elif next_node not in path:
                dfs(start, next_node, path + [next_node], path_edges + [edge])

    for node in adjacency:
        dfs(node, node, [node], [])

    return violations


def _normalize_cycle(path: list[str]) -> tuple[str, ...]:
    min_index = path.index(min(path))
    return tuple(path[min_index:] + path[:min_index])


def _reachable_via_positive_edges(node: str, positive_adjacency: dict[str, list[str]]) -> set[str]:
    visited: set[str] = set()
    stack = [node]
    while stack:
        current = stack.pop()
        for neighbor in positive_adjacency.get(current, []):
            if neighbor not in visited:
                visited.add(neighbor)
                stack.append(neighbor)
    return visited


def _check_transitivity_conflicts(edges: list[GraphEdge]) -> list[GraphConsistencyViolation]:
    positive_adjacency: dict[str, list[str]] = {}
    contradicts_edges: list[GraphEdge] = []
    for edge in edges:
        if edge.source_claim_id == edge.target_claim_id:
            continue
        if edge.relation in (ClaimRelationEnum.SUPPORTS, ClaimRelationEnum.EXTENDS):
            positive_adjacency.setdefault(edge.source_claim_id, []).append(edge.target_claim_id)
        elif edge.relation == ClaimRelationEnum.CONTRADICTS:
            contradicts_edges.append(edge)

    violations: list[GraphConsistencyViolation] = []
    for edge in contradicts_edges:
        for first_hop in positive_adjacency.get(edge.source_claim_id, []):
            reachable = _reachable_via_positive_edges(first_hop, positive_adjacency) | {first_hop}
            if edge.target_claim_id in reachable:
                violations.append(
                    GraphConsistencyViolation(
                        violation_type=GraphConsistencyViolationType.TRANSITIVITY_CONFLICT,
                        involved_claim_ids=[edge.source_claim_id, edge.target_claim_id],
                        description=(
                            f"{edge.source_claim_id} --CONTRADICTS--> {edge.target_claim_id} but an "
                            "all-positive (SUPPORTS/EXTENDS) multi-hop path also connects them "
                            "(rq2_spec.md §6.5 rule 2)."
                        ),
                    )
                )
                break
    return violations
