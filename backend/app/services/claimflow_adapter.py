from app.models import ClaimPair, ClaimRelationEnum

_LABEL_MAP: dict[str, ClaimRelationEnum] = {
    "supports": ClaimRelationEnum.SUPPORTS,
    "refutes": ClaimRelationEnum.CONTRADICTS,
    "extends": ClaimRelationEnum.EXTENDS,
    "qualifies": ClaimRelationEnum.EXTENDS,
    "background": ClaimRelationEnum.UNRELATED,
}


class ClaimFlowAdapter:
    """Maps ClaimFlow's 5-label taxonomy onto VERA's 4-label ClaimRelationEnum."""

    @staticmethod
    def map_label(claimflow_label: str) -> ClaimRelationEnum:
        try:
            return _LABEL_MAP[claimflow_label.strip().lower()]
        except KeyError:
            raise ValueError(f"Unknown ClaimFlow label: {claimflow_label!r}")

    @classmethod
    def parse_record(cls, record: dict) -> tuple[ClaimPair, ClaimRelationEnum]:
        pair = ClaimPair(
            claim_a=record["claim_a"],
            claim_b=record["claim_b"],
            paper_a_id=record["paper_a_id"],
            paper_b_id=record["paper_b_id"],
            concept=record["concept"],
        )
        return pair, cls.map_label(record["label"])
