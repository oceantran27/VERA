"""
Discovery paper ranking model.

Stores the per-run ranked paper snapshot, including score metadata and rank
position. The same DOI may appear in multiple runs, but only once per run.
"""
from __future__ import annotations

from sqlalchemy import Column, DateTime, ForeignKey, Integer, Numeric, String, Text, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import UUID

from app.db.base import Base


class DiscoveryPaperModel(Base):
    """Per-run ranked paper row."""

    __tablename__ = "discovery_papers"
    __table_args__ = (
        UniqueConstraint("discovery_run_id", "rank_position", name="uq_discovery_papers_run_rank"),
    )

    discovery_run_id = Column(UUID(as_uuid=True), ForeignKey("discovery_runs.id"), primary_key=True)
    paper_doi = Column(Text, ForeignKey("papers.doi"), primary_key=True)
    rank_position = Column(Integer, nullable=False)
    relevance_score = Column(Numeric(6, 5), nullable=False)
    semantic_similarity = Column(Numeric(6, 5), nullable=False)
    query_support_score = Column(Numeric(6, 5), nullable=False)
    score_method = Column(String(128), nullable=False)
    score_model = Column(String(128), nullable=False)
    score_input_basis = Column(String(32), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
