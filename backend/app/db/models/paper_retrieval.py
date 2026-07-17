"""
Paper retrieval provenance model.

This table records which generated query retrieved which canonical paper and
at what source rank.
"""
from __future__ import annotations

import uuid

from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import UUID

from app.db.base import Base


class PaperRetrievalModel(Base):
    """Query-level provenance for an accepted paper candidate."""

    __tablename__ = "paper_retrievals"
    __table_args__ = (
        UniqueConstraint(
            "discovery_query_id",
            "paper_doi",
            "source_record_reference",
            name="uq_paper_retrievals_query_paper_source_record",
        ),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    discovery_run_id = Column(UUID(as_uuid=True), ForeignKey("discovery_runs.id"), nullable=False, index=True)
    discovery_query_id = Column(UUID(as_uuid=True), ForeignKey("discovery_queries.id"), nullable=False, index=True)
    paper_doi = Column(Text, ForeignKey("papers.doi"), nullable=False, index=True)
    source = Column(String(32), nullable=False)
    retrieval_mode = Column(String(32), nullable=False)
    source_rank = Column(Integer, nullable=False)
    source_record_reference = Column(Text, nullable=False)
    query_text_snapshot = Column(Text, nullable=False)
    retrieved_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
