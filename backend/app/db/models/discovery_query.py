"""
Discovery query model.

Stores the one or two queries generated for a discovery run and their
individual retrieval states.
"""
from __future__ import annotations

import uuid

from sqlalchemy import Column, DateTime, ForeignKey, Integer, SmallInteger, String, Text, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import UUID

from app.db.base import Base


class DiscoveryQueryModel(Base):
    """One generated query and its arXiv retrieval state."""

    __tablename__ = "discovery_queries"
    __table_args__ = (UniqueConstraint("discovery_run_id", "query_order", name="uq_discovery_queries_run_order"),)

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    discovery_run_id = Column(UUID(as_uuid=True), ForeignKey("discovery_runs.id"), nullable=False, index=True)
    query_order = Column(SmallInteger, nullable=False)
    query_text = Column(Text, nullable=False)
    retrieval_status = Column(String(32), nullable=False)
    requested_count = Column(Integer, nullable=False)
    raw_result_count = Column(Integer, nullable=False, default=0)
    retrieved_count = Column(Integer, nullable=False, default=0)
    error_code = Column(String(64), nullable=True)
    error_message = Column(Text, nullable=True)
    started_at = Column(DateTime(timezone=True), nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
