"""
Discovery run model.

Stores the lifecycle and client-safe status for one paper discovery execution.
"""
from __future__ import annotations

import uuid

from sqlalchemy import Column, DateTime, Integer, JSON, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB, UUID

from app.db.base import Base


class DiscoveryRunModel(Base):
    """One execution of the Layer 1 discovery workflow."""

    __tablename__ = "discovery_runs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    public_id = Column(String(32), unique=True, nullable=False, index=True)
    research_question = Column(Text, nullable=False)
    requested_max_papers = Column(Integer, nullable=False, default=20)
    status = Column(String(32), nullable=False)
    total_papers = Column(Integer, nullable=False, default=0)
    warning_data = Column(JSONB, nullable=False, default=list)
    error_code = Column(String(64), nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    completed_at = Column(DateTime(timezone=True), nullable=True)
