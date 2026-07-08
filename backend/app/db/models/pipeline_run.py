"""
SQLAlchemy database model for tracking pipeline runs (end-to-end runs).
"""
from sqlalchemy import Column, Integer, String, Text, DateTime
from datetime import datetime
from app.db.base import Base


class PipelineRunModel(Base):
    """
    SQLAlchemy model tracking state and output of an end-to-end pipeline execution.
    """
    __tablename__ = "pipeline_runs"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(String, unique=True, index=True, nullable=False)
    claim = Column(Text, nullable=False)
    status = Column(String, default="PENDING")
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    result_summary = Column(Text, nullable=True)
