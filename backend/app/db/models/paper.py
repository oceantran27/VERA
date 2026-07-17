"""
Canonical paper model for Layer 1.

DOI is the primary key and the canonical deduplication key for discovery.
This table stores normalized metadata only; retrieval provenance and per-run
ranking live in separate tables.
"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import Column, Date, DateTime, String, Text, func
from sqlalchemy.dialects.postgresql import ARRAY

from app.db.base import Base


class PaperModel(Base):
    """Canonical paper metadata stored once per normalized DOI."""

    __tablename__ = "papers"

    doi = Column(Text, primary_key=True)
    title = Column(Text, nullable=False)
    title_normalized = Column(Text, nullable=False)
    abstract = Column(Text, nullable=True)
    published_date = Column(Date, nullable=True)
    source_updated_date = Column(Date, nullable=True)
    primary_category = Column(String(64), nullable=True)
    categories = Column(ARRAY(Text), nullable=False, default=list)
    pdf_url = Column(Text, nullable=True)
    entry_url = Column(Text, nullable=True)
    journal_reference = Column(Text, nullable=True)
    comment = Column(Text, nullable=True)
    full_text_status = Column(String(32), nullable=False)
    source = Column(String(32), nullable=False, default="arxiv")
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )
