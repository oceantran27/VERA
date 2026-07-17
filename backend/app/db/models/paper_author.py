"""
Paper author model.

Stores ordered author names for a canonical paper. Author identity is not
resolved in v1; only the display name and order are retained.
"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import Column, DateTime, ForeignKey, SmallInteger, Text, func

from app.db.base import Base


class PaperAuthorModel(Base):
    """Ordered author name for a single canonical paper."""

    __tablename__ = "paper_authors"

    paper_doi = Column(Text, ForeignKey("papers.doi"), primary_key=True)
    author_order = Column(SmallInteger, primary_key=True)
    author_name = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
