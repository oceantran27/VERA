"""
SQLAlchemy database model for cached papers (Layer 1 Step 2).
"""
from sqlalchemy import Column, Integer, String, Text, Boolean
from app.db.base import Base


class PaperModel(Base):
    """
    SQLAlchemy model representing a cached scientific paper.
    """
    __tablename__ = "papers"

    id = Column(Integer, primary_key=True, index=True)
    doi = Column(String, unique=True, index=True, nullable=True)
    title = Column(String, nullable=False)
    abstract = Column(Text, nullable=True)
    venue = Column(String, nullable=True)
    year = Column(Integer, nullable=True)
    citation_count = Column(Integer, default=0)
    url = Column(String, nullable=True)
    fulltext_pdf_url = Column(String, nullable=True)
    is_retracted = Column(Boolean, default=False)
