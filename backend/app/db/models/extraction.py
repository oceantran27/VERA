"""
SQLAlchemy database model for PaperExtraction (Layer 2 Step 1).
"""
from sqlalchemy import Column, Integer, String, ForeignKey
from sqlalchemy.dialects.postgresql import JSONB
from app.db.base import Base


class PaperExtractionModel(Base):
    """
    SQLAlchemy model representing the structured extraction output of a paper.
    """
    __tablename__ = "paper_extractions"

    id = Column(Integer, primary_key=True, index=True)
    paper_doi = Column(String, unique=True, index=True, nullable=False)
    # Store dynamic structured outputs (methodology, participants, outcomes, etc.)
    structured_data = Column(JSONB, nullable=False)
