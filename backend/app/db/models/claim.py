"""
SQLAlchemy database model for claims and verification labels (Layer 3).
"""
from sqlalchemy import Column, Integer, String, Text, Float
from app.db.base import Base


class ClaimModel(Base):
    """
    SQLAlchemy model representing a segmented scientific claim and its verification label.
    """
    __tablename__ = "claims"

    id = Column(Integer, primary_key=True, index=True)
    claim_id = Column(String, unique=True, index=True, nullable=False)
    text = Column(Text, nullable=False)
    context = Column(Text, nullable=True)
    source_paper_doi = Column(String, nullable=True)
    verification_label = Column(String, default="NOT_VERIFIED")
    veracity_score = Column(Float, default=0.0)
    explanation = Column(Text, nullable=True)
