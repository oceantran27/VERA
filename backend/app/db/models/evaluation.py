"""
SQLAlchemy database model for manual evaluation annotation (mục 7.3).
"""
from sqlalchemy import Column, Integer, String, Text
from app.db.base import Base


class EvaluationModel(Base):
    """
    SQLAlchemy model representing human-annotated scientific claims used as evaluation baseline.
    """
    __tablename__ = "evaluations"

    id = Column(Integer, primary_key=True, index=True)
    claim_text = Column(Text, nullable=False)
    ground_truth_label = Column(String, nullable=False)
    annotator_notes = Column(Text, nullable=True)
    reference_dataset = Column(String, nullable=True)  # e.g., "SciFact"
