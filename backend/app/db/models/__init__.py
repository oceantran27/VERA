"""
SQLAlchemy model package for Layer 1 discovery.

Importing this package registers the canonical discovery tables on
`Base.metadata` for migrations and runtime introspection.
"""
from app.db.models.discovery_paper import DiscoveryPaperModel
from app.db.models.discovery_query import DiscoveryQueryModel
from app.db.models.discovery_run import DiscoveryRunModel
from app.db.models.paper import PaperModel
from app.db.models.paper_author import PaperAuthorModel
from app.db.models.paper_retrieval import PaperRetrievalModel

__all__ = [
    "DiscoveryPaperModel",
    "DiscoveryQueryModel",
    "DiscoveryRunModel",
    "PaperAuthorModel",
    "PaperModel",
    "PaperRetrievalModel",
]
