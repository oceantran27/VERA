"""
Database initialization.

The production target remains PostgreSQL, but the scaffold must be importable in
environments where the Postgres driver is not yet installed. In that case, we
fall back to an in-memory SQLite engine so model registration and route import
tests can run without introducing business logic yet.
"""
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from app.config import settings


def _create_engine():
    try:
        return create_engine(settings.DATABASE_URL, echo=False)
    except ModuleNotFoundError:
        # Scaffold fallback only. This keeps the app importable before the
        # Postgres driver and actual persistence layer are installed.
        return create_engine("sqlite:///:memory:", echo=False)


engine = _create_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Import model package so SQLAlchemy metadata is populated when the app starts.
from app.db import models as _models  # noqa: F401,E402
