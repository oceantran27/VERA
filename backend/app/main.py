"""
Main entry point for the VERA FastAPI application.

The app still mounts all modules, but Layer 1 discovery now exposes the new
spec-shaped discovery-run contract.
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1_router import v1_router
from app.config import settings
from app.core.exceptions import setup_exception_handlers
from app.core.logging import configure_logging

# Configure logging
configure_logging()

app = FastAPI(
    title="VERA Backend",
    description="Evidence-Based Scientific Claim Verification System API",
    version="0.1.0",
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount Routers
app.include_router(v1_router, prefix="/api/v1")

# Setup Global Exception Handlers
setup_exception_handlers(app)


@app.get("/health")
def health_check():
    """Liveness endpoint for the service process."""
    return {"status": "ok"}


@app.get("/ready")
def readiness_check():
    """Readiness endpoint for the service process."""
    return {"status": "ready"}
