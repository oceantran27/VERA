"""
Main entry point for the VERA FastAPI application.
Initializes the FastAPI app, configures CORS, exception handlers,
middlewares, and mounts the API v1_router.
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
    """Health check endpoint."""
    return {"status": "healthy", "version": "0.1.0"}
