"""
Global exception definitions and FastAPI exception handlers.
"""
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


class VeraException(Exception):
    """Base exception class for all VERA-specific errors."""

    def __init__(self, message: str, status_code: int = 400):
        self.message = message
        self.status_code = status_code
        super().__init__(self.message)


class ConfigurationError(VeraException):
    """Raised when application configuration is invalid or missing."""


class LLMExecutionError(VeraException):
    """Raised when LLM calls fail or yield invalid output."""


class ExternalAPIError(VeraException):
    """Raised when third-party APIs (Semantic Scholar, ArXiv, etc.) fail."""


def setup_exception_handlers(app: FastAPI):
    """Configures global exception handlers on the FastAPI app instance."""

    @app.exception_handler(VeraException)
    async def vera_exception_handler(request: Request, exc: VeraException):
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "type": exc.__class__.__name__},
        )

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        return JSONResponse(
            status_code=500,
            content={"detail": "An internal server error occurred.", "type": "InternalServerError"},
        )
