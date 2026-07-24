import logging
import traceback
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


class VeraException(Exception):
    """Base exception class for all VERA-specific errors."""

    def __init__(self, message: str, status_code: int = 400):
        self.message = message
        self.status_code = status_code
        super().__init__(self.message)


class ConfigurationError(VeraException):
    """Raised when application configuration is invalid or missing."""

    def __init__(self, message: str, status_code: int = 500):
        super().__init__(message=message, status_code=status_code)


class LLMExecutionError(VeraException):
    """Raised when LLM calls fail or yield invalid output."""

    def __init__(self, message: str, status_code: int = 500):
        super().__init__(message=message, status_code=status_code)


class QueryDecompositionError(VeraException):
    """Raised when QueryDecomposer fails to decompose a research question."""

    def __init__(self, message: str, status_code: int = 500):
        super().__init__(message=message, status_code=status_code)


class ExternalAPIError(VeraException):
    """Raised when third-party APIs (Semantic Scholar, ArXiv, etc.) fail."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message=message, status_code=status_code)


def setup_exception_handlers(app: FastAPI):
    """Configures global exception handlers on the FastAPI app instance."""

    @app.exception_handler(VeraException)
    async def vera_exception_handler(request: Request, exc: VeraException):
        logger.error(f"[VERA Exception] {exc.__class__.__name__}: {exc.message}\n{traceback.format_exc()}")
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "detail": exc.message,
                "error_code": exc.__class__.__name__,
                "type": exc.__class__.__name__,
            },
        )

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error(f"[Unhandled Global Exception] {exc}\n{traceback.format_exc()}")
        return JSONResponse(
            status_code=500,
            content={
                "detail": str(exc) if str(exc) else "An internal server error occurred.",
                "error_code": "INTERNAL_SERVER_ERROR",
                "type": exc.__class__.__name__,
            },
        )
