"""
Exceptions specific to Layer 1: Discovery.
"""
from app.core.exceptions import VeraException


class DiscoveryException(VeraException):
    """Base exception for discovery module."""


class RetrievalError(DiscoveryException):
    """Raised when search retrievers fail to connect or fetch results."""
