"""
Layer 1 arXiv retriever scaffold.

This component will be the only external retrieval adapter used by the initial
discovery workflow. It will submit every generated query to arXiv and preserve
source rank and retrieval provenance.
"""
from __future__ import annotations


class ArxivRetriever:
    """Placeholder for arXiv API access."""

    def retrieve(self, *_args, **_kwargs):
        """Fetch arXiv candidates once the real adapter is implemented."""
        raise NotImplementedError("arXiv retrieval is not implemented yet.")
