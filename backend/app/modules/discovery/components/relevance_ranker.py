"""
Layer 1 relevance ranking scaffold.

This component will later score deduplicated canonical papers against the
original research question.
"""
from __future__ import annotations


class RelevanceRanker:
    """Placeholder for per-run relevance scoring."""

    def rank(self, *_args, **_kwargs):
        """Rank papers once the real scoring pipeline exists."""
        raise NotImplementedError("Relevance ranking is not implemented yet.")
