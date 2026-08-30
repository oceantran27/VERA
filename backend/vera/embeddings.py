"""
Vector embedding client and mathematical similarity utilities for VERA.
"""

from __future__ import annotations

import logging
import math
from typing import Any, List, Optional

import litellm
import numpy as np

from vera.config import settings

logger = logging.getLogger(__name__)


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """
    Compute the cosine similarity between two float vectors.
    Returns a float in range [-1.0, 1.0].
    """
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0

    a = np.array(vec_a, dtype=np.float32)
    b = np.array(vec_b, dtype=np.float32)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return float(np.dot(a, b) / (norm_a * norm_b))


class EmbeddingClient:
    """
    Handles converting text into vector embeddings using configured model via LiteLLM.
    """

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or settings.EMBEDDING_MODEL

    def get_embedding(self, text: str, is_query: bool = False) -> List[float]:
        """
        Get vector embedding for a single string of text.
        Prepends query search representation prefix for models like mxbai/bge when is_query=True.
        """
        if not text or not text.strip():
            return []

        input_text = text.strip()
        if is_query and "mxbai" in self.model_name.lower():
            prefix = "Represent this sentence for searching relevant passages: "
            if not input_text.startswith(prefix):
                input_text = f"{prefix}{input_text}"

        try:
            kwargs: dict[str, Any] = {"model": self.model_name, "input": input_text}
            if settings.OPENAI_API_KEY and "text-embedding" in self.model_name:
                kwargs["api_key"] = settings.OPENAI_API_KEY
            elif settings.LLM_API_KEY:
                kwargs["api_key"] = settings.LLM_API_KEY

            response = litellm.embedding(**kwargs)
            if response and hasattr(response, "data") and response.data:
                embedding = (
                    response.data[0].get("embedding") or response.data[0].embedding
                )
                if embedding:
                    return list(embedding)
            return []
        except Exception as e:
            logger.warning(
                f"Error generating embedding with model {self.model_name}: {e}"
            )
            return []

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Batch retrieve embeddings for a list of strings.
        """
        if not texts:
            return []

        cleaned_texts = [t.strip() if t else "" for t in texts]
        non_empty = [t for t in cleaned_texts if t]
        if not non_empty:
            return [[] for _ in texts]

        try:
            kwargs: dict[str, Any] = {"model": self.model_name, "input": cleaned_texts}
            if settings.OPENAI_API_KEY and "text-embedding" in self.model_name:
                kwargs["api_key"] = settings.OPENAI_API_KEY
            elif settings.LLM_API_KEY:
                kwargs["api_key"] = settings.LLM_API_KEY

            response = litellm.embedding(**kwargs)
            embeddings: List[List[float]] = []
            if response and hasattr(response, "data"):
                for item in response.data:
                    emb = item.get("embedding") or item.embedding
                    embeddings.append(list(emb) if emb else [])
                return embeddings
            return [[] for _ in texts]
        except Exception as e:
            logger.warning(
                f"Error generating batch embeddings with model {self.model_name}: {e}"
            )
            return [[] for _ in texts]
